import os
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for 1Cat from Leonccaa/ReVolta v0.2.0rc13 (8b49690a3).
"""HYV4 Flash text backbone (vllm-project/vllm#68296)."""

import json
from collections.abc import Iterable
import mmap
import struct
from pathlib import Path

import numpy as np
from typing import Any

import regex as re
import torch
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME, cached_file

from vllm.config import CacheConfig, VllmConfig
from vllm.model_executor.layers.fused_moe import fused_moe_make_expert_params_mapping
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.hy_v4.nvidia.hc import HYV4HCLayer
from vllm.models.hy_v4.nvidia.model import (
    HYV4DecoderLayer,
    HYV4ForCausalLM,
    HYV4Model,
)
from vllm.models.hy_v4_flash.configs import HYV4FlashConfig
from vllm.models.hy_v4_flash.profile import speed_setting
from vllm.models.hy_v4_flash.sm70.dense import (
    FP16StorageHead,
    W8StorageHead,
    fp16_storage_enabled,
    w8_head_enabled,
)
from vllm.sequence import IntermediateTensors

from .hc_bridge import bridge, can_bridge, finish_post, initialize_bridge
from .moe import HYV4FlashFeedForward, HYV4FlashMoE

_EXPERT = re.compile(r"(layers\.\d+\.mlp\.)(experts\.\d+\.[^.]+\.)([^.]+)")
_PACKED_EXPERT = re.compile(r"(layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)")
_ENGRAM = re.compile(r"layers\.(\d+)\.engram_layer\.(.+)")
_SKIP_PREFIXES = ("vit.", "dfly_layers.", "model.dfly_layers.")
_ENGRAM_WEIGHT = ".engram_layer.multi_head_embedding.embedding.weight"


class HYV4FlashDecoderLayer(HYV4DecoderLayer):
    def __init__(
        self,
        config: HYV4FlashConfig,
        vllm_config: VllmConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        topk_indices_buffer: torch.Tensor | None = None,
        ihc_sequence_parallel: bool = False,
    ) -> None:
        from vllm.models.hy_v4_flash.sm70.attention import HYV4FlashAttention

        super().__init__()
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.enable_ihc = config.enable_ihc
        self._bridge_rms = speed_setting("HY4_NODES_BRIDGE_RMS", vllm_config)
        self._bridge_split_big_mix = speed_setting(
            "HY4_BRIDGE_SPLIT_BIG_MIX", vllm_config
        )
        self.self_attn = HYV4FlashAttention(
            vllm_config,
            config,
            self.layer_idx,
            topk_indices_buffer,
            f"{prefix}.self_attn",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        assert config.mlp_layer_types is not None
        dense = config.mlp_layer_types[self.layer_idx] == "dense"
        mlp_cls = HYV4FlashFeedForward if dense else HYV4FlashMoE
        self.mlp = mlp_cls(config, quant_config, f"{prefix}.mlp")
        self.hc_attn_layer = HYV4HCLayer(
            config, self.layer_idx, prefix=f"{prefix}.hc_attn_layer"
        )
        self.hc_mlp_layer = HYV4HCLayer(
            config, self.layer_idx, prefix=f"{prefix}.hc_mlp_layer"
        )

    def forward_f7_ihc(
        self,
        positions: torch.Tensor,
        streams: torch.Tensor,
        previous: torch.Tensor | None,
        previous_post: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        split_big_mix = getattr(self, "_bridge_split_big_mix", False)
        if getattr(self, "_bridge_rms", False) or streams.shape[0] > 24:
            hidden, post, streams = bridge(
                self.hc_attn_layer, streams, previous, previous_post,
                norm=self.input_layernorm, split_big_mix=split_big_mix,
            )
            attention = self.self_attn(positions, hidden)
            hidden, post, streams = bridge(
                self.hc_mlp_layer, streams, attention, post,
                norm=self.post_attention_layernorm, split_big_mix=split_big_mix,
            )
            return streams, self.mlp(hidden), post
        hidden, post, streams = bridge(
            self.hc_attn_layer, streams, previous, previous_post,
            split_big_mix=split_big_mix,
        )
        attention = self.self_attn(positions, self.input_layernorm(hidden))
        hidden, post, streams = bridge(
            self.hc_mlp_layer, streams, attention, post,
            split_big_mix=split_big_mix,
        )
        return streams, self.mlp(self.post_attention_layernorm(hidden)), post


class HYV4FlashModel(HYV4Model):
    decoder_layer_cls = HYV4FlashDecoderLayer

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._init_expert_mapping()
        self._f7_hc_bridge = speed_setting("HY4_F7_HC_BRIDGE", vllm_config)
        self._pf_hc_fast = bool(speed_setting("HY4_PF_HC_FAST", vllm_config))
        if self.enable_ihc:
            initialize_bridge(self._f7_hc_bridge, prefill_fast=self._pf_hc_fast)
        self.engram_hash = None
        self.engram_indices = {
            layer_id - 1: index
            for index, layer_id in enumerate(self.config.engram_layer_ids or ())
        }
        if self.engram_indices:
            from .engram import FlashEngram, FlashNgramHashState

            self.engram_hash = FlashNgramHashState(
                self.config, dummy=vllm_config.load_config.load_format == "dummy"
            )
            for layer_idx in self.engram_indices:
                self.layers[layer_idx].engram_layer = FlashEngram(
                    vllm_config,
                    self.engram_hash.layout,
                    layer_idx + 1,
                    f"{prefix}.layers.{layer_idx}.engram_layer",
                )
        self.token_lookback_depth = (
            self.config.engram_max_ngram_size - 1 if self.engram_indices else 0
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = (
            inputs_embeds
            if inputs_embeds is not None
            else self.embed_input_ids(input_ids)
        )
        hashes = None
        if self.engram_hash is not None:
            hashes = input_ids.new_empty(
                (
                    len(self.engram_indices),
                    input_ids.numel(),
                    self.engram_hash.offsets.shape[1],
                ),
                dtype=torch.int32,
            )
            self.engram_hash.prepare_hashes_with_output(
                input_ids,
                lookback_token_ids,
                self.layers[0].self_attn.attn.prefix,
                hashes,
            )
        if self.enable_ihc and can_bridge(
            hidden, self.config, self._f7_hc_bridge, prefill_fast=self._pf_hc_fast
        ):
            hidden = self._forward_f7_ihc_layers(positions, hidden, hashes)
            return self.norm(self.hc_head(hidden))
        residual = None
        for index, layer in enumerate(self.layers):
            if index in self.engram_indices:
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                assert hashes is not None
                hidden = layer.engram_layer(hidden, hashes[self.engram_indices[index]])
            hidden, residual = layer(positions, hidden, residual)
        if self.enable_ihc:
            hidden = self.hc_head(hidden)
        elif residual is not None:
            hidden = hidden + residual
        return self.norm(hidden)

    def _forward_f7_ihc_layers(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        hashes: torch.Tensor | None,
    ) -> torch.Tensor:
        previous = previous_post = None
        hidden = self.layers[0].hc_attn_layer.prepare_input(hidden)
        for index, layer in enumerate(self.layers):
            if index in self.engram_indices:
                # Engram consumes the materialized old residual before
                # the next attention gates can be computed.
                hidden = finish_post(
                    layer.hc_attn_layer, hidden, previous, previous_post
                )
                assert hashes is not None
                hidden = layer.engram_layer(hidden, hashes[self.engram_indices[index]])
                previous = previous_post = None
            hidden, previous, previous_post = layer.forward_f7_ihc(
                positions, hidden, previous, previous_post
            )
        return finish_post(
            self.layers[-1].hc_mlp_layer, hidden, previous, previous_post
        )

    def _init_expert_mapping(self) -> None:
        mapping = fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )
        self._expert_mapping = {
            ckpt: (param, expert_id, shard) for param, ckpt, expert_id, shard in mapping
        }
        # The default checkpoint loader also uses this mapping for NVFP4 coverage.
        for idx in range(self.start_layer, self.end_layer):
            if isinstance(mlp := self.layers[idx].mlp, HYV4FlashMoE):
                mlp.experts.expert_mapping = mapping

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, value in weights:
            if match := _EXPERT.fullmatch(name):
                prefix, projection, suffix = match.groups()
                target, expert_id, shard = self._expert_mapping[projection]
                name = f"{prefix}{target}{suffix}"
                param = params[name]
                param.weight_loader(
                    param, value, name, shard_id=shard, expert_id=expert_id
                )
            elif match := _PACKED_EXPERT.fullmatch(name):
                prefix, projection = match.groups()
                gate_up = projection == "gate_up_proj"
                name = f"{prefix}.{'w13' if gate_up else 'w2'}_weight"
                param = params[name]
                shards = ("w1", "w3") if gate_up else ("w2",)
                for expert_id, expert in enumerate(value.unbind(0)):
                    for shard, tensor in zip(shards, expert.chunk(len(shards), dim=0)):
                        param.weight_loader(
                            param, tensor, name, shard_id=shard, expert_id=expert_id
                        )
            else:
                if match := _ENGRAM.fullmatch(name):
                    layer, leaf = match.groups()
                    if leaf == "lookup_table":
                        assert self.engram_hash is not None
                        self.engram_hash.load_lookup(value, layer_id=int(layer) + 1)
                        continue
                    engram_layer = self.layers[int(layer)].engram_layer
                    embedding = engram_layer.multi_head_embedding
                    if leaf.startswith("lookup_per_head_norms."):
                        _, head, suffix = leaf.split(".", 2)
                        if not embedding.head_start <= int(head) < embedding.head_end:
                            continue
                        local_head = int(head) - embedding.head_start
                        name = (
                            f"layers.{layer}.engram_layer.lookup_per_head_norms."
                            f"{local_head}.{suffix}"
                        )
                param = params[name]
                loader: Any = getattr(param, "weight_loader", default_weight_loader)
                if (shard_id := getattr(value, "shard_id", None)) is None:
                    loader(param, value)
                else:
                    loader(param, value, shard_id)
            loaded.add(name)
        return loaded


class HYV4FlashForCausalLM(HYV4ForCausalLM):
    model_cls = HYV4FlashModel
    requires_raw_input_tokens = True
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_stacked={
            ".mlp.gate_proj": (".mlp.gate_up_proj", 0),
            ".mlp.up_proj": (".mlp.gate_up_proj", 1),
            ".shared_experts.gate_proj": (".shared_experts.gate_up_proj", 0),
            ".shared_experts.up_proj": (".shared_experts.gate_up_proj", 1),
        },
        orig_to_new_substr={
            ".compressed_indexer.": ".indexer.",
            ".gate.e_score_correction_bias": ".expert_bias",
        },
        orig_to_new_suffix={
            ".hc_fn": ".hc_fn.weight",
            ".hc_head_fn": ".hc_head_fn.weight",
        },
    )

    @property
    def _lm_head_cls(self):
        if w8_head_enabled():
            return W8StorageHead
        return FP16StorageHead if fp16_storage_enabled() else super()._lm_head_cls

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if vllm_config.quant_config is not None:
            vllm_config.quant_config.packed_modules_mapping = (
                self.packed_modules_mapping
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.token_lookback_depth = self.model.token_lookback_depth
        self.checkpoint_model_config = vllm_config.model_config
        self.checkpoint_cache_dir = vllm_config.load_config.download_dir
        self._fast_awq_expert_plan = self._build_fast_awq_expert_plan()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
        )

    _AWQ_EXPERT_KEY = re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
        r"(gate_proj|up_proj|down_proj)\.(qweight|scales|qzeros)$"
    )

    def _build_fast_awq_expert_plan(self) -> dict[int, tuple[Path, int]] | None:
        """Detect indexed AWQ routed-expert shards that can be TP-sliced in parallel."""
        if os.environ.get("HY4_FAST_AWQ_LOAD", "1") == "0":
            return None
        config = self.checkpoint_model_config
        if config is None:
            return None
        try:
            index_path = cached_file(
                config.model,
                SAFE_WEIGHTS_INDEX_NAME,
                cache_dir=self.checkpoint_cache_dir,
                revision=config.revision,
            )
        except Exception:
            return None
        if not index_path:
            return None
        index = Path(index_path)
        if not index.is_file():
            return None
        try:
            weight_map = json.loads(index.read_text()).get("weight_map") or {}
        except Exception:
            return None
        plan: dict[int, tuple[Path, int]] = {}
        for idx, layer in enumerate(self.model.layers):
            mlp = getattr(layer, "mlp", None)
            if not isinstance(mlp, HYV4FlashMoE):
                continue
            experts = mlp.experts
            if getattr(experts, "ep_size", 1) != 1:
                return None
            if not all(
                hasattr(experts, attr)
                for attr in (
                    "w13_qweight",
                    "w13_scales",
                    "w13_qzeros",
                    "w2_qweight",
                    "w2_scales",
                    "w2_qzeros",
                )
            ):
                return None
            num_experts = int(experts.w13_qweight.shape[0])
            probe = f"model.layers.{idx}.mlp.experts.0.gate_proj.qweight"
            shard_name = weight_map.get(probe)
            if not shard_name:
                return None
            shard_path = index.parent / shard_name
            if not shard_path.is_file():
                return None
            # Verify all experts for this layer live in this shard.
            last_probe = (
                f"model.layers.{idx}.mlp.experts.{num_experts - 1}.down_proj.qzeros"
            )
            if weight_map.get(last_probe) != shard_name:
                return None
            plan[idx] = (shard_path, num_experts)
        return plan if plan else None

    def _load_awq_routed_experts(self) -> set[str]:
        plan = getattr(self, "_fast_awq_expert_plan", None)
        if not plan:
            return set()
        from concurrent.futures import ThreadPoolExecutor

        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        items = []
        for idx, (shard_path, num_experts) in sorted(plan.items()):
            experts = self.model.layers[idx].mlp.experts
            items.append((
                idx,
                shard_path,
                num_experts,
                tuple(experts.w13_qweight.shape),
                tuple(experts.w13_scales.shape),
                tuple(experts.w13_qzeros.shape),
                tuple(experts.w2_qweight.shape),
                tuple(experts.w2_scales.shape),
                tuple(experts.w2_qzeros.shape),
            ))

        def _read_layer(item):
            (
                idx,
                shard_path,
                E,
                s_w13_qw,
                s_w13_sc,
                s_w13_qz,
                s_w2_qw,
                s_w2_sc,
                s_w2_qz,
            ) = item
            k_in = s_w13_qw[1]
            g_in = s_w13_sc[1]
            half_q = s_w13_qw[2] // 2
            half_s = s_w13_sc[2] // 2
            full_q_cols = half_q * tp_size
            full_s_cols = half_s * tp_size
            q_lo, q_hi = tp_rank * half_q, (tp_rank + 1) * half_q
            s_lo, s_hi = tp_rank * half_s, (tp_rank + 1) * half_s

            d_rows = s_w2_qw[1]
            d_cols_q = s_w2_qw[2]
            dg_rows = s_w2_sc[1]
            d_cols_s = s_w2_sc[2]
            full_d_rows = d_rows * tp_size
            full_dg_rows = dg_rows * tp_size
            d_lo, d_hi = tp_rank * d_rows, (tp_rank + 1) * d_rows
            dg_lo, dg_hi = tp_rank * dg_rows, (tp_rank + 1) * dg_rows

            w13_qw = np.empty(s_w13_qw, dtype=np.int32)
            w13_sc = np.empty(s_w13_sc, dtype=np.float16)
            w13_qz = np.empty(s_w13_qz, dtype=np.int32)
            w2_qw = np.empty(s_w2_qw, dtype=np.int32)
            w2_sc = np.empty(s_w2_sc, dtype=np.float16)
            w2_qz = np.empty(s_w2_qz, dtype=np.int32)

            pfx = f"model.layers.{idx}.mlp.experts."
            with shard_path.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len))
                base = 8 + hdr_len
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                try:
                    mv = memoryview(mm)
                    for e in range(E):
                        ep = f"{pfx}{e}."
                        lo, hi = hdr[ep + "gate_proj.qweight"]["data_offsets"]
                        w13_qw[e, :, :half_q] = np.frombuffer(
                            mv[base + lo : base + hi], np.int32
                        ).reshape(k_in, full_q_cols)[:, q_lo:q_hi]
                        lo, hi = hdr[ep + "up_proj.qweight"]["data_offsets"]
                        w13_qw[e, :, half_q:] = np.frombuffer(
                            mv[base + lo : base + hi], np.int32
                        ).reshape(k_in, full_q_cols)[:, q_lo:q_hi]

                        lo, hi = hdr[ep + "gate_proj.scales"]["data_offsets"]
                        w13_sc[e, :, :half_s] = np.frombuffer(
                            mv[base + lo : base + hi], np.float16
                        ).reshape(g_in, full_s_cols)[:, s_lo:s_hi]
                        lo, hi = hdr[ep + "up_proj.scales"]["data_offsets"]
                        w13_sc[e, :, half_s:] = np.frombuffer(
                            mv[base + lo : base + hi], np.float16
                        ).reshape(g_in, full_s_cols)[:, s_lo:s_hi]

                        lo, hi = hdr[ep + "gate_proj.qzeros"]["data_offsets"]
                        w13_qz[e, :, :half_q] = np.frombuffer(
                            mv[base + lo : base + hi], np.int32
                        ).reshape(g_in, full_q_cols)[:, q_lo:q_hi]
                        lo, hi = hdr[ep + "up_proj.qzeros"]["data_offsets"]
                        w13_qz[e, :, half_q:] = np.frombuffer(
                            mv[base + lo : base + hi], np.int32
                        ).reshape(g_in, full_q_cols)[:, q_lo:q_hi]

                        lo, hi = hdr[ep + "down_proj.qweight"]["data_offsets"]
                        w2_qw[e] = np.frombuffer(
                            mv[base + lo : base + hi], np.int32
                        ).reshape(full_d_rows, d_cols_q)[d_lo:d_hi, :]

                        lo, hi = hdr[ep + "down_proj.scales"]["data_offsets"]
                        w2_sc[e] = np.frombuffer(
                            mv[base + lo : base + hi], np.float16
                        ).reshape(full_dg_rows, d_cols_s)[dg_lo:dg_hi, :]

                        lo, hi = hdr[ep + "down_proj.qzeros"]["data_offsets"]
                        w2_qz[e] = np.frombuffer(
                            mv[base + lo : base + hi], np.int32
                        ).reshape(full_dg_rows, d_cols_q)[dg_lo:dg_hi, :]
                    mv.release()
                finally:
                    mm.close()
            return idx, (
                torch.from_numpy(w13_qw),
                torch.from_numpy(w13_sc),
                torch.from_numpy(w13_qz),
                torch.from_numpy(w2_qw),
                torch.from_numpy(w2_sc),
                torch.from_numpy(w2_qz),
            )

        loaded: set[str] = set()
        # Stream results on main thread into GPU/CPU params while 4 workers
        # read & slice shards in parallel (bounded memory, zero CUDA calls in threads).
        with ThreadPoolExecutor(max_workers=4) as pool:
            for idx, (w13_qw, w13_sc, w13_qz, w2_qw, w2_sc, w2_qz) in pool.map(
                _read_layer, items
            ):
                experts = self.model.layers[idx].mlp.experts
                experts.w13_qweight.data.copy_(w13_qw, non_blocking=True)
                experts.w13_scales.data.copy_(w13_sc, non_blocking=True)
                experts.w13_qzeros.data.copy_(w13_qz, non_blocking=True)
                experts.w2_qweight.data.copy_(w2_qw, non_blocking=True)
                experts.w2_scales.data.copy_(w2_sc, non_blocking=True)
                experts.w2_qzeros.data.copy_(w2_qz, non_blocking=True)
                for suffix in (
                    "w13_qweight",
                    "w13_scales",
                    "w13_qzeros",
                    "w2_qweight",
                    "w2_scales",
                    "w2_qzeros",
                ):
                    loaded.add(f"model.layers.{idx}.mlp.experts.{suffix}")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return loaded

    def skip_checkpoint_weight(self, name: str) -> bool:
        if name.startswith(_SKIP_PREFIXES) or name.endswith(
            (_ENGRAM_WEIGHT, _ENGRAM_WEIGHT + "_scale_inv")
        ):
            return True
        plan = getattr(self, "_fast_awq_expert_plan", None)
        if plan and ".mlp.experts." in name:
            m = self._AWQ_EXPERT_KEY.match(name)
            if m and int(m.group(1)) in plan:
                return True
        return False

    def _load_engram_tables(self) -> None:
        if not self.model.engram_indices:
            return
        config = self.checkpoint_model_config
        assert config is not None
        index_path = cached_file(
            config.model,
            SAFE_WEIGHTS_INDEX_NAME,
            cache_dir=self.checkpoint_cache_dir,
            revision=config.revision,
        )
        assert index_path is not None
        index = Path(index_path)
        weight_map = json.loads(index.read_text())["weight_map"]
        # skip_checkpoint_weight drops these names by suffix. Each dropped
        # name has to be a table this loop reads, or the load would lose it.
        suffixes = (_ENGRAM_WEIGHT, _ENGRAM_WEIGHT + "_scale_inv")
        expected = {
            f"model.layers.{layer_idx}{suffix}"
            for layer_idx in self.model.engram_indices
            for suffix in suffixes
        }
        unexpected = sorted(
            name
            for name in weight_map
            if name.endswith(suffixes) and name not in expected
        )
        if unexpected:
            raise ValueError(f"Unexpected Engram table weights: {unexpected}")
        tasks = []
        for layer_idx in self.model.engram_indices:
            name = f"model.layers.{layer_idx}{_ENGRAM_WEIGHT}"
            if name + "_scale_inv" not in weight_map:
                raise ValueError(
                    "Engram tables require FP8 weights and BF16 row scales"
                )
            path = index.parent / weight_map[name]
            tasks.append((layer_idx, str(path), name))

        if len(tasks) <= 1:
            for layer_idx, path_str, name in tasks:
                self.model.layers[
                    layer_idx
                ].engram_layer.multi_head_embedding.load_from_safetensors(
                    path_str, name
                )
        else:
            from concurrent.futures import ThreadPoolExecutor

            def _load_host(item):
                layer_idx, path_str, name = item
                self.model.layers[
                    layer_idx
                ].engram_layer.multi_head_embedding.load_host_from_safetensors(
                    path_str, name
                )

            # Read/copy all shards in parallel on CPU threads (zero CUDA calls),
            # then page-lock on the worker's main thread so no worker thread
            # accidentally creates a spurious CUDA context on device 0.
            with ThreadPoolExecutor(max_workers=min(len(tasks), 4)) as pool:
                list(pool.map(_load_host, tasks))
            for layer_idx, _, _ in tasks:
                self.model.layers[
                    layer_idx
                ].engram_layer.multi_head_embedding._pin_storage()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self, skip_prefixes=list(_SKIP_PREFIXES))
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        loaded |= self._load_awq_routed_experts()
        self._load_engram_tables()
        return loaded
