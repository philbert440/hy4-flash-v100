# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Fusion, correction and backbone adapted from vllm/models/hy_v4/nvidia/dfly.py at upstream 596455c7f16d14e761fbf8b61bf071b2e31c9aa5.  # noqa: E501
# Query loop adapted from vllm/models/hy_v4/nvidia/dfly_speculator.py at upstream 596455c7f16d14e761fbf8b61bf071b2e31c9aa5.  # noqa: E501

"""The DFly2 backbone and its private SM70 query KV."""

from dataclasses import dataclass

import torch
from torch import nn

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.hy_v4.nvidia.moe import HYV4FeedForward
from vllm.models.hy_v4_flash.dfly_config import QUERY_WIDTH

from . import w8
from vllm.v1.attention.ops.dcp_alltoall import dcp_a2a_lse_reduce
from .attention import HYV4FlashMLA
from .dcp import apply_attn_sink
from .f7_attn import can_use_f7_attn_out, can_use_f7_attn_prep, f7_rope_phase_scope, run_f7_attn_out
from .kernels import (
    _unpack_fp8_ds_mla_torch,
    cache_fp8_ds_mla,
    pack_fp8_ds_mla_torch,
)
from .splitk import paged_attention_splitk


@dataclass
class DraftHistory:
    # Slots are rank-local physical positions in the borrowed, read-only cache.
    cache: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor


def _attend_torch(q, history, scratch, sink, scale, latent):
    batch, width = scratch.shape[:2]
    page = history.cache.shape[1]
    slots = history.slots.clamp_min(0)
    keys = torch.cat((history.cache[slots // page, slots % page], scratch), dim=1)
    if keys.dtype == torch.uint8:
        keys = _unpack_fp8_ds_mla_torch(keys, latent)
    keys = keys.float()
    offsets = torch.arange(history.slots.shape[1], device=q.device)
    tail = torch.arange(width, device=q.device)
    live = torch.cat(
        (
            (offsets < history.counts[:, None])[:, None].expand(-1, width, -1),
            (tail[None, :] <= tail[:, None])[None].expand(batch, -1, -1),
        ),
        dim=-1,
    )
    scores = torch.einsum(
        "bqhd,bkd->bqhk", q.reshape(batch, width, *q.shape[1:]).float(), keys
    )
    scores = (scores * scale).masked_fill(~live[:, :, None], -torch.inf)
    sinks = sink.float().view(1, 1, -1, 1).expand(*scores.shape[:-1], 1)
    probs = torch.cat((scores, sinks), dim=-1).softmax(-1)[..., :-1]
    # Mask values as well as scores for unused slots, including padding pages.
    used = live.any(1)
    keys = keys[:, :, :latent].masked_fill(~used[..., None], 0)
    return torch.einsum("bqhk,bkd->bqhd", probs, keys).flatten(0, 1).to(q.dtype)


class DraftWorkspace:
    def __init__(self, scratch, offsets, state=None, accum=None, offsets_i64=None):
        self.scratch = scratch
        self.offsets = offsets
        self.state = state
        self.accum = accum
        self.offsets_i64 = offsets_i64


class DFlyAttention(HYV4FlashMLA):
    def forward(
        self, positions, hidden, history: DraftHistory, workspace: DraftWorkspace
    ):
        scratch = workspace.scratch[: history.slots.shape[0]]
        prep_writes_cache = False
        if self._f7_attn_prep:
            prep_args = ()
            if (
                hidden.is_cuda
                and scratch.dtype == torch.uint8
                and scratch.dim() == 3
                and scratch.shape[-1] == 656
                and scratch.stride(-1) == 1
                and workspace.offsets_i64 is not None
                and can_use_f7_attn_prep(self, positions, hidden)
            ):
                prep_args = (scratch, workspace.offsets_i64[: hidden.shape[0]])
                prep_writes_cache = True
            q, kv_c, k_pe, _, _, _, w_uv, gate_sig = self._project_with_gate(
                positions, hidden, prep_args=prep_args
            )
        else:
            q, kv_c, k_pe, _, _, _, w_uv = self._project(positions, hidden)
            gate_sig = None
        if not prep_writes_cache:
            if scratch.dtype == torch.uint8:
                if q.is_cuda:
                    cache_fp8_ds_mla(
                        kv_c, k_pe, scratch, workspace.offsets[: q.shape[0]]
                    )
                else:
                    scratch.copy_(pack_fp8_ds_mla_torch(kv_c, k_pe).view_as(scratch))
            else:
                torch.cat((kv_c, k_pe), dim=-1, out=scratch.flatten(0, 1))
        dcp_group = getattr(self, "dcp_group", None)
        if q.is_cuda and dcp_group is not None:
            from .dcp_p2p import dcp_allgather_q, get_dcp_p2p_ptrs
            from .f7_attn import get_f7_attn_scratch

            q_full = dcp_allgather_q(q, dcp_group)
            dcp_rank = getattr(self, "dcp_rank", 0)
            if dcp_rank == 0:
                counts = (
                    history.counts[:, None] + workspace.offsets[:QUERY_WIDTH] + 1
                ).flatten()
                slots_arg = history.slots
                draft_arg = scratch
            else:
                counts = (
                    history.counts[:, None]
                    .expand(-1, QUERY_WIDTH)
                    .reshape(-1)
                    .contiguous()
                )
                slots_arg = (
                    history.slots[:, None, :]
                    .expand(-1, QUERY_WIDTH, -1)
                    .reshape(q_full.shape[0], -1)
                )
                draft_arg = None
            p2p_ptrs = get_dcp_p2p_ptrs(dcp_group)
            if (
                p2p_ptrs is not None
                and self._dcp_fused_merge
                and self._dcp_splitk_cuda
                and history.cache.dtype == torch.uint8
                and history.cache.shape[-1] == 656
                and 1 <= q_full.shape[0] <= 24
                and q_full.shape[1] == 16
                and hasattr(torch.ops.hy4_f7_attn, "dcp_merge_p2p_push_fp16_sm70")
            ):
                splits = workspace.accum.shape[-2]
                query_width = int(draft_arg.shape[1]) if draft_arg is not None else 0
                slots_c = slots_arg if slots_arg.stride(-1) == 1 else slots_arg.contiguous()
                counts_c = counts if counts.is_contiguous() else counts.contiguous()
                torch.ops.hy4_f7_attn.attn_splitk_sm70(
                    q_full,
                    history.cache,
                    draft_arg,
                    slots_c,
                    counts_c,
                    workspace.state,
                    workspace.accum,
                    float(self.scaling),
                    splits,
                    query_width,
                    False,
                    True,
                    False,
                )
                torch.ops.hy4_f7_attn.dcp_merge_p2p_push_fp16_sm70(
                    workspace.state,
                    workspace.accum,
                    counts_c,
                    splits,
                    p2p_ptrs[0],
                    p2p_ptrs[1],
                    dcp_rank,
                )
                if (
                    w_uv.is_cuda
                    and w_uv.dtype == torch.uint8
                    and w_uv.is_contiguous()
                    and self._attn3_w8_merge
                ):
                    gate_tok = (
                        gate_sig
                        if gate_sig is not None
                        else torch.sigmoid(self.linear_gate(hidden)[0])
                    )
                    if not gate_tok.is_contiguous():
                        gate_tok = gate_tok.contiguous()
                    o_lat = get_f7_attn_scratch(q_full.device)["o_latent"]
                    gated = q_full.new_empty((q_full.shape[0], 8, self.v_head_dim))
                    torch.ops.hy4_f7_attn.dcp_p2p_combine_v_gate_w8_sm70(
                        self.learnable_sink_param,
                        w_uv,
                        gate_tok,
                        o_lat,
                        gated,
                        p2p_ptrs[0],
                        p2p_ptrs[1],
                        dcp_rank,
                    )
                    return self._output_projection(gated.flatten(1))
                latent = q_full.new_empty((q_full.shape[0], 8, self.kv_lora_rank))
                torch.ops.hy4_f7_attn.dcp_p2p_combine_sink_fp16_sm70(
                    self.learnable_sink_param,
                    latent,
                    p2p_ptrs[0],
                    p2p_ptrs[1],
                    dcp_rank,
                )
                return self._project_output(latent, w_uv, hidden, gate_sig=gate_sig)
            lse = q_full.new_empty(q_full.shape[:2], dtype=torch.float32)
            latent = paged_attention_splitk(
                q_full,
                history.cache,
                slots_arg,
                counts,
                None,
                self.scaling,
                workspace.state,
                workspace.accum,
                lse=lse,
                draft_kv=draft_arg,
                use_dcp_splitk_cuda=self._dcp_splitk_cuda,
            )
            from .dcp import merge_dcp_sm70

            latent = merge_dcp_sm70(
                latent, lse, dcp_group, self.learnable_sink_param, fused=self._dcp_fused_merge
            )
            return self._project_output(latent, w_uv, hidden, gate_sig=gate_sig)
        if q.is_cuda:
            counts = (
                history.counts[:, None] + workspace.offsets[:QUERY_WIDTH] + 1
            ).flatten()
            if can_use_f7_attn_out(
                self,
                q,
                history.cache,
                history.slots,
                counts,
                self.learnable_sink_param,
                None,
                w_uv,
                draft_kv=scratch,
            ):
                gate_tok = (
                    gate_sig
                    if gate_sig is not None
                    else torch.sigmoid(self.linear_gate(hidden)[0])
                )
                dfly_w8 = w_uv.dtype == torch.uint8
                gated = run_f7_attn_out(
                    q,
                    history.cache,
                    history.slots,
                    counts,
                    self.learnable_sink_param,
                    self.scaling,
                    workspace.state,
                    workspace.accum,
                    w_uv,
                    gate_tok,
                    draft_kv=scratch,
                    prmt_fp8=self._attn3_fp8_prmt if dfly_w8 else None,
                    narrow_w8=self._attn3_w8_merge if dfly_w8 else None,
                )
                if dfly_w8:
                    return self._output_projection(gated)
                out = self.o_proj(gated)[0]
                return (
                    self.post_proj_norm(out) if self.post_proj_norm is not None else out
                )
            latent = paged_attention_splitk(
                q,
                history.cache,
                history.slots,
                counts,
                self.learnable_sink_param,
                self.scaling,
                workspace.state,
                workspace.accum,
                draft_kv=scratch,
                use_dcp_splitk_cuda=self._dcp_splitk_cuda,
            )
        else:
            latent = _attend_torch(
                q,
                history,
                scratch,
                self.learnable_sink_param,
                self.scaling,
                self.kv_lora_rank,
            )
        return self._project_output(latent, w_uv, hidden, gate_sig=gate_sig)


class DFlyFusion(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.enorm = RMSNorm(hidden_size, eps)
        self.hnorm = RMSNorm(hidden_size, eps)
        self.eh_proj = ReplicatedLinear(2 * hidden_size, hidden_size, bias=False)
        w8.enable_linear(self.eh_proj, "DFLY")
        self.gate = nn.Parameter(torch.empty(hidden_size), requires_grad=False)

    def forward(self, anchors, target_hidden):
        fused, _ = self.eh_proj(
            torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), dim=-1)
        )
        return anchors + self.gate * fused


class DFlyCorrection(HYV4FeedForward):
    def __init__(self, hidden_size: int, intermediate: int, eps: float):
        # The concatenated input is twice the size of the residual output.
        from vllm.model_executor.layers.activation import SiluAndMul
        from vllm.model_executor.layers.linear import (
            MergedColumnParallelLinear,
            RowParallelLinear,
        )

        nn.Module.__init__(self)
        self.hidden_norm = RMSNorm(hidden_size, eps)
        self.embed_norm = RMSNorm(hidden_size, eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * hidden_size, [intermediate, intermediate], bias=False
        )
        self.down_proj = RowParallelLinear(intermediate, hidden_size, bias=False)
        w8.enable_linear(self.gate_up_proj, "DFLY")
        w8.enable_linear(self.down_proj, "DFLY")
        self.act_fn = SiluAndMul()

    def forward(self, hidden, previous_embed):
        combined = torch.cat(
            (self.hidden_norm(hidden), self.embed_norm(previous_embed)), -1
        )
        return hidden + super().forward(combined)


class DFlyLayer(nn.Module):
    def __init__(self, config, target_layer, ffn_width, post_proj_norm):
        super().__init__()
        self.self_attn = DFlyAttention(
            config,
            target_layer,
            "",
            quant=None,
            post_proj_norm=post_proj_norm,
            allow_w8=True,
            w8_class="DFLY",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = HYV4FeedForward(config.hidden_size, ffn_width, config.hidden_act)
        w8.enable_linear(self.mlp.gate_up_proj, "DFLY")
        w8.enable_linear(self.mlp.down_proj, "DFLY")
        self._fuse_norm = w8.enabled("DFLY")

    def forward(self, positions, hidden, residual, history, workspace):
        if self._fuse_norm and hidden.is_cuda:
            if residual is None:
                residual = hidden
                normed = self.input_layernorm(hidden)
            else:
                normed, residual = self.input_layernorm(hidden, residual)
            output = self.self_attn(positions, normed, history, workspace)
            normed, residual = self.post_attention_layernorm(output, residual)
            return self.mlp(normed), residual
        if residual is not None:
            hidden = hidden + residual
        output = self.self_attn(
            positions, self.input_layernorm(hidden), history, workspace
        )
        residual = hidden + output
        return self.mlp(self.post_attention_layernorm(residual)), residual


class DFlyModel(nn.Module):
    def __init__(self, config, settings, ffn_width):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.layers = nn.ModuleList(
            DFlyLayer(config, layer, ffn_width, settings.post_proj_norm)
            for layer in settings.target_layers
        )
        self.final_norm = RMSNorm(hidden, eps)
        self.mtp_fusion = DFlyFusion(hidden, eps)
        self.hidden_correction = DFlyCorrection(hidden, settings.correction_width, eps)
        # Present in the checkpoint. The upstream proposal loop does not use it.
        self.confidence_head = nn.Module()
        self.confidence_head.proj = nn.Linear(hidden, 1)
        self._fuse_norm = w8.enabled("DFLY")

    def forward(self, embeddings, positions, target_hidden, histories, workspace):
        embeddings[::QUERY_WIDTH] = self.mtp_fusion(
            embeddings[::QUERY_WIDTH], target_hidden
        )
        residual = None
        if self.layers and getattr(self.layers[0].self_attn, "_f7_attn_prep", False):
            with f7_rope_phase_scope():
                for layer, history in zip(self.layers, histories, strict=True):
                    embeddings, residual = layer(
                        positions, embeddings, residual, history, workspace
                    )
        else:
            for layer, history in zip(self.layers, histories, strict=True):
                embeddings, residual = layer(
                    positions, embeddings, residual, history, workspace
                )
        if self._fuse_norm and embeddings.is_cuda:
            hidden, _ = self.final_norm(embeddings, residual)
            return hidden
        return self.final_norm(embeddings + residual)

    def proposal_hidden(
        self, anchors, positions, target_hidden, histories, workspace, embed, mask_id
    ):
        batch = anchors.numel()
        tokens = anchors.new_full((batch, QUERY_WIDTH), mask_id)
        tokens[:, 0] = anchors
        return self(
            embed(tokens.flatten()), positions, target_hidden, histories, workspace
        ).view(batch, QUERY_WIDTH, -1)

    def pick_next(self, hidden, previous, embed, logits, pick_token):
        corrected = self.hidden_correction(hidden, embed(previous))
        if pick_token is None:
            return logits(corrected).argmax(dim=-1)
        return pick_token(corrected)

    def proposal_confidence(self, hidden):
        return self.confidence_head.proj(hidden[:, 1:]).squeeze(-1)

    def propose(
        self,
        anchors,
        positions,
        target_hidden,
        histories,
        workspace,
        embed,
        logits,
        mask_id,
        *,
        log_confidence: bool = False,
        pick_token=None,
    ):
        hidden = self.proposal_hidden(
            anchors, positions, target_hidden, histories, workspace, embed, mask_id
        )
        previous = anchors
        drafts = []
        for offset in range(1, QUERY_WIDTH):
            previous = self.pick_next(hidden[:, offset], previous, embed, logits, pick_token)
            drafts.append(previous)
        proposed = torch.stack(drafts, dim=-1)
        if log_confidence:
            return proposed, self.proposal_confidence(hidden)
        return proposed
