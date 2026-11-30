# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm/models/hy_v4_flash/nvidia/vl_model.py at 596455c7f.

"""Hy4-flash multimodal decoder (multi-image + video) on the SM70 port."""

import json
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import SupportsMRoPE, SupportsMultiModal
from vllm.model_executor.models.utils import StageMissingLayer
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.sequence import IntermediateTensors

from vllm.models.hy_v4_flash.sm70.image_process import (
    IMAGE_END_TOKEN,
    IMAGE_PAD_ID,
    IMAGE_PAD_TOKEN,
    IMAGE_START_TOKEN,
    VIDEO_END_TOKEN,
    VIDEO_PAD_ID,
    VIDEO_PAD_TOKEN,
    VIDEO_START_TOKEN,
    video_slot_count,
)
from vllm.models.hy_v4_flash.sm70.mm_preprocess import (
    Hy4FlashDummyInputsBuilder,
    Hy4FlashMultiModalProcessor,
    Hy4FlashProcessingInfo,
    grid_rows,
)
from vllm.models.hy_v4_flash.sm70.vision_rope import mm_types_for_ids, rope_index

from .model import HYV4FlashForCausalLM
from .vision import Hy4VisionTransformer

_VISUAL_TOKEN_IDS = (IMAGE_PAD_ID, VIDEO_PAD_ID)
# Cap patches per ViT forward pass (~4 full 1024x1024 frames) so FP32 encoder
# activations stay under ~150 MB on V100 even for multi-image or long videos.
_MAX_VISION_PATCHES_PER_CHUNK = 16_384


def load_vision_config(model_path: str) -> SimpleNamespace:
    """Read vision_config from a local checkpoint directory or HF Hub repo.

    HYV4FlashConfig.from_dict drops vision_config. The tower reads config.json
    again so the text config class stays unchanged.
    """
    path = Path(model_path) / "config.json"
    if path.is_file():
        raw = json.loads(path.read_text())
    else:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=model_path, filename="config.json")
        raw = json.loads(Path(cached).read_text())
    vision = raw.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError(f"Hy4 checkpoint {model_path} has no vision_config")
    config = SimpleNamespace(**vision)
    if not hasattr(config, "layer_norm_eps"):
        config.layer_norm_eps = config.rms_norm_eps
    return config


def arm_visual_engram(language_model: nn.Module, enabled: bool) -> None:
    """Zero Engram gathers at image/video pads only when the tower is loaded."""
    hasher = getattr(getattr(language_model, "model", None), "engram_hash", None)
    if hasher is None:
        return
    hasher.visual_token_ids = _VISUAL_TOKEN_IDS if enabled else ()


def _feature_grid(feature: MultiModalFeatureSpec) -> torch.Tensor:
    key = "video_grid_thw" if feature.modality == "video" else "image_grid_thw"
    item = feature.data
    if item is None or key not in item or item[key].data is None:
        raise ValueError(
            f"Hy4 {feature.modality} positions need {key} on the multimodal feature"
        )
    return grid_rows(item[key].data)[0]


@MULTIMODAL_REGISTRY.register_processor(
    Hy4FlashMultiModalProcessor,
    info=Hy4FlashProcessingInfo,
    dummy_inputs=Hy4FlashDummyInputsBuilder,
)
class HYV4FlashVLForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsMRoPE
):
    requires_raw_input_tokens = True
    packed_modules_mapping = dict(HYV4FlashForCausalLM.packed_modules_mapping)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        del prefix
        quant = vllm_config.quant_config
        if quant is not None:
            quant.packed_modules_mapping = self.packed_modules_mapping
        vision_config = load_vision_config(vllm_config.model_config.model)
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Hy4VisionTransformer(
                vision_config,
                dtype=vllm_config.model_config.dtype,
            )
        with self._mark_language_model(vllm_config):
            self.language_model = HYV4FlashForCausalLM(
                vllm_config=vllm_config,
                prefix="",
            )
        self._vision_enabled = not isinstance(self.visual, StageMissingLayer)
        arm_visual_engram(self.language_model, self._vision_enabled)
        self.token_lookback_depth = self.language_model.token_lookback_depth
        self.make_empty_intermediate_tensors = (
            self.language_model.make_empty_intermediate_tensors
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        del i
        if modality == "image":
            return IMAGE_START_TOKEN + IMAGE_PAD_TOKEN + IMAGE_END_TOKEN
        if modality == "video":
            return VIDEO_START_TOKEN + VIDEO_PAD_TOKEN + VIDEO_END_TOKEN
        raise ValueError(f"Hy4 Flash has no placeholder for {modality}")

    def _encode_vision_items(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Encode one modality batch, chunking by patch budget for V100 VRAM safety."""
        if not self._vision_enabled:
            raise RuntimeError(
                "Hy4 vision tower is not loaded. "
                "Check --limit-mm-per-prompt to enable image or video inputs."
            )
        rows = grid_rows(grid_thw)
        # Fast path when the entire batch fits inside one patch chunk.
        if int(pixel_values.shape[0]) <= _MAX_VISION_PATCHES_PER_CHUNK:
            features = self.visual(pixel_values, rows)
            sizes = [
                video_slot_count(int(r[0]), int(r[1]), int(r[2]))
                for r in rows.tolist()
            ]
            if sum(sizes) != features.shape[0]:
                raise ValueError(
                    f"Vision features and slots do not match, slots: {sum(sizes)}, "
                    f"features: {features.shape[0]}"
                )
            return tuple(features.split(sizes))

        outputs: list[torch.Tensor] = []
        offset = 0
        for row in rows.tolist():
            t, h, w = int(row[0]), int(row[1]), int(row[2])
            frame_patches = h * w
            item_patches = t * frame_patches
            item_pv = pixel_values[offset : offset + item_patches]
            offset += item_patches
            frames_per_chunk = max(1, _MAX_VISION_PATCHES_PER_CHUNK // max(1, frame_patches))
            if t <= frames_per_chunk:
                item_grid = torch.tensor([[t, h, w]], dtype=torch.long, device=rows.device)
                item_feat = self.visual(item_pv, item_grid)
            else:
                chunks: list[torch.Tensor] = []
                for f0 in range(0, t, frames_per_chunk):
                    f1 = min(t, f0 + frames_per_chunk)
                    sub_pv = item_pv[f0 * frame_patches : f1 * frame_patches]
                    sub_grid = torch.tensor(
                        [[f1 - f0, h, w]], dtype=torch.long, device=rows.device
                    )
                    chunks.append(self.visual(sub_pv, sub_grid))
                item_feat = torch.cat(chunks, dim=0)
            expected = video_slot_count(t, h, w)
            if item_feat.shape[0] != expected:
                raise ValueError(
                    f"Vision features and slots do not match, slots: {expected}, "
                    f"features: {item_feat.shape[0]}"
                )
            outputs.append(item_feat)
        return tuple(outputs)

    def embed_multimodal(self, **kwargs: object) -> tuple[torch.Tensor, ...]:
        embeddings: list[torch.Tensor] = []
        seen: set[str] = set()
        # Preserve modality order from kwargs (matching Qwen2VL / vLLM convention).
        for key in kwargs:
            if key == "pixel_values" and "image" not in seen:
                seen.add("image")
                pv = kwargs.get("pixel_values")
                grid = kwargs.get("image_grid_thw")
                if pv is not None and grid is not None:
                    embeddings.extend(self._encode_vision_items(pv, grid))
            elif key == "pixel_values_videos" and "video" not in seen:
                seen.add("video")
                pv = kwargs.get("pixel_values_videos")
                grid = kwargs.get("video_grid_thw")
                if pv is not None and grid is not None:
                    embeddings.extend(self._encode_vision_items(pv, grid))
        return tuple(embeddings)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        ids = torch.tensor(input_tokens, dtype=torch.long)
        image_rows: list[torch.Tensor] = []
        video_rows: list[torch.Tensor] = []
        for feature in mm_features:
            if feature.modality == "prompt_embeds":
                continue
            if feature.modality == "video":
                video_rows.append(_feature_grid(feature))
            else:
                image_rows.append(_feature_grid(feature))
        if not image_rows and not video_rows:
            types = torch.zeros(ids.shape[0], dtype=torch.int)
            return rope_index(ids, types, None)
        image_grid = torch.stack(image_rows) if image_rows else None
        video_grid = torch.stack(video_rows) if video_rows else None
        return rope_index(
            ids,
            mm_types_for_ids(ids),
            image_grid_thw=image_grid,
            video_grid_thw=video_grid,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Hy4 vision forward got unexpected arguments: {unexpected}")
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_top_tokens(hidden_states)

    def get_dfly_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.get_dfly_top_tokens(hidden_states)

    def skip_checkpoint_weight(self, name: str) -> bool:
        if name.startswith("vit."):
            return False
        return self.language_model.skip_checkpoint_weight(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        vision: list[tuple[str, torch.Tensor]] = []

        def text_weights():
            for name, tensor in weights:
                if name.startswith("vit."):
                    if self._vision_enabled:
                        vision.append((name, tensor))
                    continue
                yield name, tensor

        loaded = set(self.language_model.load_weights(text_weights()))
        if self._vision_enabled:
            seen = self.visual.load_weights(vision)
            loaded.update(f"vit.{name}" for name in seen)
        return loaded
