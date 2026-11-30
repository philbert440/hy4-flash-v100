# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vllm/model_executor/models/qwen2_vl.py in this tree and vllm-upstream vllm/models/hy_v4/nvidia/mm_preprocess.py at 596455c7f.

"""Admit Hy4 images (single and multi-image) and videos through vLLM multimodal processing."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from transformers import BatchFeature

from vllm.config.multimodal import BaseDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import ImageSize, MultiModalDataItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)

from .image_process import (
    IMAGE_END_ID,
    IMAGE_END_TOKEN,
    IMAGE_PAD_ID,
    IMAGE_PAD_TOKEN,
    IMAGE_START_ID,
    IMAGE_START_TOKEN,
    MIN_PIXELS,
    PIXEL_CAP,
    VIDEO_DUMMY_FRAMES,
    VIDEO_END_ID,
    VIDEO_END_TOKEN,
    VIDEO_MAX_IMAGE_SIZE,
    VIDEO_PAD_ID,
    VIDEO_PAD_TOKEN,
    VIDEO_PIXEL_CAP,
    VIDEO_START_ID,
    VIDEO_START_TOKEN,
    check_image_limits,
    max_slots_under_cap,
    max_video_slots_under_cap,
    process_pil,
    process_video,
    size_with_most_slots,
    video_slot_count,
)

_IMAGE_PLACEHOLDER = (IMAGE_START_ID, IMAGE_PAD_ID, IMAGE_END_ID)
_IMAGE_PLACEHOLDER_TEXT = IMAGE_START_TOKEN + IMAGE_PAD_TOKEN + IMAGE_END_TOKEN
_VIDEO_PLACEHOLDER = (VIDEO_START_ID, VIDEO_PAD_ID, VIDEO_END_ID)
_VIDEO_PLACEHOLDER_TEXT = VIDEO_START_TOKEN + VIDEO_PAD_TOKEN + VIDEO_END_TOKEN


def grid_rows(grid: torch.Tensor) -> torch.Tensor:
    """Return image or video grids as int64 [N, 3]."""
    rows = torch.as_tensor(grid, dtype=torch.long).reshape(-1, 3)
    if rows.numel() == 0:
        raise ValueError("Hy4 vision grid is empty")
    return rows


def slots_for_grid(grid: torch.Tensor) -> int:
    row = grid_rows(grid)[0]
    return video_slot_count(int(row[0]), int(row[1]), int(row[2]))


class Hy4FlashProcessingInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None}

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        del seq_len, mm_counts
        return {
            "image": max_slots_under_cap(),
            "video": max_video_slots_under_cap(),
        }

    def get_image_size_with_most_features(self) -> ImageSize:
        height, width = size_with_most_slots()
        return ImageSize(width=width, height=height)

    def get_hf_processor(self, **kwargs: object):
        raise RuntimeError(
            "Hy4 image/video pixels are packed by process_pil/process_video, "
            "not the Hugging Face processor"
        )


class Hy4FlashDummyInputsBuilder(BaseDummyInputsBuilder[Hy4FlashProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return (
            _IMAGE_PLACEHOLDER_TEXT * mm_counts.get("image", 0)
            + _VIDEO_PLACEHOLDER_TEXT * mm_counts.get("video", 0)
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: Mapping[str, BaseDummyOptions],
    ) -> MultiModalDataDict:
        del seq_len
        data: MultiModalDataDict = {}
        num_images = mm_counts.get("image", 0)
        if num_images > 0:
            size = self.info.get_image_size_with_most_features()
            data["image"] = self._get_dummy_images(
                width=size.width,
                height=size.height,
                num_images=num_images,
                overrides=mm_options.get("image"),
            )
        num_videos = mm_counts.get("video", 0)
        if num_videos > 0:
            # 8 frames of 992x992 -> 8 * 31 * (31 + 1) = 7936 <= 8192 video slots.
            data["video"] = self._get_dummy_videos(
                width=992,
                height=992,
                num_frames=VIDEO_DUMMY_FRAMES,
                num_videos=num_videos,
                overrides=mm_options.get("video"),
            )
        return data


class Hy4FlashMultiModalProcessor(BaseMultiModalProcessor[Hy4FlashProcessingInfo]):
    def _hf_processor_applies_updates(
        self,
        prompt_text: str,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        tokenization_kwargs: Mapping[str, object],
    ) -> bool:
        del prompt_text, mm_items, hf_processor_mm_kwargs, tokenization_kwargs
        return False

    def _tokenize(self, prompt: str, tok_kwargs: Mapping[str, object]) -> list[int]:
        kwargs: dict[str, object] = {
            "add_special_tokens": tok_kwargs.get("add_special_tokens", False)
        }
        encoded = self.info.get_tokenizer().encode(prompt, **kwargs)
        if hasattr(encoded, "ids"):
            encoded = encoded.ids
        return list(encoded)

    def _call_hf_processor(
        self,
        prompt: str,
        mm_data: Mapping[str, object],
        mm_kwargs: Mapping[str, object],
        tok_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        input_ids = self._tokenize(prompt, tok_kwargs)
        data: dict[str, torch.Tensor] = {"input_ids": torch.tensor([input_ids])}

        images = mm_data.get("images")
        if images:
            if not isinstance(images, Sequence) or isinstance(images, (str, bytes)):
                raise TypeError(
                    f"Hy4 images must be a sequence, got {type(images).__name__}"
                )
            max_pixels = int(mm_kwargs.get("max_pixels", PIXEL_CAP))
            min_pixels = int(mm_kwargs.get("min_pixels", MIN_PIXELS))
            check_image_limits(1, 1, max_pixels=max_pixels, min_pixels=min_pixels)
            records = [
                process_pil(img, min_pixels=min_pixels, max_pixels=max_pixels)
                for img in images
            ]
            data["pixel_values"] = torch.cat([r.pixel_values for r in records], dim=0)
            data["image_grid_thw"] = torch.cat(
                [r.image_grid_thw for r in records], dim=0
            )

        videos = mm_data.get("videos")
        if videos:
            if not isinstance(videos, Sequence) or isinstance(videos, (str, bytes)):
                raise TypeError(
                    f"Hy4 videos must be a sequence, got {type(videos).__name__}"
                )
            vid_max_pixels = int(mm_kwargs.get("video_max_pixels", VIDEO_PIXEL_CAP))
            vid_max_image_size = int(
                mm_kwargs.get("video_max_image_size", VIDEO_MAX_IMAGE_SIZE)
            )
            records = [
                process_video(
                    vid,
                    max_pixels=vid_max_pixels,
                    max_image_size=vid_max_image_size,
                )
                for vid in videos
            ]
            data["pixel_values_videos"] = torch.cat(
                [r.pixel_values for r in records], dim=0
            )
            data["video_grid_thw"] = torch.cat(
                [r.image_grid_thw for r in records], dim=0
            )

        return BatchFeature(data=data)

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        del mm_items, hf_processor_mm_kwargs

        def image_replacement(item_idx: int):
            item = out_mm_kwargs["image"][item_idx]
            grid = item["image_grid_thw"].data
            if grid is None:
                raise ValueError("Hy4 prompt update needs image_grid_thw")
            slots = slots_for_grid(grid)
            tokens = [IMAGE_START_ID, *([IMAGE_PAD_ID] * slots), IMAGE_END_ID]
            return PromptUpdateDetails.select_token_id(tokens, IMAGE_PAD_ID)

        def video_replacement(item_idx: int):
            item = out_mm_kwargs["video"][item_idx]
            grid = item["video_grid_thw"].data
            if grid is None:
                raise ValueError("Hy4 prompt update needs video_grid_thw")
            slots = slots_for_grid(grid)
            tokens = [VIDEO_START_ID, *([VIDEO_PAD_ID] * slots), VIDEO_END_ID]
            return PromptUpdateDetails.select_token_id(tokens, VIDEO_PAD_ID)

        return [
            PromptReplacement(
                modality="image",
                target=list(_IMAGE_PLACEHOLDER),
                replacement=image_replacement,
            ),
            PromptReplacement(
                modality="video",
                target=list(_VIDEO_PLACEHOLDER),
                replacement=video_replacement,
            ),
        ]

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        del hf_processor_mm_kwargs
        fields: dict[str, MultiModalFieldConfig] = {}
        image_grid = hf_inputs.get("image_grid_thw")
        if image_grid is not None:
            rows = grid_rows(image_grid)
            fields["pixel_values"] = MultiModalFieldConfig.flat_from_sizes(
                "image", rows.prod(-1)
            )
            fields["image_grid_thw"] = MultiModalFieldConfig.batched(
                "image", keep_on_cpu=True
            )
        video_grid = hf_inputs.get("video_grid_thw")
        if video_grid is not None:
            rows = grid_rows(video_grid)
            fields["pixel_values_videos"] = MultiModalFieldConfig.flat_from_sizes(
                "video", rows.prod(-1)
            )
            fields["video_grid_thw"] = MultiModalFieldConfig.batched(
                "video", keep_on_cpu=True
            )
        return fields
