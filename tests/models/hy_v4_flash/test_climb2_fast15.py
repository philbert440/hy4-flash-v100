# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.models.hy_v4_flash import profile
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)


def _cfg(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(envs, "VLLM_USE_FUSED_MOE_GROUPED_TOPK", True)
    monkeypatch.setattr(profile.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        profile.current_platform, "is_device_capability", lambda cap: cap == 70
    )
    return SimpleNamespace(
        device_config=SimpleNamespace(device_type="cuda"),
        model_config=SimpleNamespace(
            dtype=torch.float16,
            uses_mrope=False,
            enforce_eager=False,
            max_model_len=917504,
            hf_config=SimpleNamespace(
                quantization_config={"quant_method": "awq", "group_size": 32}
            ),
            hf_text_config=SimpleNamespace(
                model_type="hy_v4_flash",
                hidden_size=3072,
                hc_mult=4,
                enable_ihc=True,
                compressed_indexer_group_topk=512,
                compressed_indexer_compress_ratio=4,
            ),
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
        ),
    )


def test_fast15_defaults_and_dcp2_admissions(monkeypatch):
    cfg = _cfg(monkeypatch)
    for key in profile._FAST15_DEFAULTS:
        monkeypatch.delenv(key, raising=False)

    monkeypatch.setenv("VLLM_HY4_PROFILE", "fast14")
    for key in profile._FAST15_ADDITIONS:
        assert profile.speed_setting(key, cfg) is False

    monkeypatch.setenv("VLLM_HY4_PROFILE", "fast15")
    assert profile.speed_setting("HY4_W8_CUDA_UNPACK", cfg) is True
    assert profile.speed_setting("HY4_PF_SWA_H16", cfg) is True
    assert profile.speed_setting("HY4_PF_SWA_GEMM", cfg) is True
    assert profile.speed_setting("HY4_PF_HC_FAST", cfg) is True
    assert profile.speed_setting("HY4_PF_DSA_UNION", cfg) is True
    assert profile.speed_setting("HY4_PF_Q_FUSE", cfg) is True
    assert profile.speed_setting("HY4_PF_ENGRAM_FAST", cfg) is True
    assert profile.speed_setting("HY4_PF_IDX_TC", cfg) is True
    assert profile.speed_setting("HY4_PF_MOE_INDEXED", cfg) is True
    assert profile.speed_setting("HY4_DFLY_HC_BRIDGE", cfg) is True
    assert profile.speed_setting("HY4_DCP_FUSED_MERGE", cfg) is True
    assert profile.speed_setting("HY4_ATTN4B_SWA_TENSOR_WIDE", cfg) is True
    assert profile.speed_setting("HY4_W8_DFLY", cfg) is False
    assert profile.speed_setting("HY4_DFLY_GPU_STAGE", cfg) is False

    # Under DCP2 + fast15, HY4_F7_ATTN_OUT stays enabled for the 30 unsharded SWA layers.
    cfg.parallel_config.decode_context_parallel_size = 2
    assert profile.speed_setting("HY4_F7_ATTN_OUT", cfg) is True
    assert profile.speed_setting("HY4_DCP_SWA_FAST", cfg) is True
    assert profile.speed_setting("HY4_DCP_IDX_TC", cfg) is True
    assert profile.speed_setting("HY4_DCP_SPLITK_CUDA", cfg) is True

    # Under DFly2 + DCP2 + fast15, draft switches also activate.
    cfg.speculative_config = SimpleNamespace(method="dfly")
    assert profile.speed_setting("HY4_W8_DFLY", cfg) is True
    assert profile.speed_setting("HY4_DFLY_GPU_STAGE", cfg) is True
    assert profile.speed_setting("HY4_DCP_DFLY", cfg) is True


def test_swa_full_prefix_cache_eviction_order_under_high_utilization():
    """Regression test for ~880k 77%-full SWA+Full follow-up prefix-cache misses."""
    bs = 256
    swa_spec = SlidingWindowSpec(
        block_size=bs, num_kv_heads=1, head_size=64, dtype=torch.float16, sliding_window=512
    )
    full_spec = FullAttentionSpec(
        block_size=bs, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    cfg = KVCacheConfig(
        num_blocks=100,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["swa"], swa_spec),
            KVCacheGroupSpec(["full"], full_spec),
        ],
    )
    coord = HybridKVCacheCoordinator(
        kv_cache_config=cfg,
        max_model_len=25600,
        max_in_flight_tokens=25600,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        pcp_world_size=1,
        hash_block_size=bs,
    )

    class _Req:
        def __init__(self, rid, hashes, n_prompt):
            self.request_id = rid
            self.block_hashes = hashes
            self.num_prompt_tokens = n_prompt
            self.num_tokens = n_prompt

    doc_blocks = 70
    doc_hashes = [BlockHash(f"doc-{i}".encode()) for i in range(doc_blocks)]
    q1_hashes = doc_hashes + [BlockHash(b"q1-0"), BlockHash(b"q1-1")]
    r1 = _Req("r1", q1_hashes, 71 * bs + 100)
    for chunk_end in range(8 * bs, 72 * bs, 8 * bs):
        coord.allocate_new_blocks("r1", chunk_end, chunk_end)
        coord.cache_blocks(r1, chunk_end)
        coord.remove_skipped_blocks("r1", chunk_end, r1.num_prompt_tokens)
    for dec_end in (72 * bs, 73 * bs, 74 * bs, 75 * bs):
        coord.allocate_new_blocks("r1", dec_end, dec_end)
        coord.cache_blocks(r1, dec_end)
        coord.remove_skipped_blocks("r1", dec_end, r1.num_prompt_tokens)
    coord.free("r1")

    for q in range(20):
        qh = doc_hashes + [BlockHash(f"q-{q}-0".encode()), BlockHash(f"q-{q}-1".encode())]
        blocks, hit_len = coord.find_longest_cache_hit(qh, len(qh) * bs)
        assert hit_len == doc_blocks * bs
        rid = f"followup-{q}"
        rq = _Req(rid, qh, len(qh) * bs)
        coord.allocate_new_computed_blocks(rid, blocks, hit_len, 0)
        for extra in range(1, 5):
            tot = hit_len + extra * bs
            coord.allocate_new_blocks(rid, tot, tot)
            coord.cache_blocks(rq, tot)
            coord.remove_skipped_blocks(rid, tot, rq.num_prompt_tokens)
        coord.free(rid)


def test_fast15_validate_parallel_config_and_cached_flags(monkeypatch):
    from vllm.models.hy_v4_flash.dfly_config import validate_parallel_config
    from vllm.models.hy_v4_flash.sm70.w8 import _W8Linear
    from vllm.config.vllm import set_current_vllm_config

    cfg = _cfg(monkeypatch)
    for key in profile._FAST15_DEFAULTS:
        monkeypatch.delenv(key, raising=False)

    parallel_dcp2 = SimpleNamespace(
        decode_context_parallel_size=2,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=1,
    )
    monkeypatch.setenv("VLLM_HY4_PROFILE", "fast14")
    with pytest.raises(ValueError, match="decode_context_parallel_size=1"):
        validate_parallel_config(parallel_dcp2)

    # Works before VllmConfig exists under VLLM_HY4_PROFILE=fast15 with no manual HY4_* env vars
    monkeypatch.setenv("VLLM_HY4_PROFILE", "fast15")
    validate_parallel_config(parallel_dcp2)

    # Explicit HY4_DCP_DFLY=0 override still blocks DCP=2 under fast15
    monkeypatch.setenv("HY4_DCP_DFLY", "0")
    with pytest.raises(ValueError, match="decode_context_parallel_size=1"):
        validate_parallel_config(parallel_dcp2)
    monkeypatch.delenv("HY4_DCP_DFLY", raising=False)

    # _W8Linear caches cuda_unpack at init inside set_current_vllm_config so it remains True at forward time
    with set_current_vllm_config(cfg):
        method = _W8Linear(128, None, False)
    assert method.cuda_unpack is True
    assert method.fused_finish is False
