# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for 1Cat from Leonccaa/ReVolta v0.2.0rc13 (8b49690a3).

"""Hy4 Flash DCP selection and deferred attention sink."""

import os

import torch

from vllm.distributed.parallel_state import GroupCoordinator
from vllm.triton_utils import tl, triton

# Candidate pack and stable merge adapted from vllm-project/vllm#57239.
TOPK = 512


@triton.jit
def pack_dcp_topk_candidates(
    Logits,
    Indices,
    Packed,
    stride,
    WORLD: tl.constexpr,
    RANK: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, K)
    local = tl.load(Indices + row * K + i)
    valid = local >= 0
    score = tl.load(Logits + row * stride + local, valid, other=-float("inf"))
    gid = tl.where(valid, local * WORLD + RANK, -1)
    base = Packed + (row * K + i) * 2
    tl.store(base, score)
    tl.store(base + 1, gid.to(tl.float32))


@triton.jit
def _stable_key(base, columns, ID_MASK: tl.constexpr, VALID: tl.constexpr):
    score = tl.load(base + columns * 2)
    gid = tl.load(base + columns * 2 + 1).to(tl.int32)
    # Give signed zeros the same key and order scores before complemented IDs.
    bits = score.to(tl.uint32, bitcast=True)
    bits = tl.where(bits == 0x80000000, 0, bits)
    ordered = bits ^ tl.where(bits >> 31 != 0, 0xFFFFFFFF, 0x80000000)
    key = VALID | (ordered.to(tl.int64) << 30) | (ID_MASK - gid).to(tl.int64)
    return tl.where(gid >= 0, key, 0)


@triton.jit
def stable_topk_from_gathered_candidates_triton(
    Gathered, Out, WORLD: tl.constexpr, K: tl.constexpr
):
    ID_MASK: tl.constexpr = (1 << 30) - 1
    VALID: tl.constexpr = 1 << 62
    row = tl.program_id(0)
    base = Gathered + row * WORLD * K * 2
    offsets = tl.arange(0, K)
    winners = tl.topk(_stable_key(base, offsets, ID_MASK, VALID), K)
    for start in tl.range(K, WORLD * K, K):
        tile = tl.topk(_stable_key(base, start + offsets, ID_MASK, VALID), K)
        winners = tl.topk(tl.cat(winners, tile, can_reorder=True), K)
    gids = (ID_MASK - (winners & ID_MASK)).to(tl.int32)
    tl.store(Out + row * K + offsets, tl.where(winners >= VALID, gids, -1))


_DCP_IDX_TC_READY: bool | None = None


def _has_dcp_idx_tc() -> bool:
    global _DCP_IDX_TC_READY
    if _DCP_IDX_TC_READY is not None:
        return _DCP_IDX_TC_READY
    try:
        from vllm.models.hy_v4_flash.sm70.idx_tc import load_idx_tc

        load_idx_tc()
        _DCP_IDX_TC_READY = hasattr(
            torch.ops.hy4_idx_tc, "dcp_select_pack"
        ) and hasattr(torch.ops.hy4_idx_tc, "dcp_merge_sort_w2")
    except Exception:
        _DCP_IDX_TC_READY = False
    return _DCP_IDX_TC_READY


def select_history(
    logits: torch.Tensor, lengths: torch.Tensor, group: GroupCoordinator
) -> torch.Tensor:
    if (
        logits.is_cuda
        and group.world_size == 2
        and TOPK == 512
        and logits.dtype == torch.float32
        and logits.stride(1) == 1
        and _has_dcp_idx_tc()
    ):
        rows = logits.shape[0]
        packed = logits.new_empty((rows, TOPK, 2))
        torch.ops.hy4_idx_tc.dcp_select_pack(
            logits, lengths, packed, group.world_size, group.rank_in_group
        )
        if rows <= 32 and hasattr(torch.ops.hy4_idx_tc, "dcp_p2p_merge_sort_w2"):
            from .dcp_p2p import get_dcp_p2p_ptrs

            ptrs = get_dcp_p2p_ptrs(group)
            if ptrs is not None:
                out = logits.new_empty((rows, TOPK - 1), dtype=torch.int32)
                torch.ops.hy4_idx_tc.dcp_p2p_merge_sort_w2(
                    packed, out, ptrs[0], ptrs[1], group.rank_in_group
                )
                return out
        gathered = group.all_gather(packed, dim=1)
        out = logits.new_empty((rows, TOPK - 1), dtype=torch.int32)
        torch.ops.hy4_idx_tc.dcp_merge_sort_w2(gathered, out)
        return out
    rows, stride = logits.shape
    indices = logits.new_empty((rows, TOPK), dtype=torch.int32)
    torch.ops._C.qsa_lexicographic_topk(logits, lengths, indices, TOPK)
    packed = logits.new_empty((rows, TOPK, 2))
    pack_dcp_topk_candidates[(rows,)](
        logits,
        indices,
        packed,
        stride,
        group.world_size,
        group.rank_in_group,
        TOPK,
        num_warps=8,
    )
    gathered = group.all_gather(packed, dim=1)
    stable_topk_from_gathered_candidates_triton[(rows,)](
        gathered, indices, group.world_size, TOPK, num_warps=8
    )
    # Keep the 511 score winners before sorting into attention read order.
    return indices[:, : TOPK - 1].sort(dim=-1).values


def apply_attn_sink(
    out: torch.Tensor, lse: torch.Tensor, attn_sink: torch.Tensor
) -> torch.Tensor:
    scale = torch.exp(lse - torch.logaddexp(lse, attn_sink.to(lse.dtype)))
    return out * scale.to(out.dtype).unsqueeze(-1)


def merge_dcp_sm70(
    latent: torch.Tensor,
    lse: torch.Tensor,
    dcp_group: GroupCoordinator,
    attn_sink: torch.Tensor,
    *,
    fused: bool = False,
) -> torch.Tensor:
    if (
        fused
        and latent.is_cuda
        and latent.dtype in (torch.float16, torch.float32)
        and lse.dtype == torch.float32
        and dcp_group.world_size > 1
    ):
        import torch.distributed as dist
        from vllm.v1.attention.ops.dcp_alltoall import _dcp_a2a_send_recv_buffers

        ws = dcp_group.world_size
        B, H, D = latent.shape
        h_per_rank = H // ws
        use_fp16 = (
            os.environ.get("HY4_DCP_A2A_FP16", "1") != "0"
            and hasattr(torch.ops.hy4_f7_attn, "dcp_a2a_pack_fp16_sm70")
        )
        if use_fp16:
            send_buf, recv_buf = _dcp_a2a_send_recv_buffers(
                (ws, B, h_per_rank, D + 8),
                device=latent.device,
                dtype=torch.float16,
            )
            torch.ops.hy4_f7_attn.dcp_a2a_pack_fp16_sm70(latent, lse, send_buf)
            work = dist.all_to_all_single(
                recv_buf.view(-1),
                send_buf.view(-1),
                group=dcp_group.device_group,
                async_op=True,
            )
            work.wait()
            return torch.ops.hy4_f7_attn.dcp_a2a_combine_sink_fp16_sm70(
                recv_buf, attn_sink
            )
        lat_f32 = latent if latent.dtype == torch.float32 else latent.float()
        send_buf, recv_buf = _dcp_a2a_send_recv_buffers(
            (ws, B, h_per_rank, D + 1),
            device=latent.device,
            dtype=torch.float32,
        )
        torch.ops.hy4_f7_attn.dcp_a2a_pack_sm70(lat_f32, lse, send_buf)
        work = dist.all_to_all_single(
            recv_buf.view(-1),
            send_buf.view(-1),
            group=dcp_group.device_group,
            async_op=True,
        )
        work.wait()
        return torch.ops.hy4_f7_attn.dcp_a2a_combine_sink_sm70(recv_buf, attn_sink)
    from vllm.v1.attention.ops.dcp_alltoall import dcp_a2a_lse_reduce

    out, global_lse = dcp_a2a_lse_reduce(
        latent, lse, dcp_group, return_lse=True, is_lse_base_on_e=True
    )
    return apply_attn_sink(out.half(), global_lse, attn_sink)
