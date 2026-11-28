# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for 1Cat from Leonccaa/ReVolta v0.2.0rc13 (8b49690a3).

"""Split-K decode for Hy4 Flash's paged MLA cache."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv

from .kernels import load_main_kv

# Two 16-key tiles keep the SM70 shared-memory footprint within a CTA limit.
_KEYS_PER_SPLIT = 32


def decode_workspace_specs(
    rows: int, heads: int, width: int, latent: int, *, minimum_splits: int = 0
) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
    splits = max(cdiv(width, _KEYS_PER_SPLIT), minimum_splits)
    return (
        ((rows, heads, splits, 2), torch.float32),
        ((rows, heads, splits, latent), torch.float32),
    )


@triton.jit
def _decode_split(
    Q,
    KV,
    DraftKV,
    Indices,
    Counts,
    State,
    Acc,
    stride_qt,
    stride_qh,
    stride_kvp,
    stride_kvr,
    stride_indices,
    HEADS: tl.constexpr,
    PAGE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    SCALE: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT_SIZE: tl.constexpr,
    H: tl.constexpr,
    N: tl.constexpr,
    QUERY_WIDTH: tl.constexpr,
    DRAFT_STRIDE: tl.constexpr,
):
    # Adapted from DeepSeek V4 SM70 _sm70_sparse_paged_fp8_splitk_kernel.
    row = tl.program_id(0)
    split = tl.program_id(2)
    start = split * SPLIT_SIZE
    length = tl.load(Counts + row)
    if start < length:
        heads = tl.program_id(1) * H + tl.arange(0, H)
        d = tl.arange(0, LATENT)
        r = tl.arange(0, ROPE)
        qb = Q + row * stride_qt + heads[:, None] * stride_qh
        q = tl.load(qb + d[None, :], heads[:, None] < HEADS, other=0)
        qr = tl.load(qb + LATENT + r[None, :], heads[:, None] < HEADS, other=0)

        maximum = tl.full((H,), float("-inf"), tl.float32)
        total = tl.full((H,), 0.0, tl.float32)
        acc = tl.full((H, LATENT), 0.0, tl.float32)
        end = tl.minimum(start + SPLIT_SIZE, length)
        for tile in range(start, end, N):
            n = tile + tl.arange(0, N)
            live = n < end
            if QUERY_WIDTH:
                request = row // QUERY_WIDTH
                history = length - row % QUERY_WIDTH - 1
                in_history = n < history
                slot = tl.load(
                    Indices + request * stride_indices + n, live & in_history, other=0
                )
            else:
                slot = tl.load(Indices + row * stride_indices + n, live, other=0)
            page = (slot // PAGE).to(tl.int64)
            kb = KV + page * stride_kvp + (slot % PAGE) * stride_kvr
            if QUERY_WIDTH:
                # Only the causal prefix of this request's draft block is live.
                draft_row = request * QUERY_WIDTH + n - history
                kb = tl.where(in_history, kb, DraftKV + draft_row * DRAFT_STRIDE)
            k, kr = load_main_kv(kb, d, r, live, LATENT)
            logits = (tl.dot(q, tl.trans(k)) + tl.dot(qr, tl.trans(kr))) * SCALE
            logits = tl.where(live[None, :], logits, float("-inf"))
            new_max = tl.maximum(maximum, tl.max(logits, axis=1))
            rescale = tl.exp(maximum - new_max)
            p = tl.exp(logits - new_max[:, None])
            # Triton lowers both variants to FP32 FMAs on SM70.
            acc = tl.dot(
                p, k.to(tl.float32), acc * rescale[:, None], input_precision="ieee"
            )
            total = total * rescale + tl.sum(p, axis=1)
            maximum = new_max

        state = (row * HEADS + heads) * SPLITS + split
        tl.store(State + state * 2, maximum, heads < HEADS)
        tl.store(State + state * 2 + 1, total, heads < HEADS)
        tl.store(
            Acc + state[:, None] * LATENT + d[None, :], acc, heads[:, None] < HEADS
        )


@triton.jit
def _decode_merge(
    State,
    Acc,
    Counts,
    Sinks,
    Out,
    LSE,
    HEADS: tl.constexpr,
    LATENT: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLIT_BLOCK: tl.constexpr,
    SPLIT_SIZE: tl.constexpr,
    D: tl.constexpr,
):
    # Empty splits are never read. A padding row has only the sink term.
    row = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.program_id(2) * D + tl.arange(0, D)
    split = tl.arange(0, SPLIT_BLOCK)
    live = (split * SPLIT_SIZE < tl.load(Counts + row)) & (split < SPLITS)
    state = (row * HEADS + head) * SPLITS + split
    m = tl.load(State + state * 2, live, other=float("-inf"))
    total = tl.load(State + state * 2 + 1, live, other=0)
    final_m = tl.max(m, axis=0)
    if LSE is None:
        sink = tl.load(Sinks + head).to(tl.float32)
        final_m = tl.maximum(final_m, sink)
    else:
        final_m = tl.where(final_m == -float("inf"), 0.0, final_m)
    w = tl.exp(m - final_m)
    denominator = tl.sum(total * w, axis=0)
    if LSE is None:
        denominator += tl.exp(sink - final_m)
    else:
        if tl.program_id(2) == 0:
            tl.store(LSE + row * HEADS + head, final_m + tl.log(denominator))
        denominator = tl.where(denominator > 0, denominator, 1.0)
    acc = tl.load(Acc + state[:, None] * LATENT + d[None, :], live[:, None], other=0)
    numerator = tl.sum(acc * w[:, None], axis=0)
    tl.store(Out + (row * HEADS + head) * LATENT + d, numerator / denominator)


def paged_attention_splitk(
    q: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    counts: torch.Tensor,
    sinks: torch.Tensor | None,
    scale: float,
    partial_state: torch.Tensor,
    partial_acc: torch.Tensor,
    lse: torch.Tensor | None = None,
    *,
    draft_kv: torch.Tensor | None = None,
    use_dcp_splitk_cuda: bool | None = None,
) -> torch.Tensor:
    rows, heads, dim = q.shape
    splits, latent = partial_acc.shape[-2:]
    out = q.new_empty(
        (rows, heads, latent), dtype=q.dtype if lse is None else torch.float32
    )
    if (
        lse is not None
        and q.is_cuda
        and q.dtype == torch.float16
        and cache.dtype == torch.uint8
        and dim == 576
        and latent == 512
        and cache.shape[2] == 656
        and 1 <= splits <= 32
        and torch.cuda.get_device_capability(q.device) == (7, 0)
    ):
        if use_dcp_splitk_cuda is None:
            from ..profile import speed_setting

            use_dcp_splitk_cuda = bool(speed_setting("HY4_DCP_SPLITK_CUDA"))
        if use_dcp_splitk_cuda:
            from .f7_attn import load_hy4_f7_attn_operator

            load_hy4_f7_attn_operator("attn_splitk_sm70")
            query_width = int(draft_kv.shape[1]) if draft_kv is not None else 0
            slots_c = slots if slots.stride(-1) == 1 else slots.contiguous()
            counts_c = counts if counts.is_contiguous() else counts.contiguous()
            torch.ops.hy4_f7_attn.attn_splitk_sm70(
                q,
                cache,
                draft_kv,
                slots_c,
                counts_c,
                partial_state,
                partial_acc,
                float(scale),
                splits,
                query_width,
                False,
                True,
                False,
            )
            reduce_dim = min(latent, 64)
            _decode_merge[(rows, heads, latent // reduce_dim)](
                partial_state,
                partial_acc,
                counts_c,
                sinks,
                out,
                lse,
                heads,
                latent,
                splits,
                triton.next_power_of_2(splits),
                16,
                reduce_dim,
                num_warps=4,
            )
            return out
    _decode_split[(rows, triton.cdiv(heads, 8), splits)](
        q,
        cache,
        draft_kv,
        slots,
        counts,
        partial_state,
        partial_acc,
        q.stride(0),
        q.stride(1),
        cache.stride(0),
        cache.stride(1),
        slots.stride(0),
        heads,
        cache.shape[1],
        latent,
        dim - latent,
        scale,
        splits,
        _KEYS_PER_SPLIT,
        8,
        16,
        0 if draft_kv is None else draft_kv.shape[1],
        0 if draft_kv is None else draft_kv.stride(1),
        num_warps=4,
    )
    reduce_dim = min(latent, 64)
    _decode_merge[(rows, heads, latent // reduce_dim)](
        partial_state,
        partial_acc,
        counts,
        sinks,
        out,
        lse,
        heads,
        latent,
        splits,
        triton.next_power_of_2(splits),
        _KEYS_PER_SPLIT,
        reduce_dim,
        num_warps=4,
    )
    return out
