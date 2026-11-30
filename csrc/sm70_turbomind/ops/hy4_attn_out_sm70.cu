// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// F7 Stage 2 (HY4_F7_ATTN_OUT) SM70 attention read-side kernels for Hy4-flash:
//   - K4 (attn_splitk_sm70): paged MLA split-K reader with device-side dynamic split
//     selection (compute_num_splits from live counts[row]), supporting both packed
//     fp8_ds_mla (656 B/row) and fp16 (576 elems/row) caches plus DFly draft_kv.
//   - K5 (attn_merge_v_gate_sm70): cooperative 2-phase kernel fusing split-K merge
//     (with learnable sinks) + absorbed W_uv BMM (in-place strided kv_b_proj slice) +
//     elementwise gate_sig multiply in a single launch.
//
// Volta sm_70 + nvcc 12.8 mandatory correctness rules (carried from F7 prototype):
//   Rule 1 (Cross-SM L1 non-coherence): Inter-phase reads of o_latent_scratch in K5
//     Phase 1 after grid.sync() MUST bypass per-SM L1 via L2-coherent __ldcg.
//   Rule 2 (nvcc 12.8 __restrict__ dead-load elision across BAR.SYNC): Every shared-
//     memory reduction buffer passed to device helpers MUST be volatile-qualified
//     (volatile float*).

#include "hy4_w8_sm70.cuh"
#include "hy4_dcp_p2p_sm70.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>
#include <optional>

namespace cg = cooperative_groups;

namespace {

constexpr int kThreads = 256;
constexpr int kWarpsK = 4;
constexpr int kTileN = 16;
constexpr int kKvRank = 512;
constexpr int kRopeDim = 64;
constexpr int kKvADim = kKvRank + kRopeDim;  // 576
constexpr int kVHead = 256;
constexpr int kMaxSplitsCap = 32;
constexpr int kShortKeys = 512;
constexpr int kShortTile = 8;
constexpr int kShortSplits = kShortKeys / kShortTile;

// Shared device-side split count formula used identically by K4 and K5.
// Depends ONLY on counts[row] and static max_splits -> 100% row-invariant
// and zero host-side data-dependent graph capture decisions.
__device__ __forceinline__ int compute_num_splits(int length, int max_splits) {
  if (length <= 0) return 0;
  int ns = (length + 15) >> 4;  // ~16 keys/split at short prefixes, caps at max_splits
  return ns < max_splits ? ns : max_splits;
}

// Exact bit-for-bit IEEE E4M3FN byte -> FP32 decode (zero LUT bank conflicts).
__device__ __forceinline__ float fp8_e4m3fn_to_fp32(uint8_t b) {
  const uint32_t s = (static_cast<uint32_t>(b & 0x80u)) << 24;
  const uint32_t em = b & 0x7Fu;
  if (em == 0x7Fu) {
    return __uint_as_float(s | 0x7FC00000u);
  }
  if (em >= 8u) {
    return __uint_as_float(s | ((em + (120u << 3)) << 20));
  }
  const float v = static_cast<float>(em) * (1.0f / 512.0f);
  return s ? -v : v;
}

// Expand four finite E4M3 codes into exact half values scaled by 2^-8.
// This is the byte-permute decoder from the NATIVE reader probe.
__device__ __forceinline__ uint2 fp8x4_to_half4(uint32_t codes, float scale256) {
  const uint32_t lo = __byte_perm(codes, 0, 0x1404);
  const uint32_t hi = __byte_perm(codes, 0, 0x3424);
  const uint32_t halves0 = (lo & 0x80008000u) | ((lo & 0x7f007f00u) >> 1);
  const uint32_t halves1 = (hi & 0x80008000u) | ((hi & 0x7f007f00u) >> 1);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&halves0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&halves1));
  const half2 out0 = __floats2half2_rn(f0.x * scale256, f0.y * scale256);
  const half2 out1 = __floats2half2_rn(f1.x * scale256, f1.y * scale256);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&out0),
                    *reinterpret_cast<const uint32_t*>(&out1));
}

__device__ __forceinline__ bool fp8_has_nan(uint32_t codes) {
  return (((codes & 0x7f7f7f7fu) + 0x01010101u) & 0x80808080u) != 0;
}

template <bool FastDecode>
__device__ __forceinline__ uint2 decode_legacy_fp8x4(uint32_t codes, float scale) {
  if constexpr (FastDecode) {
    const float scale256 = scale * 256.0f;
    if (isfinite(scale256) && !fp8_has_nan(codes)) {
      return fp8x4_to_half4(codes, scale256);
    }
  }
  const half2 lo = __floats2half2_rn(fp8_e4m3fn_to_fp32(codes & 0xffu) * scale,
                                    fp8_e4m3fn_to_fp32((codes >> 8) & 0xffu) * scale);
  const half2 hi = __floats2half2_rn(fp8_e4m3fn_to_fp32((codes >> 16) & 0xffu) * scale,
                                    fp8_e4m3fn_to_fp32(codes >> 24) * scale);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi));
}

// =============================================================================
// K4: Paged MLA split-K attention reader (FP8 packed & FP16, target & DFly)
// =============================================================================

struct SplitKParams {
  const half* q;               // [M, H, 576]
  const void* kv_cache;        // uint8 [num_blocks, page, 656] or half [num_blocks, page, 576]
  const void* draft_kv;        // optional [batch, query_width, row_bytes]
  const int32_t* indices;      // [M, width] or [batch, width]
  const int32_t* counts;       // [M]
  float* state;                // [>=M, H, ws_splits, 2]
  float* acc;                  // [>=M, H, ws_splits, 512]
  int64_t q_row_stride;
  int64_t q_head_stride;
  int64_t kv_page_stride;      // in bytes (IsFp8) or halfs (!IsFp8)
  int64_t kv_row_stride;       // in bytes (IsFp8) or halfs (!IsFp8)
  int64_t draft_row_stride;    // in bytes (IsFp8) or halfs (!IsFp8)
  int64_t indices_row_stride;
  int m;
  int heads;
  int page_size;
  int ws_splits;
  int max_splits;
  int query_width;
  float scale;
};

template <bool FastDecode>
__device__ void read_short_split(const SplitKParams& p, int length);

template <bool IsFp8, bool HasDraft, bool Short = false, bool Bounded = false, bool FastDecode = false>
__global__ void __launch_bounds__(kThreads, 4)
    hy4_attn_splitk_kernel(const SplitKParams p) {
  const int split = blockIdx.x;
  const int h_base = blockIdx.y * 8;
  const int row = blockIdx.z;

  const int length = p.counts[row];
  if constexpr (Short) {
    if (Bounded || length <= kShortKeys) {
      read_short_split<FastDecode>(p, length);
      return;
    }
  }
  const int ns = compute_num_splits(length, p.max_splits);
  if (split >= ns) return;

  const int k_start = (split * length) / ns;
  const int k_end = ((split + 1) * length) / ns;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;   // 0..7 -> head offset within 8-head tile
  const int lane = tid & 31;   // 0..31 -> 4 groups x 4 elems = 16 latent elems + 2 rope elems
  const int h = h_base + warp;
  const bool head_ok = h < p.heads;

  // Bank-conflict-free element mapping: group g in 0..3, elem = g*128 + lane*4 + {0..3}.
  // Store Q_c as packed half2[8] (8 regs vs 16) so K4 hits 4 CTAs/SM with 0 stack spills.
  half2 q_c_h2[8];
  float q_r[2];
  float acc_r[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc_r[i] = 0.f;

  if (head_ok) {
    const half* qb = p.q + static_cast<int64_t>(row) * p.q_row_stride +
                     static_cast<int64_t>(h) * p.q_head_stride;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint2 q4 = __ldg(reinterpret_cast<const uint2*>(qb + g * 128 + lane * 4));
      q_c_h2[g * 2 + 0] = *reinterpret_cast<const half2*>(&q4.x);
      q_c_h2[g * 2 + 1] = *reinterpret_cast<const half2*>(&q4.y);
    }
    const uint32_t qr_u = __ldg(reinterpret_cast<const uint32_t*>(qb + kKvRank + lane * 2));
    const half2 qr_h = *reinterpret_cast<const half2*>(&qr_u);
    q_r[0] = __half2float(qr_h.x);
    q_r[1] = __half2float(qr_h.y);
  }

  float m_val = -INFINITY;
  float total = 0.f;

  // Cooperative 4-token KV buffer in shared memory (4.5 KB/CTA -> 4 CTAs/SM).
  __shared__ half smem_k[4][kKvRank];
  __shared__ half smem_kr[4][kRopeDim];

  const int tok_j = tid >> 6;   // 0..3
  const int t_lane = tid & 63;  // 0..63 (64 threads/token -> 8 latent elems + 1 rope elem)

  const int request = HasDraft ? (row / p.query_width) : row;
  const int history = HasDraft ? (length - (row % p.query_width) - 1) : length;

  for (int t = k_start; t < k_end; t += 4) {
    const int n_tok = (k_end - t) < 4 ? (k_end - t) : 4;
    if (tok_j < n_tok) {
      const int pos_n = t + tok_j;
      const bool in_history = !HasDraft || (pos_n < history);
      if constexpr (IsFp8) {
        const uint8_t* row_u8;
        if (in_history) {
          const int32_t slot =
              __ldg(p.indices + static_cast<int64_t>(request) * p.indices_row_stride + pos_n);
          const int64_t page = static_cast<int64_t>(slot / p.page_size);
          const int64_t off = static_cast<int64_t>(slot - static_cast<int32_t>(page) * p.page_size);
          row_u8 = reinterpret_cast<const uint8_t*>(p.kv_cache) +
                   page * p.kv_page_stride + off * p.kv_row_stride;
        } else {
          const int64_t draft_row =
              static_cast<int64_t>(request) * p.query_width + (pos_n - history);
          row_u8 = reinterpret_cast<const uint8_t*>(p.draft_kv) +
                   draft_row * p.draft_row_stride;
        }
        // Coalesced 64-bit load of 8 FP8 codes + group FP32 scale.
        const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(row_u8 + t_lane * 8));
        const int grp = t_lane >> 4;  // 0..3 (16 threads x 8 = 128 elems per group)
        const float sc = __ldg(reinterpret_cast<const float*>(row_u8 + kKvRank + grp * 4));
        if constexpr (FastDecode) {
          const uint2 lo = decode_legacy_fp8x4<true>(raw8.x, sc);
          const uint2 hi = decode_legacy_fp8x4<true>(raw8.y, sc);
          *reinterpret_cast<uint4*>(&smem_k[tok_j][t_lane * 8]) =
              make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          const uint32_t w0 = raw8.x;
          const uint32_t w1 = raw8.y;
          half2 out0, out1, out2, out3;
          out0.x = __float2half_rn(fp8_e4m3fn_to_fp32(w0 & 0xFFu) * sc);
          out0.y = __float2half_rn(fp8_e4m3fn_to_fp32((w0 >> 8) & 0xFFu) * sc);
          out1.x = __float2half_rn(fp8_e4m3fn_to_fp32((w0 >> 16) & 0xFFu) * sc);
          out1.y = __float2half_rn(fp8_e4m3fn_to_fp32((w0 >> 24) & 0xFFu) * sc);
          out2.x = __float2half_rn(fp8_e4m3fn_to_fp32(w1 & 0xFFu) * sc);
          out2.y = __float2half_rn(fp8_e4m3fn_to_fp32((w1 >> 8) & 0xFFu) * sc);
          out3.x = __float2half_rn(fp8_e4m3fn_to_fp32((w1 >> 16) & 0xFFu) * sc);
          out3.y = __float2half_rn(fp8_e4m3fn_to_fp32((w1 >> 24) & 0xFFu) * sc);
          uint4 pack;
          pack.x = *reinterpret_cast<const uint32_t*>(&out0);
          pack.y = *reinterpret_cast<const uint32_t*>(&out1);
          pack.z = *reinterpret_cast<const uint32_t*>(&out2);
          pack.w = *reinterpret_cast<const uint32_t*>(&out3);
          *reinterpret_cast<uint4*>(&smem_k[tok_j][t_lane * 8]) = pack;
        }
        smem_kr[tok_j][t_lane] =
            __ldg(reinterpret_cast<const half*>(row_u8 + kKvRank + 16) + t_lane);
      } else {
        const half* row_h;
        if (in_history) {
          const int32_t slot =
              __ldg(p.indices + static_cast<int64_t>(request) * p.indices_row_stride + pos_n);
          const int64_t page = static_cast<int64_t>(slot / p.page_size);
          const int64_t off = static_cast<int64_t>(slot - static_cast<int32_t>(page) * p.page_size);
          row_h = reinterpret_cast<const half*>(p.kv_cache) +
                  page * p.kv_page_stride + off * p.kv_row_stride;
        } else {
          const int64_t draft_row =
              static_cast<int64_t>(request) * p.query_width + (pos_n - history);
          row_h = reinterpret_cast<const half*>(p.draft_kv) +
                  draft_row * p.draft_row_stride;
        }
        *reinterpret_cast<uint4*>(&smem_k[tok_j][t_lane * 8]) =
            __ldg(reinterpret_cast<const uint4*>(row_h + t_lane * 8));
        smem_kr[tok_j][t_lane] = __ldg(row_h + kKvRank + t_lane);
      }
    }
    __syncthreads();

    if (head_ok) {
      for (int j = 0; j < n_tok; ++j) {
        uint2 k4_g[4];
        float dot = 0.f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          k4_g[g] = *reinterpret_cast<const uint2*>(&smem_k[j][g * 128 + lane * 4]);
          const half2 kh0 = *reinterpret_cast<const half2*>(&k4_g[g].x);
          const half2 kh1 = *reinterpret_cast<const half2*>(&k4_g[g].y);
          const half2 qh0 = q_c_h2[g * 2 + 0];
          const half2 qh1 = q_c_h2[g * 2 + 1];
          dot = fmaf(__half2float(qh0.x), __half2float(kh0.x), dot);
          dot = fmaf(__half2float(qh0.y), __half2float(kh0.y), dot);
          dot = fmaf(__half2float(qh1.x), __half2float(kh1.x), dot);
          dot = fmaf(__half2float(qh1.y), __half2float(kh1.y), dot);
        }
        const half2 kr_h = *reinterpret_cast<const half2*>(&smem_kr[j][lane * 2]);
        dot = fmaf(q_r[0], __half2float(kr_h.x), dot);
        dot = fmaf(q_r[1], __half2float(kr_h.y), dot);

        // Deterministic 32-lane warp all-reduce.
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float logit = dot * p.scale;
        const float new_m = fmaxf(m_val, logit);
        const float rescale = (m_val == -INFINITY) ? 0.f : expf(m_val - new_m);
        const float prob = expf(logit - new_m);
        total = total * rescale + prob;
        m_val = new_m;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const half2 kh0 = *reinterpret_cast<const half2*>(&k4_g[g].x);
          const half2 kh1 = *reinterpret_cast<const half2*>(&k4_g[g].y);
          acc_r[g * 4 + 0] = fmaf(prob, __half2float(kh0.x), acc_r[g * 4 + 0] * rescale);
          acc_r[g * 4 + 1] = fmaf(prob, __half2float(kh0.y), acc_r[g * 4 + 1] * rescale);
          acc_r[g * 4 + 2] = fmaf(prob, __half2float(kh1.x), acc_r[g * 4 + 2] * rescale);
          acc_r[g * 4 + 3] = fmaf(prob, __half2float(kh1.y), acc_r[g * 4 + 3] * rescale);
        }
      }
    }
    __syncthreads();
  }

  if (head_ok) {
    const int64_t slot_idx =
        (static_cast<int64_t>(row) * p.heads + h) * p.ws_splits + split;
    if (lane == 0) {
      p.state[slot_idx * 2 + 0] = m_val;
      p.state[slot_idx * 2 + 1] = total;
    }
    float* acc_dst = p.acc + slot_idx * kKvRank;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      float4 out4 = make_float4(
          acc_r[g * 4 + 0], acc_r[g * 4 + 1], acc_r[g * 4 + 2], acc_r[g * 4 + 3]);
      *reinterpret_cast<float4*>(acc_dst + g * 128 + lane * 4) = out4;
    }
  }
}

__global__ void __launch_bounds__(256, 3)
hy4_attn_swa_tensor_split(const SplitKParams p);

void attn_splitk_sm70(
    const at::Tensor& q,
    const at::Tensor& kv_cache,
    const std::optional<at::Tensor>& draft_kv,
    const at::Tensor& indices,
    const at::Tensor& counts,
    at::Tensor& state,
    at::Tensor& acc,
    double scale,
    int64_t max_splits,
    int64_t query_width,
    bool short_splits,
    bool prmt_fp8,
    bool swa_tensor) {
  TORCH_CHECK(q.is_cuda() && kv_cache.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kKvADim, "q must be [M, H, 576]");
  TORCH_CHECK(q.scalar_type() == at::kHalf, "q must be float16");
  TORCH_CHECK(q.stride(2) == 1, "q last dim must be contiguous");
  const int m = static_cast<int>(q.size(0));
  const int heads = static_cast<int>(q.size(1));
  const int ws_splits = static_cast<int>(state.size(2));
  TORCH_CHECK(m >= 1 && heads >= 1, "non-empty q required");
  TORCH_CHECK(state.is_contiguous() && acc.is_contiguous(), "state/acc must be contiguous");
  TORCH_CHECK(state.size(0) >= m && state.size(1) == heads && state.size(3) == 2);
  TORCH_CHECK(acc.size(0) >= m && acc.size(1) == heads && acc.size(2) == ws_splits &&
              acc.size(3) == kKvRank);
  TORCH_CHECK(max_splits >= 1 && max_splits <= ws_splits && max_splits <= kMaxSplitsCap,
              "invalid max_splits=", max_splits, " ws_splits=", ws_splits);

  const bool is_fp8 = kv_cache.scalar_type() == at::kByte;
  TORCH_CHECK(is_fp8 || kv_cache.scalar_type() == at::kHalf,
              "kv_cache must be uint8 (fp8_ds_mla) or float16");
  const bool has_draft = draft_kv.has_value();
  if (has_draft) {
    TORCH_CHECK(query_width > 0 && (m % query_width == 0),
                "invalid query_width=", query_width, " for m=", m);
    TORCH_CHECK(draft_kv->scalar_type() == kv_cache.scalar_type());
  }

  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  SplitKParams p{};
  p.q = reinterpret_cast<const half*>(q.const_data_ptr<at::Half>());
  p.kv_cache = kv_cache.const_data_ptr();
  p.draft_kv = has_draft ? draft_kv->const_data_ptr() : nullptr;
  p.indices = indices.const_data_ptr<int32_t>();
  p.counts = counts.const_data_ptr<int32_t>();
  p.state = state.mutable_data_ptr<float>();
  p.acc = acc.mutable_data_ptr<float>();
  p.q_row_stride = q.stride(0);
  p.q_head_stride = q.stride(1);
  p.kv_page_stride = kv_cache.stride(0);
  p.kv_row_stride = kv_cache.stride(1);
  p.draft_row_stride = has_draft ? draft_kv->stride(1) : 0;
  p.indices_row_stride = indices.stride(0);
  p.m = m;
  p.heads = heads;
  p.page_size = static_cast<int>(kv_cache.size(1));
  p.ws_splits = ws_splits;
  p.max_splits = static_cast<int>(max_splits);
  p.query_width = static_cast<int>(query_width);
  p.scale = static_cast<float>(scale);

  TORCH_CHECK(!short_splits || (is_fp8 && !has_draft && m == 1 &&
                                ws_splits >= kShortSplits && (heads == 8 || heads == 16)),
              "short splits require one FP8 query row, 8 or 16 heads, and 64 workspace splits");
  const dim3 grid(static_cast<unsigned>(short_splits ? kShortSplits : max_splits),
                  static_cast<unsigned>((heads + 7) / 8),
                  static_cast<unsigned>(m));
  if (swa_tensor && is_fp8 && prmt_fp8 && !has_draft && !short_splits &&
      m >= 2 && m <= 24 && heads == 16 && indices.size(1) <= kShortKeys &&
      indices.size(1) <= 32 * max_splits &&
      p.kv_row_stride % 16 == 0 && p.kv_page_stride % 16 == 0 &&
      reinterpret_cast<uintptr_t>(p.kv_cache) % 16 == 0 &&
      p.q_head_stride % 4 == 0 && p.q_row_stride % 4 == 0 &&
      reinterpret_cast<uintptr_t>(p.q) % 8 == 0) {
    hy4_attn_swa_tensor_split<<<grid, kThreads, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const auto launch_fp8 = [&](auto fast_decode) {
    constexpr bool fast = decltype(fast_decode)::value;
    if (short_splits) {
      if (indices.size(1) <= kShortKeys) {
        hy4_attn_splitk_kernel<true, false, true, true, fast><<<grid, kThreads, 0, stream>>>(p);
      } else {
        hy4_attn_splitk_kernel<true, false, true, false, fast><<<grid, kThreads, 0, stream>>>(p);
      }
    } else if (has_draft) {
      hy4_attn_splitk_kernel<true, true, false, false, fast><<<grid, kThreads, 0, stream>>>(p);
    } else {
      hy4_attn_splitk_kernel<true, false, false, false, fast><<<grid, kThreads, 0, stream>>>(p);
    }
  };
  if (is_fp8) {
    if (prmt_fp8) {
      launch_fp8(std::true_type{});
    } else {
      launch_fp8(std::false_type{});
    }
  } else {
    if (has_draft) {
      hy4_attn_splitk_kernel<false, true><<<grid, kThreads, 0, stream>>>(p);
    } else {
      hy4_attn_splitk_kernel<false, false><<<grid, kThreads, 0, stream>>>(p);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void attn_splitk_sm70_meta(
    const at::Tensor& q,
    const at::Tensor& kv_cache,
    const std::optional<at::Tensor>& draft_kv,
    const at::Tensor& indices,
    const at::Tensor& counts,
    at::Tensor& state,
    at::Tensor& acc,
    double scale,
    int64_t max_splits,
    int64_t query_width,
    bool short_splits,
    bool prmt_fp8,
    bool swa_tensor) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kKvADim);
  TORCH_CHECK(max_splits >= 1 && max_splits <= kMaxSplitsCap);
}

// =============================================================================
// K5: Cooperative split-K merge + absorbed W_uv BMM + elementwise gate_sig
// =============================================================================

struct MergeVGateParams {
  const float* state;          // [>=M, H, ws_splits, 2]
  const float* acc;            // [>=M, H, ws_splits, 512]
  const int32_t* counts;       // [M]
  const float* sinks;          // [H]
  const half* w_uv;            // [H, 256, 512] row-contiguous, head stride = w_uv_head_stride
  const half* gate_sig;        // [M, H * 256] contiguous
  half* o_latent;              // [H, M, 512] scratch
  half* out;                   // [M, H * 256] contiguous
  int64_t w_uv_head_stride;
  const uint8_t* uv8;
  int m;
  int heads;
  int ws_splits;
  int max_splits;
  bool short_splits;
};

#define HY4_F7_OUT_MMA(C, A0, A1, B0, B1)                           \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};"                                  \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ int out_acc_row(int i, int lane) {
  return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}
__device__ __forceinline__ int out_acc_col(int i, int lane) {
  return (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
}
__device__ __forceinline__ uint4 out_zero4() { return make_uint4(0, 0, 0, 0); }

__device__ __forceinline__ uint32_t pack_halves(half lo, half hi) {
  return __half_as_ushort(lo) | (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

// One CTA consumes eight packed keys for eight heads, with no online rescaling
// within the split. Four independent m8n8k4 groups per warp accumulate QK over
// disjoint dimensions, then cover separate output columns for PV.
template <bool FastDecode>
__device__ void read_short_split(const SplitKParams& p, int length) {
  const int split = blockIdx.x;
  const int row = blockIdx.z;
  const int start = split * kShortTile;
  if (start >= length) return;
  const int live = min(kShortTile, length - start);
  const int head_base = blockIdx.y * 8;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int fragment_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kPackedStride = kKvADim + 4;
  __shared__ __align__(8) half key[8][kPackedStride];
  __shared__ volatile float dot_parts[8][8][8];
  __shared__ __align__(16) half probability[8][8];

  uint4 raw = make_uint4(0, 0, 0, 0);
  float scale = 0.f;
  uint32_t rope = 0;
  if (warp < live) {
    const int slot = __ldg(p.indices + row * p.indices_row_stride + start + warp);
    const uint8_t* src = static_cast<const uint8_t*>(p.kv_cache) +
                         static_cast<int64_t>(slot / p.page_size) * p.kv_page_stride +
                         (slot % p.page_size) * p.kv_row_stride;
    raw = __ldg(reinterpret_cast<const uint4*>(src + lane * 16));
    scale = __ldg(reinterpret_cast<const float*>(src + kKvRank) + (lane >> 3)) * 256.f;
    rope = __ldg(reinterpret_cast<const uint32_t*>(src + kKvRank + 16) + lane);
  }
  const uint32_t codes[] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
  for (int word = 0; word < 4; ++word) {
    if constexpr (FastDecode) {
      if (!fp8_has_nan(codes[word])) {
        *reinterpret_cast<uint2*>(&key[warp][lane * 16 + word * 4]) =
            fp8x4_to_half4(codes[word], scale);
        continue;
      }
    }
#pragma unroll
    for (int byte = 0; byte < 4; ++byte) {
      const uint32_t code = (codes[word] >> (byte * 8)) & 0xffu;
      const uint16_t half_bits = ((code & 0x80u) << 8) | ((code & 0x7fu) << 7);
      const float value = (code & 0x7fu) == 0x7fu
          ? __int_as_float(0x7fc00000) : __half2float(__ushort_as_half(half_bits)) * scale;
      key[warp][lane * 16 + word * 4 + byte] = __float2half_rn(value);
    }
  }
  *reinterpret_cast<uint32_t*>(&key[warp][kKvRank + lane * 2]) = rope;
  __syncthreads();

  const half* query = p.q + row * p.q_row_stride +
                      (head_base + fragment_row) * p.q_head_stride;
  float logits[8] = {};
  // Cover 144 MMA steps across 32 independent fragments.
#pragma unroll
  for (int base = 0; base < kKvADim; base += 128) {
    const int d = base + (warp * 4 + quad) * 4;
    uint2 a = make_uint2(0, 0);
    uint2 b = make_uint2(0, 0);
    if (d < kKvADim) {
      a = __ldg(reinterpret_cast<const uint2*>(query + d));
      b = *reinterpret_cast<const uint2*>(&key[fragment_row][d]);
    }
    HY4_F7_OUT_MMA(logits, a.x, a.y, b.x, b.y);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = out_acc_row(i, lane);
    const int c = out_acc_col(i, lane);
    float sum = __shfl_sync(0xffffffffu, logits[i], lane & ~12);
#pragma unroll
    for (int q = 1; q < 4; ++q) {
      sum += __shfl_sync(0xffffffffu, logits[i], (lane & ~12) | (q << 2));
    }
    if (quad == 0) dot_parts[warp][r][c] = sum;
  }
  __syncthreads();

  // Process one key per lane. Softmax reductions use eight-lane groups,
  // with round-to-half only on the probabilities fed to PV.
  if (tid < 8 * kShortTile) {
    const int h = tid / kShortTile;
    const int n = tid % kShortTile;
    float dot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) dot += dot_parts[w][h][n];
    const float score = n < live ? dot * p.scale : -INFINITY;
    float maximum = score;
#pragma unroll
    for (int delta = kShortTile / 2; delta > 0; delta /= 2) {
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta, kShortTile));
    }
    const float prob = expf(score - maximum);
    probability[h][n] = __float2half_rn(prob);
    // Accumulate probabilities in key order.
    float total = __shfl_sync(0xffffffffu, prob, 0, kShortTile);
#pragma unroll
    for (int i = 1; i < kShortTile; ++i) total += __shfl_sync(0xffffffffu, prob, i, kShortTile);
    if (n == 0) {
      const int64_t index =
          (static_cast<int64_t>(row) * p.heads + head_base + h) * p.ws_splits + split;
      p.state[2 * index] = maximum;
      p.state[2 * index + 1] = total;
    }
  }
  __syncthreads();

  const uint4 probs = *reinterpret_cast<const uint4*>(probability[fragment_row]);
#pragma unroll
  for (int base = 0; base < kKvRank; base += 256) {
    const int col = base + (warp * 4 + quad) * 8;
    const int d = col + fragment_row;
    float values[8] = {};
    const uint32_t k01 = pack_halves(key[0][d], key[1][d]);
    const uint32_t k23 = pack_halves(key[2][d], key[3][d]);
    const uint32_t k45 = pack_halves(key[4][d], key[5][d]);
    const uint32_t k67 = pack_halves(key[6][d], key[7][d]);
    HY4_F7_OUT_MMA(values, probs.x, probs.y, k01, k23);
    HY4_F7_OUT_MMA(values, probs.z, probs.w, k45, k67);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int64_t index =
          (static_cast<int64_t>(row) * p.heads + head_base + out_acc_row(i, lane)) *
              p.ws_splits + split;
      p.acc[index * kKvRank + col + out_acc_col(i, lane)] = values[i];
    }
  }
}

// Compute up to 32 keys in each legacy SWA partition. Two warps share the
// QK reduction for each group of eight keys. The merge sees one FP32
// numerator and two FP32 softmax statistics per head and partition.
__global__ void __launch_bounds__(256, 3)
hy4_attn_swa_tensor_split(const SplitKParams p) {
  const int row = blockIdx.z;
  const int split = blockIdx.x;
  const int head_base = blockIdx.y * 8;
  const int length = p.counts[row];
  const int ns = compute_num_splits(length, p.max_splits);
  if (split >= ns) return;
  const int start = split * length / ns;
  const int live = (split + 1) * length / ns - start;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int quad = (lane >> 2) & 3;
  const int frag = (lane & 3) + ((lane & 16) ? 4 : 0);
  constexpr int kKeys = 32;
  constexpr int kPackedStride = kKvADim + 8;
  __shared__ __align__(16) half keys[kKeys][kPackedStride];
  __shared__ float scores[2][8][kKeys];
  __shared__ __align__(16) half probs[8][kKeys];

  const int groups = (live + 7) / 8;
#pragma unroll 1
  for (int j = warp; j < groups * 8; j += 8) {
    uint4 codes = {};
    uint32_t rope = 0;
    float scale = 0.f;
    if (j < live) {
      const int slot = __ldg(p.indices + row * p.indices_row_stride + start + j);
      const int page = slot / p.page_size;
      const auto* src = static_cast<const uint8_t*>(p.kv_cache) +
                        page * p.kv_page_stride + (slot - page * p.page_size) * p.kv_row_stride;
      codes = __ldg(reinterpret_cast<const uint4*>(src) + lane);
      scale = __ldg(reinterpret_cast<const float*>(src + kKvRank) + (lane >> 3));
      rope = __ldg(reinterpret_cast<const uint32_t*>(src + kKvRank + 16) + lane);
    }
    const uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      *reinterpret_cast<uint2*>(&keys[j][lane * 16 + i * 4]) =
          decode_legacy_fp8x4<true>(words[i], scale);
    }
    reinterpret_cast<uint32_t*>(keys[j] + kKvRank)[lane] = rope;
  }
  __syncthreads();

  const int group = warp / 2;
  const int k_half = warp % 2;
  if (group < groups) {
    const half* query = p.q + row * p.q_row_stride + (head_base + frag) * p.q_head_stride;
    float dots[8] = {};
    __syncwarp();
#pragma unroll 1
    for (int offset = 0; offset < kKvADim; offset += 32) {
      const int d = k_half * 16 + quad * 4 + offset;
      const uint2 q = __ldg(reinterpret_cast<const uint2*>(query + d));
      const uint2 k = *reinterpret_cast<const uint2*>(&keys[group * 8 + frag][d]);
      HY4_F7_OUT_MMA(dots, q.x, q.y, k.x, k.y);
    }
    __syncwarp();
    float quad_sums[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float sum = __shfl_sync(0xffffffffu, dots[i], lane & ~12);
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        sum += __shfl_sync(0xffffffffu, dots[i], (lane & ~12) | (q << 2));
      }
      quad_sums[i] = sum;
    }
    if (quad == 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        scores[k_half][out_acc_row(i, lane)][group * 8 + out_acc_col(i, lane)] = quad_sums[i];
      }
    }
  }
  __syncthreads();

  const float score = lane < live
      ? (scores[0][warp][lane] + scores[1][warp][lane]) * p.scale
      : -INFINITY;
  float maximum = score;
  __syncwarp();
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
  }
  const float prob = expf(score - maximum);
  probs[warp][lane] = __float2half_rn(prob);
  float total = prob;
  __syncwarp();
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    total += __shfl_xor_sync(0xffffffffu, total, offset);
  }
  if (lane == 0) {
    const int64_t slot = (static_cast<int64_t>(row) * p.heads + head_base + warp) *
                          p.ws_splits + split;
    p.state[slot * 2] = maximum;
    p.state[slot * 2 + 1] = total;
  }
  __syncthreads();

  __syncwarp();
#pragma unroll 1
  for (int base = 0; base < kKvRank; base += 256) {
    const int col = base + (warp * 4 + quad) * 8;
    const int d = col + frag;
    float values[8] = {};
#pragma unroll 1
    for (int j = 0; j < groups * 8; j += 4) {
      const uint2 a = *reinterpret_cast<const uint2*>(&probs[frag][j]);
      const uint32_t b0 = pack_halves(keys[j][d], keys[j + 1][d]);
      const uint32_t b1 = pack_halves(keys[j + 2][d], keys[j + 3][d]);
      HY4_F7_OUT_MMA(values, a.x, a.y, b0, b1);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int64_t slot = (static_cast<int64_t>(row) * p.heads + head_base +
                            out_acc_row(i, lane)) * p.ws_splits + split;
      p.acc[slot * kKvRank + col + out_acc_col(i, lane)] = values[i];
    }
  }
}


// One CTA owns eight heads of one query. Keep the 16-key online softmax
// boundary of the Triton reader, including its FP16 probability rounding.
//
// Mode bits (HY4_PF_ATTN_FIX) bring the reader closer to the Triton FMA chains:
//   kPrefillPromotePv: each 16-key tile's PV product starts from zero in the
//     HMMA accumulator and is added to the FP32 running output with RN, as in
//     Triton's acc * rescale + p @ v. Volta HMMA truncates when it accumulates,
//     so feeding the running output through 512 sparse-layer HMMAs biases it.
//   kPrefillPromoteQk: the same for each four-channel QK step.
//   kPrefillDivFull: normalize with div.full.f32 like the compiled Triton reader.
//   kPrefillPromotePvStep: start every four-key PV HMMA from zero and add it to
//     the FP32 output with RN, so no running sum passes through HMMA.
constexpr int kPrefillPromotePv = 1;
constexpr int kPrefillPromoteQk = 2;
constexpr int kPrefillDivFull = 4;
constexpr int kPrefillPromotePvStep = 8;

struct PrefillParams {
  const half* q;
  const char* cache;
  const int32_t* slots;
  const int32_t* counts;
  const float* sinks;
  half* out;
  float* partial;
  float* lse;
  int64_t q_row_stride, q_head_stride;
  int64_t cache_page_bytes, cache_row_bytes, slots_stride;
  int heads, page;
  float scale;
};

// Match Triton's FP32 base conversion and approximate exponent instruction.
__device__ __forceinline__ float prefill_exp(float x) {
  float result;
  const float exponent = x * 1.4426950408889634f;
  asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(exponent));
  return result;
}

template <bool IsFp8, int Mode>
__global__ void __launch_bounds__(256, 3)
hy4_paged_prefill(const PrefillParams p) {
  constexpr bool PromotePvStep = Mode & kPrefillPromotePvStep;
  constexpr bool PromotePv = (Mode & kPrefillPromotePv) && !PromotePvStep;
  constexpr bool PromoteQk = Mode & kPrefillPromoteQk;
  constexpr bool DivFull = Mode & kPrefillDivFull;
  constexpr int Tile = 16;
  // The four quadpairs read adjacent 8-byte vectors for each key.
  // Stagger successive keys by eight shared-memory banks.
  constexpr int KeyStride = kKvADim + 16;
  const int row = blockIdx.x;
  const int head_base = blockIdx.y * 8;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int length = p.counts[row];
  __shared__ __align__(16) half keys[Tile][KeyStride];
  __shared__ volatile float scores[4][8][Tile];
  __shared__ volatile float rope_scores[4][8][Tile];
  __shared__ __align__(16) half probs[8][Tile];
  __shared__ float rescale[8];
  __shared__ float inv_denominator[8];
  __shared__ float denominator[8];

  const int h = tid / Tile;
  const int n = tid % Tile;
  const int head = head_base + h;
  float maximum = -INFINITY;
  float total = 0.f;
  if (h < 8 && head < p.heads && p.sinks) {
    maximum = p.sinks[head];
    total = 1.f;
  }

  // Duplicate the final real head to fill an incomplete tile.
  const int q_head = min(head_base + frag, p.heads - 1);
  const half* query = p.q + row * p.q_row_stride + q_head * p.q_head_stride;
  const int pv_col = (warp * 4 + quad) * 8;
  float values[2][8] = {};
#pragma unroll 1
  for (int start = 0; start < length; start += Tile) {
    const int live = min(Tile, length - start);
    // The selectors have already applied causal/window masks. Each live
    // entry here is a physical slot and the rest of the tile is padding.
#pragma unroll 1
    for (int j = warp; j < Tile; j += 8) {
      const char* src = nullptr;
      if (j < live) {
        const int slot = p.slots[row * p.slots_stride + start + j];
        const int block = slot / p.page;
        src = p.cache + block * p.cache_page_bytes +
              (slot - block * p.page) * p.cache_row_bytes;
      }
      if constexpr (IsFp8) {
        uint4 codes = {};
        uint32_t rope = 0;
        float scale = 0.f;
        if (src) {
          codes = __ldg(reinterpret_cast<const uint4*>(src) + lane);
          scale = __ldg(reinterpret_cast<const float*>(src + kKvRank) + (lane >> 3));
          rope = __ldg(reinterpret_cast<const uint32_t*>(src + kKvRank + 16) + lane);
        }
        const uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          *reinterpret_cast<uint2*>(&keys[j][lane * 16 + i * 4]) =
              decode_legacy_fp8x4<true>(words[i], scale);
        }
        reinterpret_cast<uint32_t*>(keys[j] + kKvRank)[lane] = rope;
      } else {
        auto* dst = reinterpret_cast<uint4*>(keys[j]);
        const auto* packed = reinterpret_cast<const uint4*>(src);
        dst[lane] = src ? __ldg(packed + lane) : uint4{};
        dst[lane + 32] = src ? __ldg(packed + lane + 32) : uint4{};
        if (lane < 8) {
          reinterpret_cast<uint4*>(keys[j] + kKvRank)[lane] =
              src ? __ldg(reinterpret_cast<const uint4*>(src + 2 * kKvRank) + lane) : uint4{};
        }
      }
    }
    __syncthreads();

    const half* key = keys[(warp / 4) * 8 + frag];
    const int split_dim = (warp % 4 * 4 + quad) * 4;
    float dots[8] = {};
    __syncwarp();
#pragma unroll 1
    for (int offset = 0; offset < kKvRank / 4; offset += 16) {
      const int d = offset + (warp % 4) * (kKvRank / 4) + quad * 4;
      const uint2 a = __ldg(reinterpret_cast<const uint2*>(query + d));
      const uint2 b = *reinterpret_cast<const uint2*>(key + d);
      if constexpr (PromoteQk) {
        float step[8] = {};
        HY4_F7_OUT_MMA(step, a.x, a.y, b.x, b.y);
#pragma unroll
        for (int i = 0; i < 8; ++i) dots[i] = __fadd_rn(dots[i], step[i]);
      } else {
        HY4_F7_OUT_MMA(dots, a.x, a.y, b.x, b.y);
      }
    }
    const int rope_dim = kKvRank + split_dim;
    const uint2 qr = __ldg(reinterpret_cast<const uint2*>(query + rope_dim));
    const uint2 kr = *reinterpret_cast<const uint2*>(key + rope_dim);
    float rope_dot[8] = {};
    __syncwarp();
    HY4_F7_OUT_MMA(rope_dot, qr.x, qr.y, kr.x, kr.y);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float latent_sum = dots[i] + __shfl_xor_sync(0xffffffffu, dots[i], 4);
      float rope_sum = rope_dot[i] + __shfl_xor_sync(0xffffffffu, rope_dot[i], 4);
      latent_sum += __shfl_xor_sync(0xffffffffu, latent_sum, 8);
      rope_sum += __shfl_xor_sync(0xffffffffu, rope_sum, 8);
      if (quad == 0) {
        const int h = out_acc_row(i, lane);
        const int n = (warp / 4) * 8 + out_acc_col(i, lane);
        scores[warp % 4][h][n] = latent_sum;
        rope_scores[warp % 4][h][n] = rope_sum;
      }
    }
    __syncthreads();

    if (h < 8) {
      const float latent_sum = (scores[0][h][n] + scores[1][h][n]) +
                               (scores[2][h][n] + scores[3][h][n]);
      const float rope_sum = (rope_scores[0][h][n] + rope_scores[1][h][n]) +
                             (rope_scores[2][h][n] + rope_scores[3][h][n]);
      const float score = n < live ? (latent_sum + rope_sum) * p.scale : -INFINITY;
      float tile_max = score;
      __syncwarp();
#pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset, Tile));
      }
      const float next_max = fmaxf(maximum, tile_max);
      const float alpha = prefill_exp(maximum - next_max);
      const float prob = prefill_exp(score - next_max);
      maximum = next_max;
      probs[h][n] = __float2half_rn(prob);
      float sum = prob;
      __syncwarp();
#pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, Tile);
      }
      total = total * alpha + sum;
      if (n == 0) rescale[h] = alpha;
    }
    __syncthreads();

#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        values[part][i] = __fmul_rn(values[part][i], rescale[out_acc_row(i, lane)]);
      }
    }
    float tile_values[2][8] = {};
    float (&pv)[2][8] = PromotePv ? tile_values : values;
    __syncwarp();
#pragma unroll 1
    for (int j = 0; j < Tile; j += 4) {
      const uint2 a = *reinterpret_cast<const uint2*>(&probs[frag][j]);
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        const int d = part * 256 + pv_col + frag;
        const uint32_t b0 = pack_halves(keys[j][d], keys[j + 1][d]);
        const uint32_t b1 = pack_halves(keys[j + 2][d], keys[j + 3][d]);
        if constexpr (PromotePvStep) {
          float step[8] = {};
          HY4_F7_OUT_MMA(step, a.x, a.y, b0, b1);
#pragma unroll
          for (int i = 0; i < 8; ++i) values[part][i] = __fadd_rn(values[part][i], step[i]);
        } else {
          HY4_F7_OUT_MMA(pv[part], a.x, a.y, b0, b1);
        }
      }
    }
    if constexpr (PromotePv) {
#pragma unroll
      for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int i = 0; i < 8; ++i) values[part][i] = __fadd_rn(values[part][i], tile_values[part][i]);
      }
    }
    __syncthreads();
  }

  if (h < 8 && n == 0) {
    inv_denominator[h] = length || p.sinks ? __frcp_rn(total) : 1.f;
    denominator[h] = length || p.sinks ? total : 1.f;
    if (p.lse && head < p.heads) {
      p.lse[static_cast<int64_t>(row) * p.heads + head] = maximum + logf(total);
    }
  }
  __syncthreads();
#pragma unroll
  for (int part = 0; part < 2; ++part) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int relative_head = out_acc_row(i, lane);
      const int output_head = head_base + relative_head;
      if (output_head < p.heads) {
        const int64_t index = (static_cast<int64_t>(row) * p.heads + output_head) *
                              kKvRank + part * 256 + pv_col + out_acc_col(i, lane);
        float v;
        if constexpr (DivFull) {
          asm("div.full.f32 %0, %1, %2;" : "=f"(v) : "f"(values[part][i]), "f"(denominator[relative_head]));
        } else {
          v = values[part][i] * inv_denominator[relative_head];
        }
        if (p.partial) p.partial[index] = v;
        else p.out[index] = __float2half_rn(v);
      }
    }
  }
}


// =============================================================================
// Wave 2B: Multi-head (H=16) SWA prefill on 1-pass unpacked FP16 KV
// Eliminates per-CTA FP8 decode (820x reduction), window_indices materialization,
// and doubles KV SMEM + pack_halves reuse across all 16 local SWA heads.
// Bit-exact to hy4_paged_prefill for Mode=0 and Mode=8 (kPrefillPromotePvStep).
// =============================================================================

template <bool IsFp8>
__global__ void swa_unpack_kv_kernel(
    const char* __restrict__ cache,
    const int32_t* __restrict__ block_table,
    half* __restrict__ k_buf,
    int64_t cache_page_bytes,
    int64_t cache_row_bytes,
    int page,
    int k_min,
    int num_k) {
  const int i = blockIdx.x;
  if (i >= num_k) return;
  const int lane = threadIdx.x;  // 0..31
  const int pos = k_min + i;
  const int block = __ldg(block_table + pos / page);
  const int off = pos - (pos / page) * page;
  const char* src = cache + static_cast<int64_t>(block) * cache_page_bytes +
                    static_cast<int64_t>(off) * cache_row_bytes;
  half* dst = k_buf + static_cast<int64_t>(i) * kKvADim;
  if constexpr (IsFp8) {
    const uint4 codes = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const float scale = __ldg(reinterpret_cast<const float*>(src + kKvRank) + (lane >> 3));
    const uint32_t rope = __ldg(reinterpret_cast<const uint32_t*>(src + kKvRank + 16) + lane);
    const uint32_t words[] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      *reinterpret_cast<uint2*>(dst + lane * 16 + u * 4) =
          decode_legacy_fp8x4<true>(words[u], scale);
    }
    reinterpret_cast<uint32_t*>(dst + kKvRank)[lane] = rope;
  } else {
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    dst4[lane] = __ldg(src4 + lane);
    dst4[lane + 32] = __ldg(src4 + lane + 32);
    if (lane < 8) {
      reinterpret_cast<uint4*>(dst + kKvRank)[lane] =
          __ldg(reinterpret_cast<const uint4*>(src + 2 * kKvRank) + lane);
    }
  }
}

struct SwaPrefillH16Params {
  const half* q;        // [rows, 16, 576]
  const half* k_buf;    // [num_k, 576] contiguous FP16
  const float* sinks;   // [16]
  half* out;            // [rows, 16, 512]
  int64_t q_row_stride, q_head_stride;
  int prefix, k_min, window;
  float scale;
};

template <int Mode>
__global__ void __launch_bounds__(256, 2)
hy4_swa_prefill_h16(const SwaPrefillH16Params p) {
  constexpr bool PromotePvStep = Mode & kPrefillPromotePvStep;
  constexpr int Tile = 16;
  constexpr int KeyStride = kKvADim + 16;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int q_pos = p.prefix + row;
  const int win_start = max(0, q_pos - p.window + 1);
  const int q_k0 = win_start - p.k_min;
  const int length = q_pos + 1 - win_start;

  __shared__ __align__(16) half keys[Tile][KeyStride];
  __shared__ volatile float scores[2][4][8][Tile];
  __shared__ volatile float rope_scores[2][4][8][Tile];
  __shared__ __align__(16) half probs[16][Tile];
  __shared__ float rescale[16];
  __shared__ float inv_denominator[16];

  const int h_all = tid / Tile;  // 0..15 (ALL 256 threads active in softmax!)
  const int n = tid % Tile;      // 0..15
  const int hg = h_all >> 3;     // 0 or 1
  const int h8 = h_all & 7;      // 0..7
  float maximum = p.sinks[h_all];
  float total = 1.f;

  const half* query0 = p.q + static_cast<int64_t>(row) * p.q_row_stride +
                       static_cast<int64_t>(frag) * p.q_head_stride;
  const half* query1 = p.q + static_cast<int64_t>(row) * p.q_row_stride +
                       static_cast<int64_t>(8 + frag) * p.q_head_stride;
  const int pv_col = (warp * 4 + quad) * 8;
  float values0[2][8] = {};
  float values1[2][8] = {};

#pragma unroll 1
  for (int start = 0; start < length; start += Tile) {
    const int live = min(Tile, length - start);
#pragma unroll 1
    for (int j = warp; j < Tile; j += 8) {
      const half* src = j < live ? (p.k_buf + static_cast<int64_t>(q_k0 + start + j) * kKvADim) : nullptr;
      auto* dst4 = reinterpret_cast<uint4*>(keys[j]);
      const auto* src4 = reinterpret_cast<const uint4*>(src);
      dst4[lane] = src ? __ldg(src4 + lane) : uint4{};
      dst4[lane + 32] = src ? __ldg(src4 + lane + 32) : uint4{};
      if (lane < 8) {
        reinterpret_cast<uint4*>(keys[j] + kKvRank)[lane] =
            src ? __ldg(reinterpret_cast<const uint4*>(src + kKvRank) + lane) : uint4{};
      }
    }
    __syncthreads();

    const half* key = keys[(warp / 4) * 8 + frag];
    const int split_dim = (warp % 4 * 4 + quad) * 4;
    float dots0[8] = {};
    float dots1[8] = {};
    __syncwarp();
#pragma unroll 1
    for (int offset = 0; offset < kKvRank / 4; offset += 16) {
      const int d = offset + (warp % 4) * (kKvRank / 4) + quad * 4;
      const uint2 b = *reinterpret_cast<const uint2*>(key + d);
      const uint2 a0 = __ldg(reinterpret_cast<const uint2*>(query0 + d));
      const uint2 a1 = __ldg(reinterpret_cast<const uint2*>(query1 + d));
      HY4_F7_OUT_MMA(dots0, a0.x, a0.y, b.x, b.y);
      HY4_F7_OUT_MMA(dots1, a1.x, a1.y, b.x, b.y);
    }
    const int rope_dim = kKvRank + split_dim;
    const uint2 kr = *reinterpret_cast<const uint2*>(key + rope_dim);
    const uint2 qr0 = __ldg(reinterpret_cast<const uint2*>(query0 + rope_dim));
    const uint2 qr1 = __ldg(reinterpret_cast<const uint2*>(query1 + rope_dim));
    float rdot0[8] = {};
    float rdot1[8] = {};
    __syncwarp();
    HY4_F7_OUT_MMA(rdot0, qr0.x, qr0.y, kr.x, kr.y);
    HY4_F7_OUT_MMA(rdot1, qr1.x, qr1.y, kr.x, kr.y);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float ls0 = dots0[i] + __shfl_xor_sync(0xffffffffu, dots0[i], 4);
      float rs0 = rdot0[i] + __shfl_xor_sync(0xffffffffu, rdot0[i], 4);
      ls0 += __shfl_xor_sync(0xffffffffu, ls0, 8);
      rs0 += __shfl_xor_sync(0xffffffffu, rs0, 8);
      float ls1 = dots1[i] + __shfl_xor_sync(0xffffffffu, dots1[i], 4);
      float rs1 = rdot1[i] + __shfl_xor_sync(0xffffffffu, rdot1[i], 4);
      ls1 += __shfl_xor_sync(0xffffffffu, ls1, 8);
      rs1 += __shfl_xor_sync(0xffffffffu, rs1, 8);
      if (quad == 0) {
        const int hr = out_acc_row(i, lane);
        const int nc = (warp / 4) * 8 + out_acc_col(i, lane);
        scores[0][warp % 4][hr][nc] = ls0;
        rope_scores[0][warp % 4][hr][nc] = rs0;
        scores[1][warp % 4][hr][nc] = ls1;
        rope_scores[1][warp % 4][hr][nc] = rs1;
      }
    }
    __syncthreads();

    {
      const float latent_sum = (scores[hg][0][h8][n] + scores[hg][1][h8][n]) +
                               (scores[hg][2][h8][n] + scores[hg][3][h8][n]);
      const float rope_sum = (rope_scores[hg][0][h8][n] + rope_scores[hg][1][h8][n]) +
                             (rope_scores[hg][2][h8][n] + rope_scores[hg][3][h8][n]);
      const float score = n < live ? (latent_sum + rope_sum) * p.scale : -INFINITY;
      float tile_max = score;
      __syncwarp();
#pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset, Tile));
      }
      const float next_max = fmaxf(maximum, tile_max);
      const float alpha = prefill_exp(maximum - next_max);
      const float prob = prefill_exp(score - next_max);
      maximum = next_max;
      probs[h_all][n] = __float2half_rn(prob);
      float sum = prob;
      __syncwarp();
#pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, Tile);
      }
      total = total * alpha + sum;
      if (n == 0) rescale[h_all] = alpha;
    }
    __syncthreads();

#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = out_acc_row(i, lane);
        values0[part][i] = __fmul_rn(values0[part][i], rescale[r]);
        values1[part][i] = __fmul_rn(values1[part][i], rescale[8 + r]);
      }
    }
    __syncwarp();
#pragma unroll 1
    for (int j = 0; j < Tile; j += 4) {
      const uint2 a0 = *reinterpret_cast<const uint2*>(&probs[frag][j]);
      const uint2 a1 = *reinterpret_cast<const uint2*>(&probs[8 + frag][j]);
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        const int d = part * 256 + pv_col + frag;
        const uint32_t b0 = pack_halves(keys[j][d], keys[j + 1][d]);
        const uint32_t b1 = pack_halves(keys[j + 2][d], keys[j + 3][d]);
        if constexpr (PromotePvStep) {
          float s0[8] = {};
          HY4_F7_OUT_MMA(s0, a0.x, a0.y, b0, b1);
#pragma unroll
          for (int i = 0; i < 8; ++i) values0[part][i] = __fadd_rn(values0[part][i], s0[i]);
          float s1[8] = {};
          HY4_F7_OUT_MMA(s1, a1.x, a1.y, b0, b1);
#pragma unroll
          for (int i = 0; i < 8; ++i) values1[part][i] = __fadd_rn(values1[part][i], s1[i]);
        } else {
          HY4_F7_OUT_MMA(values0[part], a0.x, a0.y, b0, b1);
          HY4_F7_OUT_MMA(values1[part], a1.x, a1.y, b0, b1);
        }
      }
    }
    __syncthreads();
  }

  if (n == 0) {
    inv_denominator[h_all] = __frcp_rn(total);
  }
  __syncthreads();
#pragma unroll
  for (int part = 0; part < 2; ++part) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = out_acc_row(i, lane);
      const int col = part * 256 + pv_col + out_acc_col(i, lane);
      const int64_t idx0 = (static_cast<int64_t>(row) * 16 + r) * kKvRank + col;
      const int64_t idx1 = (static_cast<int64_t>(row) * 16 + 8 + r) * kKvRank + col;
      p.out[idx0] = __float2half_rn(values0[part][i] * inv_denominator[r]);
      p.out[idx1] = __float2half_rn(values1[part][i] * inv_denominator[8 + r]);
    }
  }
}

void swa_prefill_h16_sm70(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& sinks,
    const torch::Tensor& out,
    int64_t prefix,
    int64_t window,
    double scale,
    int64_t mode) {
  const int rows = static_cast<int>(q.size(0));
  const int heads = static_cast<int>(q.size(1));
  const bool fp8 = cache.scalar_type() == at::kByte;
  TORCH_CHECK(heads == 16 && q.scalar_type() == at::kHalf && q.size(2) == kKvADim && q.stride(2) == 1);
  TORCH_CHECK(fp8 ? cache.size(2) == 656 : (cache.scalar_type() == at::kHalf && cache.size(2) == kKvADim));
  TORCH_CHECK(cache.stride(2) == 1 && block_table.dim() == 1 && block_table.is_contiguous());
  TORCH_CHECK(sinks.is_contiguous() && sinks.numel() == 16);
  TORCH_CHECK(out.is_contiguous() && out.sizes() == at::IntArrayRef({rows, 16, kKvRank}));
  TORCH_CHECK(mode == 0 || mode == 8, "swa_prefill_h16_sm70 supports mode 0 or 8");
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int k_min = static_cast<int>(prefix - window + 1 > 0 ? prefix - window + 1 : 0);
  const int num_k = static_cast<int>(prefix + rows - k_min);
  auto k_buf = at::empty({num_k, kKvADim}, q.options().dtype(at::kHalf));
  const int64_t page_bytes = cache.stride(0) * static_cast<int64_t>(cache.element_size());
  const int64_t row_bytes = cache.stride(1) * static_cast<int64_t>(cache.element_size());
  const int page = static_cast<int>(cache.size(1));
  if (fp8) {
    swa_unpack_kv_kernel<true><<<num_k, 32, 0, stream>>>(
        static_cast<const char*>(cache.const_data_ptr()),
        block_table.const_data_ptr<int32_t>(),
        reinterpret_cast<half*>(k_buf.mutable_data_ptr<at::Half>()),
        page_bytes, row_bytes, page, k_min, num_k);
  } else {
    swa_unpack_kv_kernel<false><<<num_k, 32, 0, stream>>>(
        static_cast<const char*>(cache.const_data_ptr()),
        block_table.const_data_ptr<int32_t>(),
        reinterpret_cast<half*>(k_buf.mutable_data_ptr<at::Half>()),
        page_bytes, row_bytes, page, k_min, num_k);
  }
  const SwaPrefillH16Params p{
      reinterpret_cast<const half*>(q.const_data_ptr<at::Half>()),
      reinterpret_cast<const half*>(k_buf.const_data_ptr<at::Half>()),
      sinks.const_data_ptr<float>(),
      reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>()),
      q.stride(0), q.stride(1),
      static_cast<int>(prefix), k_min, static_cast<int>(window),
      static_cast<float>(scale)};
  if (mode == 8) {
    hy4_swa_prefill_h16<8><<<rows, 256, 0, stream>>>(p);
  } else {
    hy4_swa_prefill_h16<0><<<rows, 256, 0, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void swa_prefill_h16_sm70_meta(
    const torch::Tensor& q, const torch::Tensor&, const torch::Tensor&,
    const torch::Tensor&, const torch::Tensor&, int64_t, int64_t, double, int64_t) {
  TORCH_CHECK(q.dim() == 3 && q.size(1) == 16 && q.size(2) == kKvADim);
}

void paged_prefill_sm70_meta(
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& slots,
    const torch::Tensor& counts, const std::optional<torch::Tensor>& sinks,
    const torch::Tensor& out, const std::optional<torch::Tensor>& lse, double /*scale*/,
    int64_t mode) {
  TORCH_CHECK((mode >= 0 && mode <= 8) || mode == 12,
              "paged_prefill_sm70 mode must be 0-8 or 12");
  const int rows = q.size(0);
  const int heads = q.size(1);
  const bool fp8 = cache.scalar_type() == at::kByte;
  TORCH_CHECK(q.scalar_type() == at::kHalf && q.size(2) == kKvADim && q.stride(2) == 1);
  TORCH_CHECK(fp8 ? cache.size(2) == 656 :
              cache.scalar_type() == at::kHalf && cache.size(2) == kKvADim);
  TORCH_CHECK(cache.stride(2) == 1 && slots.stride(1) == 1 && counts.is_contiguous());
  TORCH_CHECK(slots.size(0) == rows && counts.numel() == rows);
  TORCH_CHECK(out.is_contiguous() && out.sizes() == at::IntArrayRef({rows, heads, kKvRank}));
  TORCH_CHECK(lse.has_value() != sinks.has_value());
  TORCH_CHECK(!lse || (lse->is_contiguous() && lse->sizes() == at::IntArrayRef({rows, heads})));
  TORCH_CHECK(!sinks || (sinks->is_contiguous() && sinks->numel() == heads));
}

void paged_prefill_sm70(
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& slots,
    const torch::Tensor& counts, const std::optional<torch::Tensor>& sinks,
    const torch::Tensor& out, const std::optional<torch::Tensor>& lse, double scale,
    int64_t mode) {
  paged_prefill_sm70_meta(q, cache, slots, counts, sinks, out, lse, scale, mode);
  const int rows = q.size(0);
  const int heads = q.size(1);
  const bool fp8 = cache.scalar_type() == at::kByte;
  if (!rows || !heads) return;
  const c10::cuda::CUDAGuard guard(q.device());
  const PrefillParams p{
      reinterpret_cast<const half*>(q.data_ptr<at::Half>()),
      static_cast<const char*>(cache.const_data_ptr()), slots.data_ptr<int32_t>(),
      counts.data_ptr<int32_t>(), sinks ? sinks->data_ptr<float>() : nullptr,
      lse ? nullptr : reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      lse ? out.data_ptr<float>() : nullptr, lse ? lse->data_ptr<float>() : nullptr,
      q.stride(0), q.stride(1), cache.stride(0) * static_cast<int64_t>(cache.element_size()),
      cache.stride(1) * static_cast<int64_t>(cache.element_size()), slots.stride(0),
      heads, static_cast<int>(cache.size(1)), static_cast<float>(scale)};
  const dim3 grid(rows, (heads + 7) / 8);
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto launch = [&](auto fp8_tag, auto mode_tag) {
    hy4_paged_prefill<decltype(fp8_tag)::value, decltype(mode_tag)::value>
        <<<grid, 256, 0, stream>>>(p);
  };
  auto by_mode = [&](auto fp8_tag) {
    switch (mode) {
      case 0: launch(fp8_tag, std::integral_constant<int, 0>{}); break;
      case 1: launch(fp8_tag, std::integral_constant<int, 1>{}); break;
      case 2: launch(fp8_tag, std::integral_constant<int, 2>{}); break;
      case 3: launch(fp8_tag, std::integral_constant<int, 3>{}); break;
      case 4: launch(fp8_tag, std::integral_constant<int, 4>{}); break;
      case 5: launch(fp8_tag, std::integral_constant<int, 5>{}); break;
      case 6: launch(fp8_tag, std::integral_constant<int, 6>{}); break;
      case 7: launch(fp8_tag, std::integral_constant<int, 7>{}); break;
      case 8: launch(fp8_tag, std::integral_constant<int, 8>{}); break;
      default: launch(fp8_tag, std::integral_constant<int, 12>{}); break;
    }
  };
  if (fp8) by_mode(std::true_type{});
  else by_mode(std::false_type{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// sm_70 Rule 1: o_latent was written in Phase 0 before grid.sync() -> MUST use __ldcg.
// sm_70 Rule 2: red MUST be volatile float* so nvcc 12.8 preserves LDS after __syncthreads().
template <int RB>
__device__ __forceinline__ void mma_tile_16_k512_cg(
    const half* __restrict__ X,
    const half* __restrict__ W_tile,
    int m,
    volatile float* red) {
  constexpr int kRows = RB * 8;
  constexpr int K = kKvRank;  // 512
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int wn = warp & 1;
  const int wk = warp >> 1;
  const int qp = (lane >> 2) & 3;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);

  // K=512 split evenly across kWarpsK=4 warps -> 128 elems/warp = 2 full 64-elem steps.
  const int k_begin = wk * 128;
  const int k_end = k_begin + 128;

  const half* wrow = W_tile + static_cast<size_t>(wn * 8 + r8) * K;
  const half* xrow[RB];
  bool row_ok[RB];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
    const int r = rb * 8 + r8;
    row_ok[rb] = r < m;
    xrow[rb] = X + static_cast<size_t>(row_ok[rb] ? r : 0) * K;
  }

  float acc[RB][8];
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[rb][i] = 0.f;
  }

  uint4 b_lo = __ldcs(reinterpret_cast<const uint4*>(wrow + k_begin + qp * 8));
  uint4 b_hi = __ldcs(reinterpret_cast<const uint4*>(wrow + k_begin + 32 + qp * 8));

#pragma unroll 1
  for (int e = k_begin; e < k_end; e += 64) {
    const int lo_k = e + qp * 8;
    const int hi_k = lo_k + 32;
    uint4 n_lo = out_zero4();
    uint4 n_hi = out_zero4();
    if (e + 64 < k_end) {
      n_lo = __ldcs(reinterpret_cast<const uint4*>(wrow + lo_k + 64));
      n_hi = __ldcs(reinterpret_cast<const uint4*>(wrow + hi_k + 64));
    }
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      // sm_70 Rule 1: __ldcg bypasses non-coherent per-SM L1 cache after grid.sync().
      const uint4 a_lo =
          row_ok[rb] ? __ldcg(reinterpret_cast<const uint4*>(xrow[rb] + lo_k)) : out_zero4();
      const uint4 a_hi =
          row_ok[rb] ? __ldcg(reinterpret_cast<const uint4*>(xrow[rb] + hi_k)) : out_zero4();
      HY4_F7_OUT_MMA(acc[rb], a_lo.x, a_lo.y, b_lo.x, b_lo.y);
      HY4_F7_OUT_MMA(acc[rb], a_lo.z, a_lo.w, b_lo.z, b_lo.w);
      HY4_F7_OUT_MMA(acc[rb], a_hi.x, a_hi.y, b_hi.x, b_hi.y);
      HY4_F7_OUT_MMA(acc[rb], a_hi.z, a_hi.w, b_hi.z, b_hi.w);
    }
    b_lo = n_lo;
    b_hi = n_hi;
  }

  const int base_lane = lane & ~12;
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = __shfl_sync(0xffffffffu, acc[rb][i], base_lane);
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        v = __fadd_rn(v, __shfl_sync(0xffffffffu, acc[rb][i], base_lane | (q << 2)));
      }
      acc[rb][i] = v;
    }
  }
  if (qp == 0) {
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int row = rb * 8 + out_acc_row(i, lane);
        const int col = wn * 8 + out_acc_col(i, lane);
        red[(wk * kRows + row) * kTileN + col] = acc[rb][i];
      }
    }
  }
  __syncthreads();
}

template <int RB, bool W8>
__global__ void __launch_bounds__(kThreads, (RB == 1 ? 4 : 2))
    hy4_attn_merge_v_gate_coop_kernel(const MergeVGateParams p) {
  constexpr int kRows = RB * 8;
  // sm_70 Rule 2: volatile shared memory for cross-warp reductions & split-K merge weights.
  __shared__ volatile float red[kWarpsK * kRows * kTileN];
  cg::grid_group grid = cg::this_grid();

  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int gdim = gridDim.x;
  const int m = p.m;
  const int H = p.heads;

  // =========================================================================
  // PHASE 0: Merge K4 splits [0..ns) + learnable sink -> head-major o_latent[H, M, 512]
  //   Work items: M * H * 2 (each CTA reduces 256 of 512 latent dims = 1 elem/thread)
  // =========================================================================
  const int phase0_items = m * H * 2;
  for (int item = bid; item < phase0_items; item += gdim) {
    const int half_d = item & 1;
    const int rh = item >> 1;
    const int h = rh % H;
    const int row = rh / H;
    const int d = half_d * 256 + tid;

    const int length = p.counts[row];
    const bool is_short = p.short_splits && length <= kShortKeys;
    const int ns = is_short ? (length + kShortTile - 1) / kShortTile
                            : compute_num_splits(length, p.max_splits);
    half* dst = p.o_latent + (static_cast<size_t>(h) * m + row) * kKvRank;

    if (ns == 0) {
      dst[d] = __float2half_rn(0.f);
    } else {
      const int64_t base_slot = (static_cast<int64_t>(row) * H + h) * p.ws_splits;
      if (tid < ns) {
        red[tid] = p.state[(base_slot + tid) * 2 + 0];       // m[s]
        red[kShortSplits + tid] = p.state[(base_slot + tid) * 2 + 1];  // total[s]
      }
      __syncthreads();
      const float sink = __ldg(p.sinks + h);
      if (is_short) {
        if (tid == 0) {
          float final_m = sink;
          for (int s = 0; s < ns; ++s) final_m = fmaxf(final_m, red[s]);
          red[3 * kShortSplits] = final_m;
        }
        __syncthreads();
        const float final_m = red[3 * kShortSplits];
        if (tid < ns) red[2 * kShortSplits + tid] = expf(red[tid] - final_m);
        __syncthreads();
        if (tid == 0) {
          float denom = expf(sink - final_m);
          for (int s = 0; s < ns; ++s) {
            denom = __fadd_rn(denom, __fmul_rn(red[kShortSplits + s], red[2 * kShortSplits + s]));
          }
          red[3 * kShortSplits] = 1.0f / denom;
        }
      } else {
        if (tid == 0) {
          float final_m = sink;
          for (int s = 0; s < ns; ++s) {
            final_m = fmaxf(final_m, red[s]);
          }
          float denom = expf(sink - final_m);
          for (int s = 0; s < ns; ++s) {
            const float w = expf(red[s] - final_m);
            red[2 * kShortSplits + s] = w;
            denom = __fadd_rn(denom, __fmul_rn(red[kShortSplits + s], w));
          }
          red[3 * kShortSplits] = 1.0f / denom;
        }
      }
      __syncthreads();

      const float inv_denom = red[3 * kShortSplits];
      const float* acc_base = p.acc + base_slot * kKvRank + d;
      float num = 0.f;
      for (int s = 0; s < ns; ++s) {
        num = __fadd_rn(num, __fmul_rn(acc_base[static_cast<size_t>(s) * kKvRank], red[2 * kShortSplits + s]));
      }
      dst[d] = __float2half_rn(num * inv_denom);
    }
    __syncthreads();
  }
  grid.sync();

  // =========================================================================
  // PHASE 1: Absorbed W_uv BMM (H x 256 x 512) + elementwise * gate_sig -> out[M, H*256]
  //   256 tiles (SWA H=16) or 128 tiles (Sparse H=8) -> fits in 1 wave at RB=1 (320 CTAs).
  // =========================================================================
  const int phase1_tiles = H * 16;
  const int out_dim = H * kVHead;
  for (int tile = bid; tile < phase1_tiles; tile += gdim) {
    const int head = tile >> 4;
    const int n0 = (tile & 15) * kTileN;
    const half* x_head = p.o_latent + static_cast<size_t>(head) * m * kKvRank;
    if constexpr (W8) {
      const auto* w = p.uv8 + head * hy4_w8::matrix_bytes(kVHead, kKvRank);
      hy4_w8::slice16<RB, true, kWarpsK>(
          x_head, w, m, kVHead, kKvRank, n0, 0, kKvRank, red);
    } else {
      const half* w_ptr = p.w_uv + static_cast<size_t>(head) * p.w_uv_head_stride
                          + static_cast<size_t>(n0) * kKvRank;
      mma_tile_16_k512_cg<RB>(x_head, w_ptr, m, red);
    }

    for (int idx = tid; idx < m * kTileN; idx += kThreads) {
      const int row = idx >> 4;
      const int c = idx & 15;
      float v = red[row * kTileN + c];
#pragma unroll
      for (int q = 1; q < kWarpsK; ++q) {
        v = __fadd_rn(v, red[(q * kRows + row) * kTileN + c]);
      }
      const half v_h = __float2half_rn(v);
      const size_t out_off = static_cast<size_t>(row) * out_dim + head * kVHead + n0 + c;
      const half g_h = __ldg(p.gate_sig + out_off);
      p.out[out_off] = __hmul(v_h, g_h);
    }
    __syncthreads();
  }
}

template <int RB, bool W8>
void launch_coop_merge_v_gate(MergeVGateParams p, cudaStream_t stream) {
  static int cached_blocks_by_dev[16] = {0};
  int dev = 0;
  cudaGetDevice(&dev);
  int blocks = (dev >= 0 && dev < 16) ? cached_blocks_by_dev[dev] : 0;
  if (blocks == 0) {
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    int max_bpsm = 0;
    cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_bpsm, (const void*)hy4_attn_merge_v_gate_coop_kernel<RB, W8>, kThreads, 0);
    TORCH_CHECK(err == cudaSuccess && max_bpsm > 0,
                "cudaOccupancyMaxActiveBlocksPerMultiprocessor(K5) failed: ",
                cudaGetErrorString(err));
    blocks = max_bpsm * sm_count;
    if (dev >= 0 && dev < 16) cached_blocks_by_dev[dev] = blocks;
  }
  void* args[] = {&p};
  cudaError_t err = cudaLaunchCooperativeKernel(
      (const void*)hy4_attn_merge_v_gate_coop_kernel<RB, W8>,
      dim3(blocks),
      dim3(kThreads),
      args,
      0,
      stream);
  TORCH_CHECK(err == cudaSuccess,
              "cudaLaunchCooperativeKernel(K5) failed (blocks=", blocks, "): ",
              cudaGetErrorString(err));
}


// Four 32-lane K warps reproduce the legacy W8 reduction order for one
// eight-column tile. The short and legacy readers can both feed this merge.
constexpr int kNarrowMergeThreads = 128;
constexpr int kNarrowMergeCols = 8;

__global__ void __launch_bounds__(kNarrowMergeThreads, 6)
    hy4_attn_merge_v_gate_w8_narrow_kernel(const MergeVGateParams p) {
  __shared__ volatile float weights[kShortSplits];
  __shared__ volatile float totals[kShortSplits];
  __shared__ volatile float inv_denom;
  __shared__ volatile float red[kWarpsK * 8 * kNarrowMergeCols];
  const auto grid = cg::this_grid();
  const int tid = threadIdx.x;
  const int h = p.heads;
  constexpr int blocks_per_latent = kKvRank / kNarrowMergeThreads;

  for (int item = blockIdx.x; item < p.m * h * blocks_per_latent; item += gridDim.x) {
    const int rh = item / blocks_per_latent;
    const int head = rh % h;
    const int row = rh / h;
    const int d = (item % blocks_per_latent) * kNarrowMergeThreads + tid;
    const int length = p.counts[row];
    const int ns = p.short_splits && length <= kShortKeys
        ? (length + kShortTile - 1) / kShortTile
        : compute_num_splits(length, p.max_splits);
    half* dst = p.o_latent + (static_cast<size_t>(head) * p.m + row) * kKvRank;
    if (ns == 0) {
      dst[d] = __float2half_rn(0.0f);
      continue;
    }

    const int64_t base_slot = static_cast<int64_t>(rh) * p.ws_splits;
    if (tid < 32) {
      const float sink = __ldg(p.sinks + head);
      float first = tid < ns ? p.state[2 * (base_slot + tid)] : sink;
      float second = tid + 32 < ns ? p.state[2 * (base_slot + tid + 32)] : sink;
      float maximum = fmaxf(sink, fmaxf(first, second));
      for (int offset = 16; offset > 0; offset /= 2) {
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
      }
      maximum = __shfl_sync(0xffffffffu, maximum, 0);
      if (tid < ns) {
        weights[tid] = expf(first - maximum);
        totals[tid] = p.state[2 * (base_slot + tid) + 1];
      }
      if (tid + 32 < ns) {
        weights[tid + 32] = expf(second - maximum);
        totals[tid + 32] = p.state[2 * (base_slot + tid + 32) + 1];
      }
      __syncwarp();
      if (tid == 0) {
        float denom = expf(sink - maximum);
        for (int s = 0; s < ns; ++s) {
          denom = __fadd_rn(denom, __fmul_rn(totals[s], weights[s]));
        }
        inv_denom = 1.0f / denom;
      }
    }
    __syncthreads();

    float num = 0.0f;
    const float* acc = p.acc + base_slot * kKvRank + d;
    for (int s = 0; s < ns; ++s) {
      num = __fadd_rn(num, __fmul_rn(acc[s * kKvRank], weights[s]));
    }
    dst[d] = __float2half_rn(num * inv_denom);
    // Scratch can only be reused once every thread has consumed it.
    if (item + gridDim.x < p.m * h * blocks_per_latent) __syncthreads();
  }
  grid.sync();

  constexpr int tiles_per_head = kVHead / kNarrowMergeCols;
  for (int tile = blockIdx.x; tile < h * tiles_per_head; tile += gridDim.x) {
    const int head = tile / tiles_per_head;
    const int n0 = (tile % tiles_per_head) * kNarrowMergeCols;
    const auto* w = p.uv8 + head * hy4_w8::matrix_bytes(kVHead, kKvRank);
    const half* x = p.o_latent + static_cast<size_t>(head) * p.m * kKvRank;
    hy4_w8::slice16<1, true, kWarpsK, 1>(
        x, w, p.m, kVHead, kKvRank, n0, 0, kKvRank, red);
    if (tid < p.m * kNarrowMergeCols) {
      const int row = tid / kNarrowMergeCols;
      const int col = tid % kNarrowMergeCols;
      float v = red[tid];
#pragma unroll
      for (int warp = 1; warp < kWarpsK; ++warp) {
        v = __fadd_rn(v, red[warp * 8 * kNarrowMergeCols + tid]);
      }
      const int out_off = (row * h + head) * kVHead + n0 + col;
      p.out[out_off] = __hmul(__float2half_rn(v), __ldg(p.gate_sig + out_off));
    }
    if (tile + gridDim.x < h * tiles_per_head) __syncthreads();
  }
}


template <int Threads>
__global__ void __launch_bounds__(Threads, 8)
    hy4_attn_merge_o_latent_kernel(const MergeVGateParams p) {
  __shared__ volatile float weights[kShortSplits];
  __shared__ volatile float totals[kShortSplits];
  __shared__ volatile float inv_denom;
  const int tid = threadIdx.x;
  const int head = blockIdx.y;
  const int row = blockIdx.z;
  const int d = blockIdx.x * Threads + tid;
  const int length = p.counts[row];
  const int ns = p.short_splits && length <= kShortKeys
      ? (length + kShortTile - 1) / kShortTile
      : compute_num_splits(length, p.max_splits);
  half* dst = p.o_latent + (static_cast<size_t>(head) * p.m + row) * kKvRank;
  if (ns == 0) {
    dst[d] = __float2half_rn(0.0f);
    return;
  }
  const int64_t base_slot = static_cast<int64_t>(row * p.heads + head) * p.ws_splits;
  if (tid < 32) {
    const float sink = __ldg(p.sinks + head);
    float first = tid < ns ? p.state[2 * (base_slot + tid)] : sink;
    float second = tid + 32 < ns ? p.state[2 * (base_slot + tid + 32)] : sink;
    float maximum = fmaxf(sink, fmaxf(first, second));
    for (int offset = 16; offset > 0; offset /= 2) {
      maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    }
    maximum = __shfl_sync(0xffffffffu, maximum, 0);
    if (tid < ns) {
      weights[tid] = expf(first - maximum);
      totals[tid] = p.state[2 * (base_slot + tid) + 1];
    }
    if (tid + 32 < ns) {
      weights[tid + 32] = expf(second - maximum);
      totals[tid + 32] = p.state[2 * (base_slot + tid + 32) + 1];
    }
    __syncwarp();
    if (tid == 0) {
      float denom = expf(sink - maximum);
      for (int s = 0; s < ns; ++s) {
        denom = __fadd_rn(denom, __fmul_rn(totals[s], weights[s]));
      }
      inv_denom = 1.0f / denom;
    }
  }
  __syncthreads();
  float num = 0.0f;
  const float* acc = p.acc + base_slot * kKvRank + d;
  for (int s = 0; s < ns; ++s) {
    num = __fadd_rn(num, __fmul_rn(acc[s * kKvRank], weights[s]));
  }
  dst[d] = __float2half_rn(num * inv_denom);
}

template <int RB = 1>
__global__ void __launch_bounds__(kNarrowMergeThreads, RB == 1 ? 8 : 4)
    hy4_attn_v_gate_w8_narrow_kernel(const MergeVGateParams p) {
  constexpr int kRows = RB * 8;
  __shared__ volatile float red[kWarpsK * kRows * kNarrowMergeCols];
  const int tid = threadIdx.x;
  const int head = blockIdx.y;
  const int n0 = blockIdx.x * kNarrowMergeCols;
  const auto* w = p.uv8 + head * hy4_w8::matrix_bytes(kVHead, kKvRank);
  const half* x = p.o_latent + static_cast<size_t>(head) * p.m * kKvRank;
  hy4_w8::slice16<RB, false, kWarpsK, 1>(
      x, w, p.m, kVHead, kKvRank, n0, 0, kKvRank, red);
  for (int idx = tid; idx < p.m * kNarrowMergeCols; idx += kNarrowMergeThreads) {
    const int row = idx / kNarrowMergeCols;
    const int col = idx % kNarrowMergeCols;
    float v = red[idx];
#pragma unroll
    for (int warp = 1; warp < kWarpsK; ++warp) {
      v = __fadd_rn(v, red[warp * kRows * kNarrowMergeCols + idx]);
    }
    const int out_off = (row * p.heads + head) * kVHead + n0 + col;
    p.out[out_off] = __hmul(__float2half_rn(v), __ldg(p.gate_sig + out_off));
  }
}

__global__ void __launch_bounds__(128, 8)
    hy4_attn_v_gate_w8_16_kernel(const MergeVGateParams p) {
  __shared__ volatile float red[2 * 8 * 16];
  const int tid = threadIdx.x;
  const int head = blockIdx.y;
  const int n0 = blockIdx.x * 16;
  const auto* w = p.uv8 + head * hy4_w8::matrix_bytes(kVHead, kKvRank);
  const half* x = p.o_latent + static_cast<size_t>(head) * p.m * kKvRank;
  hy4_w8::slice16<1, false, 2, 2>(
      x, w, p.m, kVHead, kKvRank, n0, 0, kKvRank, red);
  if (tid < p.m * 16) {
    const int row = tid / 16;
    const int col = tid % 16;
    float v = __fadd_rn(red[tid], red[8 * 16 + tid]);
    const int out_off = (row * p.heads + head) * kVHead + n0 + col;
    p.out[out_off] = __hmul(__float2half_rn(v), __ldg(p.gate_sig + out_off));
  }
}

void launch_w8_narrow_merge(MergeVGateParams p, cudaStream_t stream) {
  const char* mm_env = std::getenv("HY4_MERGE_MODE");
  const int mm = mm_env ? std::atoi(mm_env) : 2;
  if (mm == 1 || mm == 2) {
    if (mm == 1) {
      hy4_attn_merge_o_latent_kernel<128><<<dim3(kKvRank / 128, p.heads, p.m), 128, 0, stream>>>(p);
    } else {
      hy4_attn_merge_o_latent_kernel<64><<<dim3(kKvRank / 64, p.heads, p.m), 64, 0, stream>>>(p);
    }
    const dim3 vg_grid(kVHead / kNarrowMergeCols, p.heads);
    if (p.m <= 8) {
      hy4_attn_v_gate_w8_narrow_kernel<1><<<vg_grid, kNarrowMergeThreads, 0, stream>>>(p);
    } else if (p.m <= 16) {
      hy4_attn_v_gate_w8_narrow_kernel<2><<<vg_grid, kNarrowMergeThreads, 0, stream>>>(p);
    } else {
      hy4_attn_v_gate_w8_narrow_kernel<3><<<vg_grid, kNarrowMergeThreads, 0, stream>>>(p);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  if (mm == 3) {
    hy4_attn_merge_o_latent_kernel<64><<<dim3(kKvRank / 64, p.heads, p.m), 64, 0, stream>>>(p);
    hy4_attn_v_gate_w8_16_kernel<<<dim3(kVHead / 16, p.heads), 128, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  static int cached_blocks_by_dev[16] = {0};
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  int blocks = dev < 16 ? cached_blocks_by_dev[dev] : 0;
  if (blocks == 0) {
    int sms = 0;
    int blocks_per_sm = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, hy4_attn_merge_v_gate_w8_narrow_kernel, kNarrowMergeThreads, 0));
    blocks = blocks_per_sm * sms;
    if (dev < 16) cached_blocks_by_dev[dev] = blocks;
  }
  const int items = p.heads * std::max(p.m * (kKvRank / kNarrowMergeThreads),
                                      kVHead / kNarrowMergeCols);
  void* args[] = {&p};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      (const void*)hy4_attn_merge_v_gate_w8_narrow_kernel,
      dim3(std::min(items, blocks)), dim3(kNarrowMergeThreads),
      args, 0, stream));
}

void attn_merge_v_gate_sm70(
    const at::Tensor& state,
    const at::Tensor& acc,
    const at::Tensor& counts,
    const at::Tensor& sinks,
    const at::Tensor& w_uv,
    const at::Tensor& gate_sig,
    at::Tensor& o_latent_scratch,
    at::Tensor& out,
    int64_t max_splits,
    bool short_splits,
    bool narrow_w8) {
  TORCH_CHECK(state.is_cuda() && w_uv.is_cuda() && gate_sig.is_cuda(), "CUDA tensors required");
  const int m = static_cast<int>(gate_sig.size(0));
  const int heads = static_cast<int>(w_uv.size(0));
  const int ws_splits = static_cast<int>(state.size(2));
  TORCH_CHECK(m >= 1 && m <= 24, "m must be in [1, 24], got ", m);
  TORCH_CHECK(heads >= 1 && heads <= 32, "heads must be in [1, 32], got ", heads);
  const bool w8 = w_uv.scalar_type() == at::kByte;
  TORCH_CHECK(w_uv.dim() == 3 && w_uv.size(1) == kVHead);
  if (w8) {
    TORCH_CHECK(w_uv.is_contiguous() && w_uv.device() == state.device() &&
                w_uv.numel() == heads * hy4_w8::matrix_bytes(kVHead, kKvRank));
  } else {
    TORCH_CHECK(w_uv.size(2) == kKvRank &&
                w_uv.stride(2) == 1 && w_uv.stride(1) == kKvRank,
                "w_uv inner [256, 512] must be row-contiguous");
  }
  TORCH_CHECK(gate_sig.is_contiguous() && gate_sig.size(1) == heads * kVHead);
  TORCH_CHECK(out.is_contiguous() && out.sizes() == gate_sig.sizes());
  TORCH_CHECK(o_latent_scratch.is_contiguous() &&
              o_latent_scratch.numel() >= static_cast<int64_t>(heads) * m * kKvRank);
  TORCH_CHECK(max_splits >= 1 && max_splits <= ws_splits && max_splits <= kMaxSplitsCap);

  const c10::cuda::CUDAGuard guard(gate_sig.device());
  MergeVGateParams p{};
  p.state = state.const_data_ptr<float>();
  p.acc = acc.const_data_ptr<float>();
  p.counts = counts.const_data_ptr<int32_t>();
  p.sinks = sinks.const_data_ptr<float>();
  if (w8) {
    p.uv8 = w_uv.const_data_ptr<uint8_t>();
  } else {
    p.w_uv = reinterpret_cast<const half*>(w_uv.const_data_ptr<at::Half>());
  }
  p.gate_sig = reinterpret_cast<const half*>(gate_sig.const_data_ptr<at::Half>());
  p.o_latent = reinterpret_cast<half*>(o_latent_scratch.mutable_data_ptr<at::Half>());
  p.out = reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>());
  p.w_uv_head_stride = w_uv.stride(0);
  p.m = m;
  p.heads = heads;
  p.ws_splits = ws_splits;
  p.max_splits = static_cast<int>(max_splits);
  p.short_splits = short_splits;
  TORCH_CHECK(!short_splits || (m == 1 && ws_splits >= kShortSplits));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (w8 && m <= 24 && narrow_w8) {
    launch_w8_narrow_merge(p, stream);
    return;
  }
  const int rb = (m + 7) / 8;
  const auto launch = [&](auto packed) {
    constexpr bool w8 = decltype(packed)::value;
    if (rb == 1) {
      launch_coop_merge_v_gate<1, w8>(p, stream);
    } else if (rb == 2) {
      launch_coop_merge_v_gate<2, w8>(p, stream);
    } else {
      launch_coop_merge_v_gate<3, w8>(p, stream);
    }
  };
  if (w8) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
}

void attn_merge_v_gate_sm70_meta(
    const at::Tensor& state,
    const at::Tensor& acc,
    const at::Tensor& counts,
    const at::Tensor& sinks,
    const at::Tensor& w_uv,
    const at::Tensor& gate_sig,
    at::Tensor& o_latent_scratch,
    at::Tensor& out,
    int64_t max_splits,
    bool short_splits,
    bool narrow_w8) {
  const int64_t m = gate_sig.size(0);
  const int64_t heads = w_uv.size(0);
  TORCH_CHECK(m >= 1 && m <= 24);
  TORCH_CHECK(heads >= 1 && heads <= 32);
  TORCH_CHECK(out.sizes() == at::IntArrayRef({m, heads * kVHead}));
  TORCH_CHECK(max_splits >= 1 && max_splits <= kMaxSplitsCap);
}


// =============================================================================
// Prefill-Climb K2: Tiled cuBLAS Tensor-Core SWA Prefill (BQ=128, BK%8==0)
// Reuses 1-pass swa_unpack_kv_kernel, computes FP32 QK scores with fused scale
// via cublasGemmEx, runs a single-pass register-resident masked sink softmax,
// and computes PV via strided cublasGemmEx (lda=576). ~2.6x faster than H=16.
// =============================================================================

template <int MaxIters>
__global__ void swa_masked_sink_softmax_vec_kernel(
    const float* __restrict__ scores,   // [bq * heads, bk_pad] (bk_pad % 8 == 0)
    const float* __restrict__ sinks,    // [heads] (nullable)
    half* __restrict__ probs,           // [bq * heads, bk_pad]
    int heads,
    int p0,
    int k_lo,
    int bk_real,
    int bk_pad,
    int window) {
  const int row_id = blockIdx.x;
  const int r = row_id / heads;
  const int h = row_id % heads;
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_pos = p0 + r;
  const int j_lo = max(0, q_pos - window + 1 - k_lo);
  const int j_hi = min(bk_real, q_pos + 1 - k_lo);

  const float* s_row = scores + static_cast<int64_t>(row_id) * bk_pad;
  half* p_row = probs + static_cast<int64_t>(row_id) * bk_pad;
  __shared__ volatile float s_reduce[8];

  const int bk_v4 = bk_pad >> 2;
  float vals[MaxIters * 4];
  uint16_t valid_mask = 0;
  float local_max = -INFINITY;
  const float4* s4 = reinterpret_cast<const float4*>(s_row);
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int v = (it << 8) + tid;
    if (v < bk_v4) {
      const int j0 = v << 2;
      if (j0 + 3 >= j_lo && j0 < j_hi) {
        const float4 fv = __ldg(s4 + v);
        const float fa[4] = {fv.x, fv.y, fv.z, fv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = j0 + k;
          if (j >= j_lo && j < j_hi) {
            vals[it * 4 + k] = fa[k];
            valid_mask |= static_cast<uint16_t>(1u << (it * 4 + k));
            local_max = fmaxf(local_max, fa[k]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_reduce[warp] = local_max;
  __syncthreads();
  float row_max = fmaxf(
      fmaxf(fmaxf(s_reduce[0], s_reduce[1]), fmaxf(s_reduce[2], s_reduce[3])),
      fmaxf(fmaxf(s_reduce[4], s_reduce[5]), fmaxf(s_reduce[6], s_reduce[7])));
  const float sink_val = sinks ? sinks[h] : -INFINITY;
  row_max = fmaxf(row_max, sink_val);

  float local_sum = 0.f;
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx = it * 4 + k;
      if (valid_mask & (1u << idx)) {
        const float e = __expf(vals[idx] - row_max);
        vals[idx] = e;
        local_sum += e;
      } else {
        vals[idx] = 0.f;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0) s_reduce[warp] = local_sum;
  __syncthreads();
  float denom = ((s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3])) +
                ((s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]));
  if (sinks) denom += __expf(sink_val - row_max);
  const float inv_denom = __frcp_rn(denom);

  uint2* p4 = reinterpret_cast<uint2*>(p_row);
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int v = (it << 8) + tid;
    if (v < bk_v4) {
      half oh[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        oh[k] = __float2half_rn(vals[it * 4 + k] * inv_denom);
      }
      p4[v] = *reinterpret_cast<const uint2*>(oh);
    }
  }
}

__global__ void swa_masked_sink_softmax_kernel(
    const float* __restrict__ scores,   // [bq * heads, bk_pad]
    const float* __restrict__ sinks,    // [heads] (nullable)
    half* __restrict__ probs,           // [bq * heads, bk_pad]
    int heads,
    int p0,
    int k_lo,
    int bk_real,
    int bk_pad,
    int window) {
  const int row_id = blockIdx.x;
  const int r = row_id / heads;
  const int h = row_id % heads;
  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_pos = p0 + r;
  const int j_lo = max(0, q_pos - window + 1 - k_lo);
  const int j_hi = min(bk_real, q_pos + 1 - k_lo);

  const float* s_row = scores + static_cast<int64_t>(row_id) * bk_pad;
  half* p_row = probs + static_cast<int64_t>(row_id) * bk_pad;

  __shared__ volatile float s_reduce[4];

  // Fast path: bk_pad <= 1024 fits completely in 8 registers/thread (single read!)
  const int n_iter = (bk_pad + 127) >> 7;
  if (n_iter <= 8) {
    float vals[8];
    float local_max = -INFINITY;
    for (int it = 0; it < n_iter; ++it) {
      const int j = tid + (it << 7);
      const float v = (j >= j_lo && j < j_hi) ? s_row[j] : -INFINITY;
      vals[it] = v;
      local_max = fmaxf(local_max, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }
    if (lane == 0) s_reduce[warp] = local_max;
    __syncthreads();
    float row_max = fmaxf(fmaxf(s_reduce[0], s_reduce[1]), fmaxf(s_reduce[2], s_reduce[3]));
    const float sink_val = sinks ? sinks[h] : -INFINITY;
    row_max = fmaxf(row_max, sink_val);

    float local_sum = 0.f;
    for (int it = 0; it < n_iter; ++it) {
      const int j = tid + (it << 7);
      const float e = (j >= j_lo && j < j_hi) ? __expf(vals[it] - row_max) : 0.f;
      vals[it] = e;
      local_sum += e;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    }
    if (lane == 0) s_reduce[warp] = local_sum;
    __syncthreads();
    float denom = (s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]);
    if (sinks) denom += __expf(sink_val - row_max);
    const float inv_denom = __frcp_rn(denom);

    for (int it = 0; it < n_iter; ++it) {
      const int j = tid + (it << 7);
      if (j < bk_pad) {
        p_row[j] = __float2half_rn(vals[it] * inv_denom);
      }
    }
    return;
  }

  // Fallback for bk_pad > 1024 (2-pass)
  float local_max = -INFINITY;
  for (int j = tid; j < bk_pad; j += 128) {
    if (j >= j_lo && j < j_hi) local_max = fmaxf(local_max, s_row[j]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_reduce[warp] = local_max;
  __syncthreads();
  float row_max = fmaxf(fmaxf(s_reduce[0], s_reduce[1]), fmaxf(s_reduce[2], s_reduce[3]));
  const float sink_val = sinks ? sinks[h] : -INFINITY;
  row_max = fmaxf(row_max, sink_val);

  float local_sum = 0.f;
  for (int j = tid; j < bk_pad; j += 128) {
    if (j >= j_lo && j < j_hi) local_sum += __expf(s_row[j] - row_max);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0) s_reduce[warp] = local_sum;
  __syncthreads();
  float denom = (s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3]);
  if (sinks) denom += __expf(sink_val - row_max);
  const float inv_denom = __frcp_rn(denom);

  for (int j = tid; j < bk_pad; j += 128) {
    const float e = (j >= j_lo && j < j_hi) ? __expf(s_row[j] - row_max) : 0.f;
    p_row[j] = __float2half_rn(e * inv_denom);
  }
}

void swa_prefill_gemm_sm70(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const std::optional<torch::Tensor>& sinks,
    torch::Tensor& out,
    int64_t prefix,
    int64_t window,
    double scale) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kHalf && q.is_contiguous());
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kKvADim);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kHalf && out.is_contiguous());
  TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == torch::kInt32 && block_table.is_contiguous());
  const bool is_fp8 = cache.scalar_type() == torch::kUInt8;
  TORCH_CHECK(is_fp8 || cache.scalar_type() == torch::kHalf);

  const int rows = static_cast<int>(q.size(0));
  const int heads = static_cast<int>(q.size(1));
  if (rows == 0) return;

  const int k_min = std::max(0, static_cast<int>(prefix - window + 1));
  const int k_max = static_cast<int>(prefix + rows);
  const int num_k = k_max - k_min;
  const int num_k_pad = num_k + 8;  // safety pad for bk_pad % 8 == 0

  const at::cuda::CUDAGuard device_guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto handle = at::cuda::getCurrentCUDABlasHandle();

  // 1. Unpack unique KV rows ONCE into contiguous FP16 [num_k_pad, 576]
  auto k_buf = torch::empty({num_k_pad, kKvADim}, q.options());
  k_buf.narrow(0, num_k, 8).zero_();
  const int page = static_cast<int>(cache.size(1));
  const int64_t page_bytes = cache.stride(0) * static_cast<int64_t>(cache.element_size());
  const int64_t row_bytes = cache.stride(1) * static_cast<int64_t>(cache.element_size());
  if (is_fp8) {
    swa_unpack_kv_kernel<true><<<num_k, 32, 0, stream>>>(
        static_cast<const char*>(cache.data_ptr()),
        block_table.data_ptr<int32_t>(),
        reinterpret_cast<half*>(k_buf.data_ptr<at::Half>()),
        page_bytes, row_bytes, page, k_min, num_k);
  } else {
    swa_unpack_kv_kernel<false><<<num_k, 32, 0, stream>>>(
        static_cast<const char*>(cache.data_ptr()),
        block_table.data_ptr<int32_t>(),
        reinterpret_cast<half*>(k_buf.data_ptr<at::Half>()),
        page_bytes, row_bytes, page, k_min, num_k);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // 2. Process query blocks of BQ=128 with cuBLAS Tensor-Core QK + fused softmax + PV
  constexpr int kBQ = 128;
  const int max_bk_pad = ((std::min(num_k, kBQ + static_cast<int>(window) - 1) + 7) & ~7);
  auto s_buf = torch::empty({kBQ * heads, max_bk_pad}, q.options().dtype(torch::kFloat32));
  auto p_buf = torch::empty({kBQ * heads, max_bk_pad}, q.options());

  const float* sinks_ptr = (sinks.has_value() && sinks->defined())
      ? sinks->contiguous().data_ptr<float>()
      : nullptr;
  const half* q_base = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  const half* k_base = reinterpret_cast<const half*>(k_buf.data_ptr<at::Half>());
  half* out_base = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  float* s_ptr = s_buf.data_ptr<float>();
  half* p_ptr = reinterpret_cast<half*>(p_buf.data_ptr<at::Half>());

  const float alpha_scale = static_cast<float>(scale);
  const float alpha_one = 1.0f;
  const float beta_zero = 0.0f;

  for (int b_start = 0; b_start < rows; b_start += kBQ) {
    const int bq = std::min(kBQ, rows - b_start);
    const int m_q = bq * heads;
    const int p0 = static_cast<int>(prefix) + b_start;
    const int p1 = p0 + bq - 1;
    const int k_lo = std::max(0, p0 - static_cast<int>(window) + 1);
    const int k_hi = p1 + 1;
    const int bk_real = k_hi - k_lo;
    const int bk_pad = (bk_real + 7) & ~7;

    const half* q_b = q_base + static_cast<int64_t>(b_start) * heads * kKvADim;
    const half* k_b = k_base + static_cast<int64_t>(k_lo - k_min) * kKvADim;
    half* out_b = out_base + static_cast<int64_t>(b_start) * heads * kKvRank;

    // QK: S[m_q, bk_pad] = scale * Q[m_q, 576] @ K[bk_pad, 576]^T
    cublasStatus_t st = cublasGemmEx(
        handle,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        bk_pad, m_q, kKvADim,
        &alpha_scale,
        k_b, CUDA_R_16F, kKvADim,
        q_b, CUDA_R_16F, kKvADim,
        &beta_zero,
        s_ptr, CUDA_R_32F, bk_pad,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx QK failed: ", int(st));

    // Masked causal+window sink softmax -> FP16 P[m_q, bk_pad]
    if (rows >= 512 && bk_pad <= 1024) {
      swa_masked_sink_softmax_vec_kernel<1><<<m_q, 256, 0, stream>>>(
          s_ptr, sinks_ptr, p_ptr, heads, p0, k_lo, bk_real, bk_pad, static_cast<int>(window));
    } else if (rows >= 512 && bk_pad <= 2048) {
      swa_masked_sink_softmax_vec_kernel<2><<<m_q, 256, 0, stream>>>(
          s_ptr, sinks_ptr, p_ptr, heads, p0, k_lo, bk_real, bk_pad, static_cast<int>(window));
    } else if (rows >= 512 && bk_pad <= 4096) {
      swa_masked_sink_softmax_vec_kernel<4><<<m_q, 256, 0, stream>>>(
          s_ptr, sinks_ptr, p_ptr, heads, p0, k_lo, bk_real, bk_pad, static_cast<int>(window));
    } else {
      swa_masked_sink_softmax_kernel<<<m_q, 128, 0, stream>>>(
          s_ptr, sinks_ptr, p_ptr, heads, p0, k_lo, bk_real, bk_pad, static_cast<int>(window));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // PV: O[m_q, 512] = P[m_q, bk_pad] @ K[bk_pad, :512] (strided lda=576)
    st = cublasGemmEx(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        kKvRank, m_q, bk_pad,
        &alpha_one,
        k_b, CUDA_R_16F, kKvADim,
        p_ptr, CUDA_R_16F, bk_pad,
        &beta_zero,
        out_b, CUDA_R_16F, kKvRank,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "cublasGemmEx PV failed: ", int(st));
  }
}

void swa_prefill_gemm_sm70_meta(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const std::optional<torch::Tensor>& sinks,
    torch::Tensor& out,
    int64_t prefix,
    int64_t window,
    double scale) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kKvADim);
  TORCH_CHECK(out.sizes() == at::IntArrayRef({q.size(0), q.size(1), kKvRank}));
}


// =============================================================================
// Prefill-Climb K1-v2: Exact Group/Token-Union Tiled cuBLAS DSA Prefill
// For each block of BQ=64 (or 32) consecutive queries, computes the exact union
// of their selected logical KV positions into a 64-bit per-token membership
// bitmask, unpacks the U unique FP8 KV rows ONCE, runs Volta Tensor-Core
// cublasGemmEx QK + exact bitmask sink softmax + strided cublasGemmEx PV.
// Any block with U > max_u falls back to hy4_paged_prefill (100% exact).
// =============================================================================

template <int kBQ, typename MaskT>
__global__ void dsa_union_mark_kernel(
    const int32_t* __restrict__ logical,  // [rows, width]
    int64_t logical_stride,
    int width,
    int b0,
    int num_blks,
    int rows,
    MaskT* __restrict__ tok_mask,         // [num_blks, seq_len]
    int seq_len,
    int dcp_world,
    int dcp_rank) {
  const int blk = blockIdx.y;
  const int r = blockIdx.x;  // 0..kBQ-1
  const int row = (b0 + blk) * kBQ + r;
  if (row >= rows) return;
  const int32_t* lrow = logical + static_cast<int64_t>(row) * logical_stride;
  MaskT* mrow = tok_mask + static_cast<int64_t>(blk) * seq_len;
  const int local_width = width / dcp_world;
  for (int lj = threadIdx.x; lj < local_width; lj += blockDim.x) {
    const int gpos = lrow[lj * dcp_world + dcp_rank];
    if (gpos >= 0) {
      const int pos = (dcp_world == 1) ? gpos : (gpos / dcp_world);
      if (pos < seq_len) {
        if constexpr (sizeof(MaskT) == 4) {
          atomicOr(reinterpret_cast<unsigned int*>(mrow + pos), 1u << r);
        } else {
          atomicOr(reinterpret_cast<unsigned long long*>(mrow + pos), 1ULL << r);
        }
      }
    }
  }
}

template <typename MaskT>
__global__ void dsa_union_compact_kernel(
    const MaskT* __restrict__ tok_mask,     // [num_blks, seq_len]
    int seq_len,
    int max_u,
    int32_t* __restrict__ union_pos,        // [num_blks, max_u]
    uint64_t* __restrict__ union_mask,      // [num_blks, max_u]
    int32_t* __restrict__ u_counts) {       // [num_blks] zero-initialized
  const int blk = blockIdx.y;
  const MaskT* mrow = tok_mask + static_cast<int64_t>(blk) * seq_len;
  int32_t* prow = union_pos + static_cast<int64_t>(blk) * max_u;
  uint64_t* krow = union_mask + static_cast<int64_t>(blk) * max_u;
  int32_t* cnt = u_counts + blk;

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const int lane = threadIdx.x & 31;

  for (int pos = tid; pos < seq_len; pos += stride) {
    const uint64_t m = static_cast<uint64_t>(mrow[pos]);
    const uint32_t active = __ballot_sync(0xffffffffu, m != 0ULL);
    if (active) {
      int base = 0;
      if (lane == 0) {
        base = atomicAdd(cnt, __popc(active));
      }
      base = __shfl_sync(0xffffffffu, base, 0);
      if (m != 0ULL) {
        const int idx = base + __popc(active & ((1u << lane) - 1u));
        if (idx < max_u) {
          prow[idx] = pos;
          krow[idx] = m;
        }
      }
    }
  }
}

template <bool IsFp8>
__global__ void dsa_unpack_union_kv_kernel(
    const char* __restrict__ cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ union_pos,
    half* __restrict__ k_buf,
    int64_t cache_page_bytes,
    int64_t cache_row_bytes,
    int page,
    int u_len) {
  const int i = (blockIdx.x << 2) + (threadIdx.x >> 5);
  if (i >= u_len) return;
  const int lane = threadIdx.x & 31;  // 0..31 (4 warps/CTA -> 100% SM occupancy!)
  const int pos = __ldg(union_pos + i);
  const int blk_idx = pos / page;
  const int block = __ldg(block_table + blk_idx);
  const int off = pos - blk_idx * page;
  const char* src = cache + static_cast<int64_t>(block) * cache_page_bytes +
                    static_cast<int64_t>(off) * cache_row_bytes;
  half* dst = k_buf + static_cast<int64_t>(i) * kKvADim;
  if constexpr (IsFp8) {
    const uint4 codes = __ldg(reinterpret_cast<const uint4*>(src) + lane);
    const float scale = __ldg(reinterpret_cast<const float*>(src + kKvRank) + (lane >> 3));
    const uint32_t rope = __ldg(reinterpret_cast<const uint32_t*>(src + kKvRank + 16) + lane);
    const uint2 d0 = decode_legacy_fp8x4<true>(codes.x, scale);
    const uint2 d1 = decode_legacy_fp8x4<true>(codes.y, scale);
    const uint2 d2 = decode_legacy_fp8x4<true>(codes.z, scale);
    const uint2 d3 = decode_legacy_fp8x4<true>(codes.w, scale);
    auto* dst4 = reinterpret_cast<uint4*>(dst + lane * 16);
    dst4[0] = make_uint4(d0.x, d0.y, d1.x, d1.y);
    dst4[1] = make_uint4(d2.x, d2.y, d3.x, d3.y);
    reinterpret_cast<uint32_t*>(dst + kKvRank)[lane] = rope;
  } else {
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    dst4[lane] = __ldg(src4 + lane);
    dst4[lane + 32] = __ldg(src4 + lane + 32);
    if (lane < 8) {
      reinterpret_cast<uint4*>(dst + kKvRank)[lane] =
          __ldg(reinterpret_cast<const uint4*>(src + 2 * kKvRank) + lane);
    }
  }
}

template <int Threads, int MaxIters>
__global__ void dsa_union_softmax_vec_kernel(
    const half* __restrict__ scores,         // [bq * heads, u_pad] (u_pad % 8 == 0, may alias probs)
    const uint64_t* __restrict__ union_mask, // [u_len]
    const float* __restrict__ sinks,         // [heads] (nullable)
    half* __restrict__ probs,                // [bq * heads, u_pad]
    float* __restrict__ lse_out,             // [bq * heads] (nullable)
    int heads,
    int u_len,
    int u_pad) {
  constexpr int kWarps = Threads >> 5;
  const int row_id = blockIdx.x;
  const int r = row_id / heads;
  const int h = row_id % heads;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint64_t rbit = 1ULL << r;

  const half* s_row = scores + static_cast<int64_t>(row_id) * u_pad;
  half* p_row = probs + static_cast<int64_t>(row_id) * u_pad;
  __shared__ volatile float s_reduce[kWarps];

  const int u_v8 = u_pad >> 3;
  const uint4* s8 = reinterpret_cast<const uint4*>(s_row);

  float vals[MaxIters * 8];
  uint32_t valid_bits = 0;
  float local_max = -INFINITY;
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int v = it * Threads + tid;
    if (v < u_v8) {
      const int j0 = v << 3;
      const uint4 sv = __ldg(s8 + v);
      const half* sh = reinterpret_cast<const half*>(&sv);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int j = j0 + k;
        if (j < u_len && (__ldg(union_mask + j) & rbit)) {
          const float vf = __half2float(sh[k]);
          vals[it * 8 + k] = vf;
          valid_bits |= (1u << (it * 8 + k));
          local_max = fmaxf(local_max, vf);
        }
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_reduce[warp] = local_max;
  __syncthreads();
  float row_max = -INFINITY;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    row_max = fmaxf(row_max, s_reduce[w]);
  }
  const float sink_val = sinks ? sinks[h] : -INFINITY;
  row_max = fmaxf(row_max, sink_val);

  float local_sum = 0.f;
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int idx = it * 8 + k;
      if (valid_bits & (1u << idx)) {
        const float e = __expf(vals[idx] - row_max);
        vals[idx] = e;
        local_sum += e;
      } else {
        vals[idx] = 0.f;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0) s_reduce[warp] = local_sum;
  __syncthreads();
  float denom = 0.f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    denom += s_reduce[w];
  }
  if (sinks) denom += __expf(sink_val - row_max);
  const bool empty = (!isfinite(row_max) || denom <= 0.f);
  const float inv_denom = empty ? 0.f : __frcp_rn(denom);
  if (lse_out && tid == 0) {
    lse_out[row_id] = empty ? -INFINITY : (row_max + __logf(denom));
  }

  uint4* p8 = reinterpret_cast<uint4*>(p_row);
#pragma unroll
  for (int it = 0; it < MaxIters; ++it) {
    const int v = it * Threads + tid;
    if (v < u_v8) {
      half oh[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        oh[k] = __float2half_rn(vals[it * 8 + k] * inv_denom);
      }
      p8[v] = *reinterpret_cast<const uint4*>(oh);
    }
  }
}

__global__ void dsa_union_softmax_kernel(
    const half* __restrict__ scores,         // [bq * heads, u_pad] (already scaled!)
    const uint64_t* __restrict__ union_mask, // [u_len]
    const float* __restrict__ sinks,         // [heads] (nullable)
    half* __restrict__ probs,                // [bq * heads, u_pad]
    float* __restrict__ lse_out,             // [bq * heads] (nullable)
    int heads,
    int u_len,
    int u_pad) {
  const int row_id = blockIdx.x;
  const int r = row_id / heads;
  const int h = row_id % heads;
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint64_t rbit = 1ULL << r;

  const half* s_row = scores + static_cast<int64_t>(row_id) * u_pad;
  half* p_row = probs + static_cast<int64_t>(row_id) * u_pad;
  __shared__ volatile float s_reduce[8];

  float local_max = -INFINITY;
  for (int j = tid; j < u_len; j += 256) {
    if (union_mask[j] & rbit) {
      local_max = fmaxf(local_max, __half2float(s_row[j]));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0) s_reduce[warp] = local_max;
  __syncthreads();
  float row_max = fmaxf(
      fmaxf(fmaxf(s_reduce[0], s_reduce[1]), fmaxf(s_reduce[2], s_reduce[3])),
      fmaxf(fmaxf(s_reduce[4], s_reduce[5]), fmaxf(s_reduce[6], s_reduce[7])));
  const float sink_val = sinks ? sinks[h] : -INFINITY;
  row_max = fmaxf(row_max, sink_val);

  float local_sum = 0.f;
  if (isfinite(row_max)) {
    for (int j = tid; j < u_len; j += 256) {
      if (union_mask[j] & rbit) {
        local_sum += __expf(__half2float(s_row[j]) - row_max);
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0) s_reduce[warp] = local_sum;
  __syncthreads();
  float denom = ((s_reduce[0] + s_reduce[1]) + (s_reduce[2] + s_reduce[3])) +
                ((s_reduce[4] + s_reduce[5]) + (s_reduce[6] + s_reduce[7]));
  if (sinks) denom += __expf(sink_val - row_max);
  const bool empty = (!isfinite(row_max) || denom <= 0.f);
  const float inv_denom = empty ? 0.f : __frcp_rn(denom);
  if (lse_out && tid == 0) {
    lse_out[row_id] = empty ? -INFINITY : (row_max + __logf(denom));
  }

  for (int j = tid; j < u_pad; j += 256) {
    float p = 0.f;
    if (!empty && j < u_len && (union_mask[j] & rbit)) {
      p = __expf(__half2float(s_row[j]) - row_max) * inv_denom;
    }
    p_row[j] = __float2half_rn(p);
  }
}

__global__ void dsa_map_fallback_slots_kernel(
    const int32_t* __restrict__ logical,  // [bq, width]
    int64_t logical_stride,
    const int32_t* __restrict__ block_table,
    int page,
    int bq,
    int width,
    int dcp_world,
    int dcp_rank,
    int32_t* __restrict__ phys_slots,     // [bq, local_width]
    int32_t* __restrict__ counts) {       // [bq]
  const int r = blockIdx.x;
  if (r >= bq) return;
  const int tid = threadIdx.x;
  const int local_width = width / dcp_world;
  const int32_t* lrow = logical + static_cast<int64_t>(r) * logical_stride;
  int32_t* prow = phys_slots + static_cast<int64_t>(r) * local_width;
  int local_cnt = 0;
  for (int lj = tid; lj < local_width; lj += blockDim.x) {
    const int gpos = lrow[lj * dcp_world + dcp_rank];
    if (gpos >= 0) {
      const int pos = (dcp_world == 1) ? gpos : (gpos / dcp_world);
      const int blk = block_table[pos / page];
      prow[lj] = blk * page + (pos - (pos / page) * page);
      local_cnt++;
    } else {
      prow[lj] = -1;
    }
  }
  __shared__ int s_cnt[8];
  const int warp = tid >> 5;
  const int lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_cnt += __shfl_xor_sync(0xffffffffu, local_cnt, off);
  }
  if (lane == 0) s_cnt[warp] = local_cnt;
  __syncthreads();
  if (tid == 0) {
    counts[r] = (s_cnt[0] + s_cnt[1]) + (s_cnt[2] + s_cnt[3]) +
                (s_cnt[4] + s_cnt[5]) + (s_cnt[6] + s_cnt[7]);
  }
}

// =========================================================================
// Fused SM70 Flash-Union DSA Prefill Kernel V3 (90+ TFLOPS Volta Core)
// - Once-per-layer FP8->FP16 KV pre-unpack when slen <= 131072 (0.1 ms, eliminates
//   5M+ redundant FP8 decodes & page-table divisions inside attention CTAs)
// - BM=32 (4 q-rows x 8 heads), BN=32 keys, 256 threads (8 warps), 93.4 KiB SMEM
// - 4x1 register-tiled QK (8 warps x 72 K-dims, bit2<->bit4 zero-conflict smem_K)
// - 4x2 register-tiled PV (8 warps x 64 V-cols, bit2<->bit4 zero-conflict smem_Vt)
// - Fast exp2f online softmax + 4-row sub-union active-key skipping
// =========================================================================
constexpr int kDsaFlashQStride = kKvADim + 8;   // 584 halves (0-conflict LDS.64/128)
constexpr int kDsaFlashKStride = kKvADim + 4;   // 580 halves (290 banks = 2 mod 32)
constexpr int kDsaFlashVtStride = kKvRank + 8;  // 520 uint2s
constexpr int kDsaFlashSStride = 33;            // 33 floats (0-conflict)
constexpr int kDsaFlashPStride = 40;            // 40 halves (16B aligned, 0-conflict LDS.128)
constexpr int kDsaFlashSmemBytes = 95600;       // <= 98,304 (96 KiB SM70 max)

__device__ __forceinline__ int dsa_swiz24(int x) {
  return (x & ~20) | ((x & 4) << 2) | ((x & 16) >> 2);
}

__global__ void dsa_unpack_all_kv_fp8_kernel(
    const char* __restrict__ cache,
    const int32_t* __restrict__ block_table,
    half* __restrict__ k_all,
    int64_t cache_page_bytes,
    int64_t cache_row_bytes,
    int page,
    int slen) {
  const int pos = (blockIdx.x << 2) + (threadIdx.x >> 5);
  if (pos >= slen) return;
  const int lane = threadIdx.x & 31;
  const int blk_idx = pos / page;
  const int block = __ldg(block_table + blk_idx);
  const int off = pos - blk_idx * page;
  const char* src = cache + static_cast<int64_t>(block) * cache_page_bytes +
                    static_cast<int64_t>(off) * cache_row_bytes;
  half* dst = k_all + static_cast<int64_t>(pos) * kKvADim;
  const uint4 codes = __ldg(reinterpret_cast<const uint4*>(src) + lane);
  const float scale = __ldg(reinterpret_cast<const float*>(src + kKvRank) + (lane >> 3));
  const uint32_t rope = __ldg(reinterpret_cast<const uint32_t*>(src + kKvRank + 16) + lane);
  const uint2 d0 = decode_legacy_fp8x4<true>(codes.x, scale);
  const uint2 d1 = decode_legacy_fp8x4<true>(codes.y, scale);
  const uint2 d2 = decode_legacy_fp8x4<true>(codes.z, scale);
  const uint2 d3 = decode_legacy_fp8x4<true>(codes.w, scale);
  uint4* dst4 = reinterpret_cast<uint4*>(dst + lane * 16);
  dst4[0] = make_uint4(d0.x, d0.y, d1.x, d1.y);
  dst4[1] = make_uint4(d2.x, d2.y, d3.x, d3.y);
  reinterpret_cast<uint32_t*>(dst + kKvRank)[lane] = rope;
}

template <bool LinearK, bool IsFp8, bool OutFp32>
__global__ void __launch_bounds__(256, 1) hy4_dsa_flash_union_kernel(
    const half* __restrict__ q_base,             // [rows, heads, 576]
    const char* __restrict__ cache,              // paged KV cache (or linear k_all when LinearK)
    const int32_t* __restrict__ block_table,     // [num_pages]
    const int32_t* __restrict__ union_pos,       // [nb, kMaxU]
    const uint64_t* __restrict__ union_mask,     // [nb, kMaxU]
    const int32_t* __restrict__ u_counts,        // [nb]
    const float* __restrict__ sinks,             // [heads] nullable
    half* __restrict__ out_f16,                  // [rows, heads, 512] nullable
    float* __restrict__ out_f32,                 // [rows, heads, 512] nullable
    float* __restrict__ lse_out,                 // [rows, heads] nullable
    int64_t page_bytes,
    int64_t row_bytes,
    int page,
    int rows,
    int heads,
    int b0,
    int kBQ,
    int kMaxU,
    int flash_min_u,
    float scale) {
  const int sub = blockIdx.x;
  const int bi = blockIdx.y;
  const int h_base = blockIdx.z * 8;
  const int blk = b0 + bi;
  const int r0 = sub * 4;
  const int row_base = blk * kBQ + r0;
  if (row_base >= rows) return;

  const int u_len = u_counts[bi];
  if (u_len > kMaxU) return;
  if (u_len > 0 && u_len <= flash_min_u) return;

  const int active_rows = min(4, rows - row_base);
  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7
  const int lane = tid & 31;    // 0..31

  if (u_len <= 0) {
    for (int r = 0; r < active_rows; ++r) {
      const int64_t base_r = static_cast<int64_t>(row_base + r) * heads + h_base;
      for (int idx = tid; idx < 8 * kKvRank; idx += 256) {
        const int h = idx / kKvRank;
        const int d = idx - h * kKvRank;
        const int64_t o_idx = (base_r + h) * kKvRank + d;
        if constexpr (OutFp32) {
          out_f32[o_idx] = 0.f;
        } else {
          out_f16[o_idx] = __float2half_rn(0.f);
        }
      }
      if (lse_out && tid < 8) {
        lse_out[base_r + tid] = -INFINITY;
      }
    }
    return;
  }

  extern __shared__ __align__(16) char smem_raw[];
  half* smem_Q = reinterpret_cast<half*>(smem_raw + 0);                    // 37,376 B
  half* smem_K = reinterpret_cast<half*>(smem_raw + 37376);                // 37,120 B
  uint2* smem_Vt = reinterpret_cast<uint2*>(smem_raw + 37376);             // 33,280 B (aliases smem_K)
  volatile float* smem_S = reinterpret_cast<volatile float*>(smem_raw + 74496);  // 16,896 B
  half* smem_P = reinterpret_cast<half*>(smem_raw + 91392);                //  2,560 B
  int32_t* smem_buf_pos = reinterpret_cast<int32_t*>(smem_raw + 93952);    //  1,152 B (288 ints)
  volatile float* smem_rescale = reinterpret_cast<volatile float*>(smem_raw + 95104);  // 128 B
  volatile int* smem_warp_cnt = reinterpret_cast<volatile int*>(smem_raw + 95232);     //  32 B
  volatile int* smem_warp_off = reinterpret_cast<volatile int*>(smem_raw + 95264);     //  32 B
  volatile int* smem_total_added = reinterpret_cast<volatile int*>(smem_raw + 95296);  //   4 B
  uint8_t* smem_buf_mask = reinterpret_cast<uint8_t*>(smem_raw + 95312);   //    288 B

  // 1. Load Q[32, 576] into smem_Q ONCE per CTA (8 warps x 4 rows/warp).
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int row_m = warp + u * 8;
    const int r_loc = row_m >> 3;
    const int h_loc = row_m & 7;
    uint4* dst4 = reinterpret_cast<uint4*>(smem_Q + row_m * kDsaFlashQStride);
    if (r_loc < active_rows) {
      const uint4* src4 = reinterpret_cast<const uint4*>(
          q_base + (static_cast<int64_t>(row_base + r_loc) * heads + (h_base + h_loc)) * kKvADim);
      dst4[lane] = __ldg(src4 + lane);
      dst4[lane + 32] = __ldg(src4 + lane + 32);
      if (lane < 8) dst4[lane + 64] = __ldg(src4 + lane + 64);
    } else {
      const uint4 z4 = make_uint4(0, 0, 0, 0);
      dst4[lane] = z4;
      dst4[lane + 32] = z4;
      if (lane < 8) dst4[lane + 64] = z4;
    }
  }

  constexpr float kLog2E = 1.4426950408889634f;
  constexpr float kLn2 = 0.6931471805599453f;
  const float scale_log2e = scale * kLog2E;

  float row_max[4];
  float row_sum[4];
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int row_m = warp * 4 + u;
    const int h_loc = row_m & 7;
    if (sinks) {
      row_max[u] = sinks[h_base + h_loc] * kLog2E;
      row_sum[u] = 1.0f;
    } else {
      row_max[u] = -INFINITY;
      row_sum[u] = 0.0f;
    }
  }

  const int quad = (lane >> 2) & 3;
  const int frag = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int r0_acc = ((lane & 16) ? 4 : 0) | (lane & 1);
  const int r1_acc = r0_acc | 2;
  const int k_phys_qk = dsa_swiz24(quad * 8 + frag);
  const int d_col_swiz0 = warp * 64 + 0 + dsa_swiz24(quad * 8 + frag);
  const int d_col_swiz1 = warp * 64 + 32 + dsa_swiz24(quad * 8 + frag);

  // 4x2 PV accumulators: 4 row-groups (32 rows!) x 2 col-passes (64 cols/warp x 8 warps = 512 cols).
  float o_acc[4][2][8] = {};

  const int32_t* pos_b = union_pos + static_cast<int64_t>(bi) * kMaxU;
  const uint64_t* mask_b = union_mask + static_cast<int64_t>(bi) * kMaxU;
  const uint32_t active_row_bits = (1u << active_rows) - 1u;

  int scan_idx = 0;
  int buf_head = 0;
  int buf_tail = 0;
  __syncthreads();

  while (true) {
    // 2. Refill 256-thread buffered active-key staging queue when < 32 keys remain.
    if (buf_tail - buf_head < 32 && scan_idx < u_len) {
      const int rem = buf_tail - buf_head;
      if (buf_head > 0) {
        int32_t p_tmp = 0;
        uint8_t m_tmp = 0;
        if (tid < rem) {
          p_tmp = smem_buf_pos[buf_head + tid];
          m_tmp = smem_buf_mask[buf_head + tid];
        }
        __syncthreads();
        if (tid < rem) {
          smem_buf_pos[tid] = p_tmp;
          smem_buf_mask[tid] = m_tmp;
        }
        buf_head = 0;
        buf_tail = rem;
        __syncthreads();
      }
      while (buf_tail < 32 && scan_idx < u_len) {
        const int idx = scan_idx + tid;
        uint8_t m4 = 0;
        if (idx < u_len) {
          const uint64_t m64 = __ldg(mask_b + idx);
          m4 = static_cast<uint8_t>((m64 >> r0) & active_row_bits);
        }
        const uint32_t active = __ballot_sync(0xffffffffu, m4 != 0);
        if (lane == 0) smem_warp_cnt[warp] = __popc(active);
        __syncthreads();
        if (warp == 0) {
          int s = (lane < 8) ? smem_warp_cnt[lane] : 0;
          const int orig = s;
          #pragma unroll
          for (int off = 1; off < 8; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= off) s += up;
          }
          if (lane < 8) smem_warp_off[lane] = s - orig;
          if (lane == 7) *smem_total_added = s;
        }
        __syncthreads();
        if (m4 != 0) {
          const int dst = buf_tail + smem_warp_off[warp] +
                          __popc(active & ((1u << lane) - 1u));
          smem_buf_pos[dst] = __ldg(pos_b + idx);
          smem_buf_mask[dst] = m4;
        }
        buf_tail += *smem_total_added;
        scan_idx += 256;
        __syncthreads();
      }
    }

    const int avail = buf_tail - buf_head;
    if (avail <= 0) break;
    const int tile_n = min(32, avail);
    const int tile_base = buf_head;
    buf_head += tile_n;

    // 3. Load 32 KV rows into swizzled smem_K[dsa_swiz24(k_idx)] (8 warps x 4 keys/warp).
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int k_idx = warp + u * 8;
      half* dst = smem_K + dsa_swiz24(k_idx) * kDsaFlashKStride;
      if (k_idx < tile_n) {
        const int pos = smem_buf_pos[tile_base + k_idx];
        if constexpr (LinearK) {
          const uint4* src4 = reinterpret_cast<const uint4*>(
              reinterpret_cast<const half*>(cache) + static_cast<int64_t>(pos) * kKvADim);
          const uint4 v0 = __ldg(src4 + lane);
          const uint4 v1 = __ldg(src4 + lane + 32);
          uint2* dst2 = reinterpret_cast<uint2*>(dst);
          dst2[lane * 2 + 0] = make_uint2(v0.x, v0.y);
          dst2[lane * 2 + 1] = make_uint2(v0.z, v0.w);
          dst2[(lane + 32) * 2 + 0] = make_uint2(v1.x, v1.y);
          dst2[(lane + 32) * 2 + 1] = make_uint2(v1.z, v1.w);
          if (lane < 8) {
            const uint4 vr = __ldg(src4 + 64 + lane);
            uint2* rdst2 = reinterpret_cast<uint2*>(dst + kKvRank);
            rdst2[lane * 2 + 0] = make_uint2(vr.x, vr.y);
            rdst2[lane * 2 + 1] = make_uint2(vr.z, vr.w);
          }
        } else {
          const int blk_idx = pos / page;
          const int blk_id = __ldg(block_table + blk_idx);
          const int off = pos - blk_idx * page;
          const char* src = cache + static_cast<int64_t>(blk_id) * page_bytes +
                            static_cast<int64_t>(off) * row_bytes;
          if constexpr (IsFp8) {
            const uint4 codes = __ldg(reinterpret_cast<const uint4*>(src) + lane);
            const float kv_scale = __ldg(reinterpret_cast<const float*>(src + kKvRank) + (lane >> 3));
            const uint32_t rope = __ldg(reinterpret_cast<const uint32_t*>(src + kKvRank + 16) + lane);
            const uint2 d0 = decode_legacy_fp8x4<true>(codes.x, kv_scale);
            const uint2 d1 = decode_legacy_fp8x4<true>(codes.y, kv_scale);
            const uint2 d2 = decode_legacy_fp8x4<true>(codes.z, kv_scale);
            const uint2 d3 = decode_legacy_fp8x4<true>(codes.w, kv_scale);
            uint2* dst2 = reinterpret_cast<uint2*>(dst + lane * 16);
            dst2[0] = d0;
            dst2[1] = d1;
            dst2[2] = d2;
            dst2[3] = d3;
            reinterpret_cast<uint32_t*>(dst + kKvRank)[lane] = rope;
          } else {
            uint2* dst2 = reinterpret_cast<uint2*>(dst);
            const uint4* src4 = reinterpret_cast<const uint4*>(src);
            const uint4 v0 = __ldg(src4 + lane);
            const uint4 v1 = __ldg(src4 + lane + 32);
            dst2[lane * 2 + 0] = make_uint2(v0.x, v0.y);
            dst2[lane * 2 + 1] = make_uint2(v0.z, v0.w);
            dst2[(lane + 32) * 2 + 0] = make_uint2(v1.x, v1.y);
            dst2[(lane + 32) * 2 + 1] = make_uint2(v1.z, v1.w);
            if (lane < 8) {
              const uint4 vr = __ldg(reinterpret_cast<const uint4*>(src + 2 * kKvRank) + lane);
              uint2* rdst2 = reinterpret_cast<uint2*>(dst + kKvRank);
              rdst2[lane * 2 + 0] = make_uint2(vr.x, vr.y);
              rdst2[lane * 2 + 1] = make_uint2(vr.z, vr.w);
            }
          }
        }
      } else {
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        const uint2 z2 = make_uint2(0, 0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst2[lane + i * 32] = z2;
        if (lane < 16) dst2[128 + lane] = z2;
      }
    }
    __syncthreads();

    // 4. QK Matmul: 4x1 register-tiled (90+ TFLOPS!).
    // All 8 warps cover ALL 32 rows x 32 cols over 8 disjoint 72-dim K slices!
    {
      const int d_start = warp * 72;
      const half* q0_ptr = smem_Q + (0 + frag) * kDsaFlashQStride + d_start;
      const half* q1_ptr = smem_Q + (8 + frag) * kDsaFlashQStride + d_start;
      const half* q2_ptr = smem_Q + (16 + frag) * kDsaFlashQStride + d_start;
      const half* q3_ptr = smem_Q + (24 + frag) * kDsaFlashQStride + d_start;
      const half* k_ptr = smem_K + k_phys_qk * kDsaFlashKStride + d_start;
      float d0[8] = {}, d1[8] = {}, d2[8] = {}, d3[8] = {};
      #pragma unroll 6
      for (int off = 0; off < 72; off += 4) {
        const uint2 a0 = *reinterpret_cast<const uint2*>(q0_ptr + off);
        const uint2 a1 = *reinterpret_cast<const uint2*>(q1_ptr + off);
        const uint2 a2 = *reinterpret_cast<const uint2*>(q2_ptr + off);
        const uint2 a3 = *reinterpret_cast<const uint2*>(q3_ptr + off);
        const uint2 b = *reinterpret_cast<const uint2*>(k_ptr + off);
        HY4_F7_OUT_MMA(d0, a0.x, a0.y, b.x, b.y);
        HY4_F7_OUT_MMA(d1, a1.x, a1.y, b.x, b.y);
        HY4_F7_OUT_MMA(d2, a2.x, a2.y, b.x, b.y);
        HY4_F7_OUT_MMA(d3, a3.x, a3.y, b.x, b.y);
      }
      const int wk = warp & 3;
      const int phase = warp >> 2;
      volatile float* s_dst = smem_S + wk * (32 * kDsaFlashSStride);
      if (phase == 0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r_off = out_acc_row(i, lane);
          const int cn = quad * 8 + out_acc_col(i, lane);
          s_dst[(0 + r_off) * kDsaFlashSStride + cn] = d0[i];
          s_dst[(8 + r_off) * kDsaFlashSStride + cn] = d1[i];
          s_dst[(16 + r_off) * kDsaFlashSStride + cn] = d2[i];
          s_dst[(24 + r_off) * kDsaFlashSStride + cn] = d3[i];
        }
      }
      __syncthreads();
      if (phase == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r_off = out_acc_row(i, lane);
          const int cn = quad * 8 + out_acc_col(i, lane);
          const int i0 = (0 + r_off) * kDsaFlashSStride + cn;
          const int i1 = (8 + r_off) * kDsaFlashSStride + cn;
          const int i2 = (16 + r_off) * kDsaFlashSStride + cn;
          const int i3 = (24 + r_off) * kDsaFlashSStride + cn;
          s_dst[i0] = s_dst[i0] + d0[i];
          s_dst[i1] = s_dst[i1] + d1[i];
          s_dst[i2] = s_dst[i2] + d2[i];
          s_dst[i3] = s_dst[i3] + d3[i];
        }
      }
    }
    __syncthreads();

    // 5a. Read swizzled smem_K[32, 512] into registers for PRMT transpose -> swizzled smem_Vt.
    uint2 vh0[4], vh1[4], vh2[4], vh3[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int task = warp + t * 8;
      const int jg = task >> 2;
      const int cg = task & 3;
      const int j0_phys = dsa_swiz24(jg * 4);  // preserves 0..3 contiguity!
      const int d_base = cg * 128 + lane * 4;
      vh0[t] = *reinterpret_cast<const uint2*>(smem_K + (j0_phys + 0) * kDsaFlashKStride + d_base);
      vh1[t] = *reinterpret_cast<const uint2*>(smem_K + (j0_phys + 1) * kDsaFlashKStride + d_base);
      vh2[t] = *reinterpret_cast<const uint2*>(smem_K + (j0_phys + 2) * kDsaFlashKStride + d_base);
      vh3[t] = *reinterpret_cast<const uint2*>(smem_K + (j0_phys + 3) * kDsaFlashKStride + d_base);
    }

    // 5b. Online Softmax across 32 keys in log2-base (8 warps x 4 rows/warp).
    const uint8_t lane_mask4 = (lane < tile_n) ? smem_buf_mask[tile_base + lane] : 0;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int row_m = warp * 4 + u;
      const int r_loc = row_m >> 3;
      const bool valid = ((lane_mask4 & (1u << r_loc)) != 0);
      float s = -INFINITY;
      if (valid) {
        const int off0 = row_m * kDsaFlashSStride + lane;
        const float s01 = smem_S[off0] + smem_S[32 * kDsaFlashSStride + off0];
        const float s23 = smem_S[64 * kDsaFlashSStride + off0] + smem_S[96 * kDsaFlashSStride + off0];
        s = (s01 + s23) * scale_log2e;
      }
      float tile_max = s;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, off));
      }
      const float new_max = fmaxf(row_max[u], tile_max);
      const float alpha = (row_sum[u] > 0.f && isfinite(row_max[u]) && isfinite(new_max))
                              ? exp2f(row_max[u] - new_max)
                              : 0.f;
      const float prob = (valid && isfinite(new_max))
                             ? exp2f(s - new_max)
                             : 0.f;
      float tile_sum = prob;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, off);
      }
      row_max[u] = new_max;
      row_sum[u] = row_sum[u] * alpha + tile_sum;
      smem_P[row_m * kDsaFlashPStride + lane] = __float2half_rn(prob);
      if (lane == 0) smem_rescale[row_m] = alpha;
    }
    __syncthreads();

    // 5c. Write PRMT-transposed V into swizzled smem_Vt (aliased over smem_K, 0-conflict PV!).
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int task = warp + t * 8;
      const int jg = task >> 2;
      const int cg = task & 3;
      const int d_base_swiz = dsa_swiz24(cg * 128 + lane * 4);  // preserves 0..3 contiguity!
      uint2* vt_dst = smem_Vt + jg * kDsaFlashVtStride + d_base_swiz;
      vt_dst[0] = make_uint2(__byte_perm(vh0[t].x, vh1[t].x, 0x5410u),
                             __byte_perm(vh2[t].x, vh3[t].x, 0x5410u));
      vt_dst[1] = make_uint2(__byte_perm(vh0[t].x, vh1[t].x, 0x7632u),
                             __byte_perm(vh2[t].x, vh3[t].x, 0x7632u));
      vt_dst[2] = make_uint2(__byte_perm(vh0[t].y, vh1[t].y, 0x5410u),
                             __byte_perm(vh2[t].y, vh3[t].y, 0x5410u));
      vt_dst[3] = make_uint2(__byte_perm(vh0[t].y, vh1[t].y, 0x7632u),
                             __byte_perm(vh2[t].y, vh3[t].y, 0x7632u));
    }
    __syncthreads();

    // 6. PV Matmul: 4x2 register-tiled (90+ TFLOPS! Each b feeds 4 HMMAs!).
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float a0 = smem_rescale[g * 8 + r0_acc];
      const float a1 = smem_rescale[g * 8 + r1_acc];
      #pragma unroll
      for (int c = 0; c < 2; ++c) {
        o_acc[g][c][0] = __fmul_rn(o_acc[g][c][0], a0);
        o_acc[g][c][1] = __fmul_rn(o_acc[g][c][1], a0);
        o_acc[g][c][2] = __fmul_rn(o_acc[g][c][2], a1);
        o_acc[g][c][3] = __fmul_rn(o_acc[g][c][3], a1);
        o_acc[g][c][4] = __fmul_rn(o_acc[g][c][4], a0);
        o_acc[g][c][5] = __fmul_rn(o_acc[g][c][5], a0);
        o_acc[g][c][6] = __fmul_rn(o_acc[g][c][6], a1);
        o_acc[g][c][7] = __fmul_rn(o_acc[g][c][7], a1);
      }
    }

    const half* p0_row = smem_P + (0 + frag) * kDsaFlashPStride;
    const half* p1_row = smem_P + (8 + frag) * kDsaFlashPStride;
    const half* p2_row = smem_P + (16 + frag) * kDsaFlashPStride;
    const half* p3_row = smem_P + (24 + frag) * kDsaFlashPStride;

    // Pass c=0 (cols warp*64 + 0..31) and c=1 (cols warp*64 + 32..63)
    float tp0[2][8] = {}, tp1[2][8] = {}, tp2[2][8] = {}, tp3[2][8] = {};
    #pragma unroll
    for (int jg = 0; jg < 8; ++jg) {
      const uint2 a0 = *reinterpret_cast<const uint2*>(p0_row + jg * 4);
      const uint2 a1 = *reinterpret_cast<const uint2*>(p1_row + jg * 4);
      const uint2 a2 = *reinterpret_cast<const uint2*>(p2_row + jg * 4);
      const uint2 a3 = *reinterpret_cast<const uint2*>(p3_row + jg * 4);
      const uint2 b0 = smem_Vt[jg * kDsaFlashVtStride + d_col_swiz0];
      const uint2 b1 = smem_Vt[jg * kDsaFlashVtStride + d_col_swiz1];
      HY4_F7_OUT_MMA(tp0[0], a0.x, a0.y, b0.x, b0.y);
      HY4_F7_OUT_MMA(tp1[0], a1.x, a1.y, b0.x, b0.y);
      HY4_F7_OUT_MMA(tp2[0], a2.x, a2.y, b0.x, b0.y);
      HY4_F7_OUT_MMA(tp3[0], a3.x, a3.y, b0.x, b0.y);
      HY4_F7_OUT_MMA(tp0[1], a0.x, a0.y, b1.x, b1.y);
      HY4_F7_OUT_MMA(tp1[1], a1.x, a1.y, b1.x, b1.y);
      HY4_F7_OUT_MMA(tp2[1], a2.x, a2.y, b1.x, b1.y);
      HY4_F7_OUT_MMA(tp3[1], a3.x, a3.y, b1.x, b1.y);
    }
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        o_acc[0][c][i] = __fadd_rn(o_acc[0][c][i], tp0[c][i]);
        o_acc[1][c][i] = __fadd_rn(o_acc[1][c][i], tp1[c][i]);
        o_acc[2][c][i] = __fadd_rn(o_acc[2][c][i], tp2[c][i]);
        o_acc[3][c][i] = __fadd_rn(o_acc[3][c][i], tp3[c][i]);
      }
    }
    __syncthreads();
  }

  // 7. Epilogue: 1/row_sum, optional lse_out, normalize & store out.
  if (lane == 0) {
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int row_m = warp * 4 + u;
      const int r_loc = row_m >> 3;
      const int h_loc = row_m & 7;
      const bool ok = (isfinite(row_max[u]) && row_sum[u] > 0.f);
      smem_rescale[row_m] = ok ? __frcp_rn(row_sum[u]) : 0.f;
      if (lse_out && r_loc < active_rows) {
        lse_out[static_cast<int64_t>(row_base + r_loc) * heads + (h_base + h_loc)] =
            ok ? (row_max[u] * kLn2 + __logf(row_sum[u])) : -INFINITY;
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    const float inv0 = smem_rescale[g * 8 + r0_acc];
    const float inv1 = smem_rescale[g * 8 + r1_acc];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col_base = warp * 64 + c * 32 + quad * 8;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rm = g * 8 + out_acc_row(i, lane);
        const int rl = rm >> 3;
        if (rl < active_rows) {
          const int hl = rm & 7;
          const int col = col_base + out_acc_col(i, lane);
          const float val = o_acc[g][c][i] * ((i & 2) ? inv1 : inv0);
          const int64_t o_idx =
              (static_cast<int64_t>(row_base + rl) * heads + (h_base + hl)) * kKvRank + col;
          if constexpr (OutFp32) {
            out_f32[o_idx] = val;
          } else {
            out_f16[o_idx] = __float2half_rn(val);
          }
        }
      }
    }
  }
}

template <bool LinearK, bool IsFp8, bool OutFp32>
void launch_hy4_dsa_flash_union(
    dim3 grid,
    cudaStream_t stream,
    const half* q_base,
    const char* cache,
    const int32_t* block_table,
    const int32_t* union_pos,
    const uint64_t* union_mask,
    const int32_t* u_counts,
    const float* sinks,
    half* out_f16,
    float* out_f32,
    float* lse_out,
    int64_t page_bytes,
    int64_t row_bytes,
    int page,
    int rows,
    int heads,
    int b0,
    int kBQ,
    int kMaxU,
    int flash_min_u,
    float scale) {
  static bool configured = false;
  if (!configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        hy4_dsa_flash_union_kernel<LinearK, IsFp8, OutFp32>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kDsaFlashSmemBytes));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        hy4_dsa_flash_union_kernel<LinearK, IsFp8, OutFp32>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared));
    configured = true;
  }
  hy4_dsa_flash_union_kernel<LinearK, IsFp8, OutFp32><<<grid, 256, kDsaFlashSmemBytes, stream>>>(
      q_base, cache, block_table, union_pos, union_mask, u_counts, sinks,
      out_f16, out_f32, lse_out,
      page_bytes, row_bytes, page, rows, heads, b0, kBQ, kMaxU, flash_min_u, scale);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<int64_t, int64_t, int64_t> dsa_prefill_union_sm70(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& logical,
    const std::optional<torch::Tensor>& sinks,
    torch::Tensor& out,
    int64_t seq_len,
    double scale,
    int64_t bq_tile,
    int64_t max_u,
    int64_t fallback_mode,
    const std::optional<torch::Tensor>& lse,
    int64_t dcp_world,
    int64_t dcp_rank) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kHalf && q.is_contiguous());
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kKvADim);
  TORCH_CHECK(logical.is_cuda() && logical.scalar_type() == torch::kInt32);
  const bool out_fp32 = (out.scalar_type() == torch::kFloat);
  TORCH_CHECK(out.is_cuda() && (out_fp32 || out.scalar_type() == torch::kHalf) && out.is_contiguous());
  TORCH_CHECK(bq_tile == 32 || bq_tile == 64);
  TORCH_CHECK(dcp_world >= 1 && dcp_rank >= 0 && dcp_rank < dcp_world);
  const bool is_fp8 = cache.scalar_type() == torch::kUInt8;
  TORCH_CHECK(is_fp8 || cache.scalar_type() == torch::kHalf);

  const int rows = static_cast<int>(q.size(0));
  const int heads = static_cast<int>(q.size(1));
  const int width = static_cast<int>(logical.size(1));
  const int local_width = width / static_cast<int>(dcp_world);
  const bool has_lse = (lse.has_value() && lse->defined());
  if (has_lse) {
    TORCH_CHECK(lse->is_cuda() && lse->scalar_type() == torch::kFloat && lse->is_contiguous() &&
                lse->dim() == 2 && lse->size(0) == rows && lse->size(1) == heads);
  }
  if (rows == 0) return {0, 0, 0};

  const int kBQ = static_cast<int>(bq_tile);
  const int slen = static_cast<int>(seq_len);
  static const bool env_dsa_flash = []() {
    const char* v = std::getenv("HY4_PF_DSA_FLASH");
    return !v || v[0] != 48;  // 0 == 48
  }();
  const bool use_flash = env_dsa_flash && ((heads & 7) == 0);
  static const int env_flash_max_u_cap = []() {
    const char* v = std::getenv("HY4_PF_DSA_FLASH_MAX_U");
    return v ? std::atoi(v) : 14500;
  }();
  const int64_t eff_max_u = (use_flash && max_u >= 16384)
                                ? std::min<int64_t>(max_u, env_flash_max_u_cap)
                                : max_u;
  const int kMaxU = std::max(8, std::min(static_cast<int>((eff_max_u + 7) & ~7),
                                         static_cast<int>((slen + 7) & ~7)));
  const int total_blks = (rows + kBQ - 1) / kBQ;
  const int64_t mask_elem_bytes = (kBQ == 32) ? 4LL : 8LL;
  const int max_mask_blks = std::max(
      1, static_cast<int>((32LL * 1024 * 1024) /
                          (std::max<int64_t>(slen, 1) * mask_elem_bytes)));
  const int batch_blks = std::min(std::min(64, total_blks), max_mask_blks);

  const at::cuda::CUDAGuard device_guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto handle = at::cuda::getCurrentCUDABlasHandle();

  auto tok_mask = torch::empty(
      {batch_blks, slen},
      q.options().dtype(kBQ == 32 ? torch::kInt32 : torch::kInt64));
  auto union_pos = torch::empty({batch_blks, kMaxU}, q.options().dtype(torch::kInt32));
  auto union_mask = torch::empty({batch_blks, kMaxU}, q.options().dtype(torch::kInt64));
  auto u_counts = torch::empty({batch_blks}, q.options().dtype(torch::kInt32));

  static thread_local int32_t* h_counts_pinned = nullptr;
  if (!h_counts_pinned) {
    C10_CUDA_CHECK(cudaHostAlloc(&h_counts_pinned, 64 * sizeof(int32_t), cudaHostAllocDefault));
  }

  torch::Tensor k_buf, s_buf, p_buf, k_all;
  static const int env_linear_k = []() {
    const char* v = std::getenv("HY4_PF_DSA_LINEARK");
    return v ? std::atoi(v) : 1;
  }();
  static const int env_flash_min_u = []() {
    const char* v = std::getenv("HY4_PF_DSA_FLASH_MIN_U");
    return v ? std::atoi(v) : 7200;
  }();
  const bool use_linear_k = use_flash && (env_linear_k != 0) && is_fp8 && (slen > 0) && (slen <= 131072) && (rows >= 256);
  const int kCublasMaxU = std::min(kMaxU, static_cast<int>((max_u + 7) & ~7));
  auto ensure_cublas_bufs = [&]() {
    if (!k_buf.defined()) {
      const int alloc_u = use_flash ? std::min(kCublasMaxU, (std::max(env_flash_min_u, 8) + 7) & ~7) : kCublasMaxU;
      k_buf = torch::empty({alloc_u + 8, kKvADim}, q.options());
      s_buf = torch::empty({kBQ * heads, alloc_u}, q.options());
      if (alloc_u > 16384) {
        p_buf = torch::empty({kBQ * heads, alloc_u}, q.options());
      }
    }
  };
  bool k_all_unpacked = false;
  if (!use_flash) {
    ensure_cublas_bufs();
  }

  const int page = static_cast<int>(cache.size(1));
  const int64_t page_bytes = cache.stride(0) * static_cast<int64_t>(cache.element_size());
  const int64_t row_bytes = cache.stride(1) * static_cast<int64_t>(cache.element_size());
  const float* sinks_ptr = (sinks.has_value() && sinks->defined())
      ? sinks->contiguous().data_ptr<float>()
      : nullptr;
  float* lse_base = has_lse ? lse->data_ptr<float>() : nullptr;

  const half* q_base = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  half* k_base = k_buf.defined() ? reinterpret_cast<half*>(k_buf.data_ptr<at::Half>()) : nullptr;
  half* s_ptr = s_buf.defined() ? reinterpret_cast<half*>(s_buf.data_ptr<at::Half>()) : nullptr;
  half* p_ptr = p_buf.defined() ? reinterpret_cast<half*>(p_buf.data_ptr<at::Half>()) : s_ptr;
  auto ensure_k_all = [&]() {
    if (use_linear_k && !k_all_unpacked) {
      k_all = torch::empty({slen, kKvADim}, q.options());
      dsa_unpack_all_kv_fp8_kernel<<<(slen + 3) >> 2, 128, 0, stream>>>(
          static_cast<const char*>(cache.data_ptr()),
          block_table.data_ptr<int32_t>(),
          reinterpret_cast<half*>(k_all.data_ptr<at::Half>()),
          page_bytes, row_bytes, page, slen);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      k_all_unpacked = true;
    }
  };
  half* out_f16_base = out_fp32 ? nullptr : reinterpret_cast<half*>(out.data_ptr<at::Half>());
  float* out_f32_base = out_fp32 ? out.data_ptr<float>() : nullptr;

  const float alpha_scale = static_cast<float>(scale);
  const float alpha_one = 1.0f;
  const float beta_zero = 0.0f;

  int64_t hit_blks = 0, fb_blks = 0, sum_u = 0;
  std::vector<int> fb_blk_ids;

  for (int b0 = 0; b0 < total_blks; b0 += batch_blks) {
    const int nb = std::min(batch_blks, total_blks - b0);
    C10_CUDA_CHECK(cudaMemsetAsync(
        tok_mask.data_ptr(), 0,
        static_cast<size_t>(nb) * slen * static_cast<size_t>(mask_elem_bytes), stream));
    C10_CUDA_CHECK(cudaMemsetAsync(
        u_counts.data_ptr(), 0, static_cast<size_t>(nb) * sizeof(int32_t), stream));

    const int compact_blocks = std::min(64, (slen + 255) / 256);
    if (kBQ == 64) {
      dsa_union_mark_kernel<64, uint64_t><<<dim3(64, nb), 256, 0, stream>>>(
          logical.data_ptr<int32_t>(), logical.stride(0), width,
          b0, nb, rows,
          reinterpret_cast<uint64_t*>(tok_mask.data_ptr()), slen,
          static_cast<int>(dcp_world), static_cast<int>(dcp_rank));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      dsa_union_compact_kernel<uint64_t><<<dim3(compact_blocks, nb), 256, 0, stream>>>(
          reinterpret_cast<const uint64_t*>(tok_mask.data_ptr()),
          slen, kMaxU,
          union_pos.data_ptr<int32_t>(),
          reinterpret_cast<uint64_t*>(union_mask.data_ptr()),
          u_counts.data_ptr<int32_t>());
    } else {
      dsa_union_mark_kernel<32, uint32_t><<<dim3(32, nb), 256, 0, stream>>>(
          logical.data_ptr<int32_t>(), logical.stride(0), width,
          b0, nb, rows,
          reinterpret_cast<uint32_t*>(tok_mask.data_ptr()), slen,
          static_cast<int>(dcp_world), static_cast<int>(dcp_rank));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      dsa_union_compact_kernel<uint32_t><<<dim3(compact_blocks, nb), 256, 0, stream>>>(
          reinterpret_cast<const uint32_t*>(tok_mask.data_ptr()),
          slen, kMaxU,
          union_pos.data_ptr<int32_t>(),
          reinterpret_cast<uint64_t*>(union_mask.data_ptr()),
          u_counts.data_ptr<int32_t>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    C10_CUDA_CHECK(cudaMemcpyAsync(
        h_counts_pinned, u_counts.data_ptr<int32_t>(),
        static_cast<size_t>(nb) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    const int32_t* h_cnt = h_counts_pinned;

    const int flash_min_u = use_flash ? std::min(env_flash_min_u, kCublasMaxU) : kMaxU;
    bool any_cublas = false;
    if (use_flash) {
      bool any_flash = false;
      for (int bi = 0; bi < nb; ++bi) {
        const int blk = b0 + bi;
        const int u_len = h_cnt[bi];
        if (u_len <= 0) {
          sum_u += u_len;
          any_flash = true;
        } else if (u_len <= flash_min_u) {
          any_cublas = true;
        } else if (u_len <= kMaxU) {
          sum_u += u_len;
          hit_blks++;
          any_flash = true;
        } else {
          sum_u += u_len;
          fb_blks++;
          fb_blk_ids.push_back(blk);
        }
      }
      if (any_flash) {
        const dim3 grid(kBQ / 4, nb, heads / 8);
        if (use_linear_k) {
          ensure_k_all();
          const char* k_lin = reinterpret_cast<const char*>(k_all.data_ptr<at::Half>());
          if (!out_fp32) {
            launch_hy4_dsa_flash_union<true, false, false>(
                grid, stream, q_base, k_lin, block_table.data_ptr<int32_t>(),
                union_pos.data_ptr<int32_t>(),
                reinterpret_cast<const uint64_t*>(union_mask.data_ptr()),
                u_counts.data_ptr<int32_t>(), sinks_ptr,
                out_f16_base, out_f32_base, lse_base,
                page_bytes, row_bytes, page, rows, heads, b0, kBQ, kMaxU, flash_min_u, alpha_scale);
          } else {
            launch_hy4_dsa_flash_union<true, false, true>(
                grid, stream, q_base, k_lin, block_table.data_ptr<int32_t>(),
                union_pos.data_ptr<int32_t>(),
                reinterpret_cast<const uint64_t*>(union_mask.data_ptr()),
                u_counts.data_ptr<int32_t>(), sinks_ptr,
                out_f16_base, out_f32_base, lse_base,
                page_bytes, row_bytes, page, rows, heads, b0, kBQ, kMaxU, flash_min_u, alpha_scale);
          }
        } else if (is_fp8 && !out_fp32) {
          launch_hy4_dsa_flash_union<false, true, false>(
              grid, stream, q_base, static_cast<const char*>(cache.data_ptr()),
              block_table.data_ptr<int32_t>(), union_pos.data_ptr<int32_t>(),
              reinterpret_cast<const uint64_t*>(union_mask.data_ptr()),
              u_counts.data_ptr<int32_t>(), sinks_ptr,
              out_f16_base, out_f32_base, lse_base,
              page_bytes, row_bytes, page, rows, heads, b0, kBQ, kMaxU, flash_min_u, alpha_scale);
        } else if (is_fp8 && out_fp32) {
          launch_hy4_dsa_flash_union<false, true, true>(
              grid, stream, q_base, static_cast<const char*>(cache.data_ptr()),
              block_table.data_ptr<int32_t>(), union_pos.data_ptr<int32_t>(),
              reinterpret_cast<const uint64_t*>(union_mask.data_ptr()),
              u_counts.data_ptr<int32_t>(), sinks_ptr,
              out_f16_base, out_f32_base, lse_base,
              page_bytes, row_bytes, page, rows, heads, b0, kBQ, kMaxU, flash_min_u, alpha_scale);
        } else if (!is_fp8 && !out_fp32) {
          launch_hy4_dsa_flash_union<false, false, false>(
              grid, stream, q_base, static_cast<const char*>(cache.data_ptr()),
              block_table.data_ptr<int32_t>(), union_pos.data_ptr<int32_t>(),
              reinterpret_cast<const uint64_t*>(union_mask.data_ptr()),
              u_counts.data_ptr<int32_t>(), sinks_ptr,
              out_f16_base, out_f32_base, lse_base,
              page_bytes, row_bytes, page, rows, heads, b0, kBQ, kMaxU, flash_min_u, alpha_scale);
        } else {
          launch_hy4_dsa_flash_union<false, false, true>(
              grid, stream, q_base, static_cast<const char*>(cache.data_ptr()),
              block_table.data_ptr<int32_t>(), union_pos.data_ptr<int32_t>(),
              reinterpret_cast<const uint64_t*>(union_mask.data_ptr()),
              u_counts.data_ptr<int32_t>(), sinks_ptr,
              out_f16_base, out_f32_base, lse_base,
              page_bytes, row_bytes, page, rows, heads, b0, kBQ, kMaxU, flash_min_u, alpha_scale);
        }
      }
      if (!any_cublas) continue;
      ensure_cublas_bufs();
      k_base = reinterpret_cast<half*>(k_buf.data_ptr<at::Half>());
      s_ptr = reinterpret_cast<half*>(s_buf.data_ptr<at::Half>());
      p_ptr = p_buf.defined() ? reinterpret_cast<half*>(p_buf.data_ptr<at::Half>()) : s_ptr;
    }

    for (int bi = 0; bi < nb; ++bi) {
      if (use_flash && (h_cnt[bi] <= 0 || h_cnt[bi] > flash_min_u)) continue;
      const int blk = b0 + bi;
      const int b_start = blk * kBQ;
      const int bq = std::min(kBQ, rows - b_start);
      const int u_len = h_cnt[bi];
      sum_u += u_len;

      if (u_len <= 0) {
        out.narrow(0, b_start, bq).zero_();
        if (has_lse) {
          lse->narrow(0, b_start, bq).fill_(-std::numeric_limits<float>::infinity());
        }
        continue;
      }

      if (u_len <= kMaxU) {
        hit_blks++;
        const int u_pad = (u_len + 7) & ~7;
        const int32_t* pos_b = union_pos.data_ptr<int32_t>() + static_cast<int64_t>(bi) * kMaxU;
        const uint64_t* mask_b = reinterpret_cast<const uint64_t*>(union_mask.data_ptr()) + static_cast<int64_t>(bi) * kMaxU;

        if (is_fp8) {
          dsa_unpack_union_kv_kernel<true><<<(u_len + 3) >> 2, 128, 0, stream>>>(
              static_cast<const char*>(cache.data_ptr()),
              block_table.data_ptr<int32_t>(), pos_b, k_base,
              page_bytes, row_bytes, page, u_len);
        } else {
          dsa_unpack_union_kv_kernel<false><<<(u_len + 3) >> 2, 128, 0, stream>>>(
              static_cast<const char*>(cache.data_ptr()),
              block_table.data_ptr<int32_t>(), pos_b, k_base,
              page_bytes, row_bytes, page, u_len);
        }
        if (u_pad > u_len) {
          C10_CUDA_CHECK(cudaMemsetAsync(
              k_base + static_cast<int64_t>(u_len) * kKvADim, 0,
              static_cast<size_t>(u_pad - u_len) * kKvADim * sizeof(half), stream));
        }

        const int m_q = bq * heads;
        const half* q_b = q_base + static_cast<int64_t>(b_start) * heads * kKvADim;
        float* lse_b = has_lse ? (lse_base + static_cast<int64_t>(b_start) * heads) : nullptr;

        cublasStatus_t st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            u_pad, m_q, kKvADim,
            &alpha_scale,
            k_base, CUDA_R_16F, kKvADim,
            q_b, CUDA_R_16F, kKvADim,
            &beta_zero,
            s_ptr, CUDA_R_16F, u_pad,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "DSA union QK failed: ", int(st));

        half* pv_in = s_ptr;
        if (u_pad <= 4096) {
          dsa_union_softmax_vec_kernel<256, 2><<<m_q, 256, 0, stream>>>(
              s_ptr, mask_b, sinks_ptr, s_ptr, lse_b, heads, u_len, u_pad);
        } else if (u_pad <= 8192) {
          dsa_union_softmax_vec_kernel<512, 2><<<m_q, 512, 0, stream>>>(
              s_ptr, mask_b, sinks_ptr, s_ptr, lse_b, heads, u_len, u_pad);
        } else if (u_pad <= 16384) {
          dsa_union_softmax_vec_kernel<512, 4><<<m_q, 512, 0, stream>>>(
              s_ptr, mask_b, sinks_ptr, s_ptr, lse_b, heads, u_len, u_pad);
        } else {
          pv_in = p_ptr;
          dsa_union_softmax_kernel<<<m_q, 256, 0, stream>>>(
              s_ptr, mask_b, sinks_ptr, p_ptr, lse_b, heads, u_len, u_pad);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        void* out_b = out_fp32
            ? static_cast<void*>(out_f32_base + static_cast<int64_t>(b_start) * heads * kKvRank)
            : static_cast<void*>(out_f16_base + static_cast<int64_t>(b_start) * heads * kKvRank);
        const cublasGemmAlgo_t pv_algo =
            (!out_fp32 && u_pad > 8192 && m_q >= 256)
                ? CUBLAS_GEMM_ALGO10_TENSOR_OP
                : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        st = cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N,
            kKvRank, m_q, u_pad,
            &alpha_one,
            k_base, CUDA_R_16F, kKvADim,
            pv_in, CUDA_R_16F, u_pad,
            &beta_zero,
            out_b, out_fp32 ? CUDA_R_32F : CUDA_R_16F, kKvRank,
            CUBLAS_COMPUTE_32F, pv_algo);
        TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "DSA union PV failed: ", int(st));
      } else {
        fb_blks++;
        fb_blk_ids.push_back(blk);
      }
    }
  }

  if (!fb_blk_ids.empty()) {
    int fb_rows = 0;
    for (int blk : fb_blk_ids) {
      fb_rows += std::min(kBQ, rows - blk * kBQ);
    }
    auto fb_q = torch::empty({fb_rows, heads, kKvADim}, q.options());
    auto fb_out = torch::empty({fb_rows, heads, kKvRank},
                               q.options().dtype(has_lse ? torch::kFloat : torch::kHalf));
    auto fb_slots = torch::empty({fb_rows, local_width}, q.options().dtype(torch::kInt32));
    auto fb_counts = torch::empty({fb_rows}, q.options().dtype(torch::kInt32));
    std::optional<torch::Tensor> fb_lse = has_lse
        ? std::optional<torch::Tensor>(torch::empty({fb_rows, heads}, q.options().dtype(torch::kFloat)))
        : std::nullopt;
    int dst_r = 0;
    for (int blk : fb_blk_ids) {
      const int b_start = blk * kBQ;
      const int bq = std::min(kBQ, rows - b_start);
      fb_q.narrow(0, dst_r, bq).copy_(q.narrow(0, b_start, bq), true);
      dsa_map_fallback_slots_kernel<<<bq, 256, 0, stream>>>(
          logical.data_ptr<int32_t>() + static_cast<int64_t>(b_start) * logical.stride(0),
          logical.stride(0),
          block_table.data_ptr<int32_t>(), page, bq, width,
          static_cast<int>(dcp_world), static_cast<int>(dcp_rank),
          fb_slots.data_ptr<int32_t>() + static_cast<int64_t>(dst_r) * local_width,
          fb_counts.data_ptr<int32_t>() + dst_r);
      dst_r += bq;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    paged_prefill_sm70(fb_q, cache, fb_slots, fb_counts,
                       sinks, fb_out, fb_lse, scale, fallback_mode);
    dst_r = 0;
    for (int blk : fb_blk_ids) {
      const int b_start = blk * kBQ;
      const int bq = std::min(kBQ, rows - b_start);
      if (has_lse && !out_fp32) {
        out.narrow(0, b_start, bq).copy_(fb_out.narrow(0, dst_r, bq).to(torch::kHalf), true);
      } else {
        out.narrow(0, b_start, bq).copy_(fb_out.narrow(0, dst_r, bq), true);
      }
      if (has_lse) {
        lse->narrow(0, b_start, bq).copy_(fb_lse->narrow(0, dst_r, bq), true);
      }
      dst_r += bq;
    }
  }
  return {hit_blks, fb_blks, sum_u};
}

__global__ void transpose_sigmoid_mul_kernel(
    const half* __restrict__ x,      // [H, M, D] contiguous (D % 8 == 0)
    const half* __restrict__ gate,   // [M, H * D] contiguous
    half* __restrict__ out,          // [M, H * D] contiguous
    int H,
    int M,
    int D_u4) {                      // D / 8
  const int m = blockIdx.x;
  const int vec = blockIdx.y * blockDim.x + threadIdx.x;
  const int row_u4 = H * D_u4;
  if (m >= M || vec >= row_u4) return;
  const int h = vec / D_u4;
  const int d_u4 = vec - h * D_u4;

  const int64_t x_idx = (static_cast<int64_t>(h) * M + m) * D_u4 + d_u4;
  const int64_t g_idx = static_cast<int64_t>(m) * row_u4 + vec;
  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x) + x_idx);
  const uint4 gv = __ldg(reinterpret_cast<const uint4*>(gate) + g_idx);
  const half* xh = reinterpret_cast<const half*>(&xv);
  const half* gh = reinterpret_cast<const half*>(&gv);
  half oh[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const half sig_h = __float2half_rn(1.0f / (1.0f + expf(-__half2float(gh[i]))));
    oh[i] = __float2half_rn(__half2float(xh[i]) * __half2float(sig_h));
  }
  reinterpret_cast<uint4*>(out)[g_idx] = *reinterpret_cast<const uint4*>(oh);
}

torch::Tensor transpose_sigmoid_mul_sm70(
    const torch::Tensor& x,
    const torch::Tensor& gate) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf && x.is_contiguous() && x.dim() == 3);
  TORCH_CHECK(gate.is_cuda() && gate.scalar_type() == torch::kHalf && gate.is_contiguous() && gate.dim() == 2);
  const int H = static_cast<int>(x.size(0));
  const int M = static_cast<int>(x.size(1));
  const int D = static_cast<int>(x.size(2));
  TORCH_CHECK((D & 7) == 0 && gate.size(0) == M && gate.size(1) == H * D);
  auto out = torch::empty({M, H * D}, x.options());
  if (M == 0) return out;
  const at::cuda::CUDAGuard device_guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int D_u4 = D >> 3;
  const int row_u4 = H * D_u4;
  constexpr int kThreads = 256;
  const dim3 grid(M, (row_u4 + kThreads - 1) / kThreads);
  transpose_sigmoid_mul_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(gate.data_ptr<at::Half>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      H, M, D_u4);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor transpose_sigmoid_mul_sm70_meta(
    const torch::Tensor& x,
    const torch::Tensor& gate) {
  return torch::empty({x.size(1), x.size(0) * x.size(2)}, x.options());
}

std::tuple<int64_t, int64_t, int64_t> dsa_prefill_union_sm70_meta(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& logical,
    const std::optional<torch::Tensor>& sinks,
    torch::Tensor& out,
    int64_t seq_len,
    double scale,
    int64_t bq_tile,
    int64_t max_u,
    int64_t fallback_mode,
    const std::optional<torch::Tensor>& lse,
    int64_t dcp_world,
    int64_t dcp_rank) {
  return {0, 0, 0};
}


void dsa_map_slots_sm70(
    const torch::Tensor& logical,
    const torch::Tensor& block_table,
    torch::Tensor& phys_slots,
    torch::Tensor& counts,
    int64_t page) {
  const int rows = static_cast<int>(logical.size(0));
  const int width = static_cast<int>(logical.size(1));
  if (rows == 0) return;
  const at::cuda::CUDAGuard device_guard(logical.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  dsa_map_fallback_slots_kernel<<<rows, 256, 0, stream>>>(
      logical.data_ptr<int32_t>(), logical.stride(0),
      block_table.data_ptr<int32_t>(), static_cast<int>(page),
      rows, width, 1, 0,
      phys_slots.data_ptr<int32_t>(), counts.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


// =========================================================================
// HY4_PF_Q_FUSE: Zero-copy strided BMM directly into Q[:, :, :R] + fused
// interleaved FP32-math RoPE into Q[:, :, R:] & K_pe, plus single-pass
// tail-RoPE for IndexPool (eliminates all Q/K/RoPE torch.cat & torch.stack).
// =========================================================================

__global__ void rope_write_qk_kernel(
    const __half* __restrict__ q_pe,
    int64_t q_pe_s0,
    int64_t q_pe_s1,
    const __half* __restrict__ k_pe,
    int64_t k_pe_s0,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    int H,
    int R,
    int ROPE) {
  int row = blockIdx.x;
  int head = blockIdx.y;
  int pair = threadIdx.x;
  int half_rope = ROPE >> 1;
  if (pair >= half_rope) return;

  const __half* src = (head == H)
      ? (k_pe + static_cast<int64_t>(row) * k_pe_s0)
      : (q_pe + static_cast<int64_t>(row) * q_pe_s0 + static_cast<int64_t>(head) * q_pe_s1);
  __half* dst = (head == H)
      ? (k_out + static_cast<int64_t>(row) * ROPE)
      : (q_out + (static_cast<int64_t>(row) * H + head) * (R + ROPE) + R);

  float c = cos_ptr[static_cast<int64_t>(row) * half_rope + pair];
  float s = sin_ptr[static_cast<int64_t>(row) * half_rope + pair];
  float even = __half2float(src[2 * pair]);
  float odd  = __half2float(src[2 * pair + 1]);
  float re = __fsub_rn(__fmul_rn(even, c), __fmul_rn(odd, s));
  float ro = __fadd_rn(__fmul_rn(odd, c), __fmul_rn(even, s));
  dst[2 * pair]     = __float2half_rn(re);
  dst[2 * pair + 1] = __float2half_rn(ro);
}

std::tuple<torch::Tensor, torch::Tensor> bmm_q_rope_sm70(
    const torch::Tensor& q_nope,
    const torch::Tensor& w_uk,
    const torch::Tensor& q_pe,
    const torch::Tensor& k_pe,
    const torch::Tensor& cos,
    const torch::Tensor& sin) {
  TORCH_CHECK(q_nope.is_cuda() && q_nope.dtype() == torch::kHalf, "q_nope must be CUDA FP16");
  TORCH_CHECK(w_uk.is_cuda() && w_uk.dtype() == torch::kHalf && w_uk.is_contiguous(), "w_uk must be contiguous CUDA FP16");
  TORCH_CHECK(q_pe.is_cuda() && q_pe.dtype() == torch::kHalf, "q_pe must be CUDA FP16");
  TORCH_CHECK(k_pe.is_cuda() && k_pe.dtype() == torch::kHalf, "k_pe must be CUDA FP16");
  TORCH_CHECK(cos.is_cuda() && cos.dtype() == torch::kFloat, "cos must be CUDA FP32");
  TORCH_CHECK(sin.is_cuda() && sin.dtype() == torch::kFloat, "sin must be CUDA FP32");
  TORCH_CHECK(q_nope.dim() == 3 && q_nope.stride(2) == 1, "q_nope must be [M, H, K] with unit last stride");
  TORCH_CHECK(q_pe.dim() == 3 && q_pe.stride(2) == 1, "q_pe must be [M, H, ROPE] with unit last stride");
  TORCH_CHECK(k_pe.dim() == 2 && k_pe.stride(1) == 1, "k_pe must be [M, ROPE] with unit last stride");

  const int64_t M = q_nope.size(0);
  const int64_t H = q_nope.size(1);
  const int64_t K = q_nope.size(2);
  const int64_t R = w_uk.size(1);
  const int64_t ROPE = q_pe.size(2);
  TORCH_CHECK(w_uk.size(0) == H && w_uk.size(2) == K, "w_uk shape mismatch");
  TORCH_CHECK(ROPE % 2 == 0 && ROPE <= 512, "ROPE must be even and <= 512");

  const at::cuda::CUDAGuard guard(q_nope.device());
  auto q_out = at::empty({M, H, R + ROPE}, q_nope.options());
  auto k_out = at::empty({M, ROPE}, k_pe.options());
  if (M == 0) {
    return std::make_tuple(q_out, k_out);
  }

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  float alpha = 1.0f;
  float beta = 0.0f;
  // Column-major: C_h[R, M] = op(A_h)[R, K] * op(B_h)[K, M]
  // A_h = w_uk[h] row-major [R, K] -> col-major [K, R], OP_T -> [R, K]
  // B_h = q_nope[:, h, :] row-major [M, K] -> col-major [K, M] with ldb=q_nope.stride(0), strideB=q_nope.stride(1)
  // C_h = q_out[:, h, :R] row-major [M, R] -> col-major [R, M] with ldc=H*(R+ROPE), strideC=R+ROPE
  cublasStatus_t st = cublasGemmStridedBatchedEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      static_cast<int>(R),
      static_cast<int>(M),
      static_cast<int>(K),
      &alpha,
      reinterpret_cast<const __half*>(w_uk.data_ptr<at::Half>()),
      CUDA_R_16F,
      static_cast<int>(K),
      static_cast<long long>(R * K),
      reinterpret_cast<const __half*>(q_nope.data_ptr<at::Half>()),
      CUDA_R_16F,
      static_cast<int>(q_nope.stride(0)),
      static_cast<long long>(q_nope.stride(1)),
      &beta,
      reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
      CUDA_R_16F,
      static_cast<int>(H * (R + ROPE)),
      static_cast<long long>(R + ROPE),
      static_cast<int>(H),
      CUDA_R_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "bmm_q_rope_sm70 cublasGemmStridedBatchedEx failed: ", int(st));

  auto cos_c = cos.contiguous();
  auto sin_c = sin.contiguous();
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(H + 1));
  int threads = static_cast<int>(ROPE / 2);
  rope_write_qk_kernel<<<grid, threads, 0, stream>>>(
      reinterpret_cast<const __half*>(q_pe.data_ptr<at::Half>()),
      q_pe.stride(0),
      q_pe.stride(1),
      reinterpret_cast<const __half*>(k_pe.data_ptr<at::Half>()),
      k_pe.stride(0),
      cos_c.data_ptr<float>(),
      sin_c.data_ptr<float>(),
      reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(k_out.data_ptr<at::Half>()),
      static_cast<int>(H),
      static_cast<int>(R),
      static_cast<int>(ROPE));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(q_out, k_out);
}

std::tuple<torch::Tensor, torch::Tensor> bmm_q_rope_sm70_meta(
    const torch::Tensor& q_nope,
    const torch::Tensor& w_uk,
    const torch::Tensor& q_pe,
    const torch::Tensor& k_pe,
    const torch::Tensor& cos,
    const torch::Tensor& sin) {
  return std::make_tuple(
      at::empty({q_nope.size(0), q_nope.size(1), w_uk.size(1) + q_pe.size(2)}, q_nope.options()),
      at::empty({k_pe.size(0), k_pe.size(1)}, k_pe.options()));
}

__global__ void rope_tail_kernel(
    const __half* __restrict__ x,
    int64_t x_s0,
    int64_t x_s1,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    __half* __restrict__ out,
    int H,
    int D,
    int nope_dim,
    int rope_dim) {
  int row = blockIdx.x;
  int head = blockIdx.y;
  const __half* src = x + static_cast<int64_t>(row) * x_s0 + static_cast<int64_t>(head) * x_s1;
  __half* dst = out + (static_cast<int64_t>(row) * H + head) * D;
  int half_d = D >> 1;
  int half_nope = nope_dim >> 1;
  int half_rope = rope_dim >> 1;

  for (int p = threadIdx.x; p < half_d; p += blockDim.x) {
    if (p < half_nope) {
      dst[2 * p]     = src[2 * p];
      dst[2 * p + 1] = src[2 * p + 1];
    } else {
      int rp = p - half_nope;
      float c = cos_ptr[static_cast<int64_t>(row) * half_rope + rp];
      float s = sin_ptr[static_cast<int64_t>(row) * half_rope + rp];
      float even = __half2float(src[2 * p]);
      float odd  = __half2float(src[2 * p + 1]);
      float re = __fsub_rn(__fmul_rn(even, c), __fmul_rn(odd, s));
      float ro = __fadd_rn(__fmul_rn(odd, c), __fmul_rn(even, s));
      dst[2 * p]     = __float2half_rn(re);
      dst[2 * p + 1] = __float2half_rn(ro);
    }
  }
}

torch::Tensor rope_tail_sm70(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t rope_dim) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == torch::kHalf, "x must be CUDA FP16");
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3, "x must be 2D or 3D");
  TORCH_CHECK(x.stride(-1) == 1, "x must have unit last stride");
  const int64_t M = x.size(0);
  const int64_t H = (x.dim() == 3) ? x.size(1) : 1;
  const int64_t D = x.size(-1);
  const int64_t nope_dim = D - rope_dim;
  TORCH_CHECK(nope_dim >= 0 && (D % 2 == 0) && (rope_dim % 2 == 0), "D and rope_dim must be even with rope_dim <= D");

  const at::cuda::CUDAGuard guard(x.device());
  auto out = at::empty(x.sizes(), x.options());
  if (M == 0) return out;

  auto cos_c = cos.reshape({M, rope_dim / 2}).contiguous();
  auto sin_c = sin.reshape({M, rope_dim / 2}).contiguous();
  int64_t s0 = x.stride(0);
  int64_t s1 = (x.dim() == 3) ? x.stride(1) : 0;
  int threads = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(32, ((D / 2) + 31) & ~31)));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(M), static_cast<unsigned>(H));
  rope_tail_kernel<<<grid, threads, 0, stream>>>(
      reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
      s0, s1,
      cos_c.data_ptr<float>(),
      sin_c.data_ptr<float>(),
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      static_cast<int>(H),
      static_cast<int>(D),
      static_cast<int>(nope_dim),
      static_cast<int>(rope_dim));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor rope_tail_sm70_meta(
    const torch::Tensor& x,
    const torch::Tensor& cos,
    const torch::Tensor& sin,
    int64_t rope_dim) {
  return at::empty(x.sizes(), x.options());
}


// =========================================================================
// HY4_DCP_FUSED_MERGE: Fused CUDA pack + unpack/combine/sink/fp16 for
// DCP all-to-all LSE reduction (replaces 8 kernels/layer with 2 kernels).
// =========================================================================

__global__ void dcp_a2a_pack_kernel(
    const float* __restrict__ latent,
    int64_t lat_s0, int64_t lat_s1,
    const float* __restrict__ lse,
    int64_t lse_s0,
    float* __restrict__ send_buf,
    int N, int B, int H_per_rank, int D) {
  int b = blockIdx.x;
  int lh = blockIdx.y;
  int r = blockIdx.z;
  int src_h = r * H_per_rank + lh;
  const float* src = latent + static_cast<int64_t>(b) * lat_s0 + static_cast<int64_t>(src_h) * lat_s1;
  float* dst = send_buf + (((static_cast<int64_t>(r) * B + b) * H_per_rank + lh) * (D + 1));
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    dst[d] = src[d];
  }
  if (threadIdx.x == 0) {
    dst[D] = lse[static_cast<int64_t>(b) * lse_s0 + src_h];
  }
}

void dcp_a2a_pack_sm70(
    const torch::Tensor& latent,
    const torch::Tensor& lse,
    torch::Tensor& send_buf) {
  TORCH_CHECK(latent.is_cuda() && latent.dtype() == torch::kFloat && latent.dim() == 3 && latent.stride(2) == 1);
  TORCH_CHECK(lse.is_cuda() && lse.dtype() == torch::kFloat && lse.dim() == 2 && lse.stride(1) == 1);
  TORCH_CHECK(send_buf.is_cuda() && send_buf.dtype() == torch::kFloat && send_buf.dim() == 4 && send_buf.is_contiguous());
  const int N = static_cast<int>(send_buf.size(0));
  const int B = static_cast<int>(send_buf.size(1));
  const int H_per_rank = static_cast<int>(send_buf.size(2));
  const int D = static_cast<int>(latent.size(2));
  TORCH_CHECK(latent.size(0) == B && latent.size(1) == N * H_per_rank && send_buf.size(3) == D + 1);
  if (B == 0) return;
  const at::cuda::CUDAGuard guard(latent.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(B), static_cast<unsigned>(H_per_rank), static_cast<unsigned>(N));
  dcp_a2a_pack_kernel<<<grid, 256, 0, stream>>>(
      latent.data_ptr<float>(), latent.stride(0), latent.stride(1),
      lse.data_ptr<float>(), lse.stride(0),
      send_buf.data_ptr<float>(),
      N, B, H_per_rank, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp_a2a_pack_sm70_meta(const torch::Tensor&, const torch::Tensor&, torch::Tensor&) {}

__device__ __forceinline__ float sanitize_lse(float v) {
  return (isnan(v) || isinf(v) && v > 0.0f) ? -INFINITY : v;
}

__global__ void dcp_a2a_combine_sink_kernel(
    const float* __restrict__ recv_buf,
    const float* __restrict__ sink_f32,
    const __half* __restrict__ sink_f16,
    __half* __restrict__ out_fp16,
    int N, int B, int H_per_rank, int D) {
  int b = blockIdx.x;
  int h = blockIdx.y;
  int stride_r = B * H_per_rank * (D + 1);
  int base_bh = (b * H_per_rank + h) * (D + 1);

  float sink = (sink_f32 != nullptr) ? sink_f32[h] : __half2float(sink_f16[h]);
  float m = sink;
  for (int r = 0; r < N; ++r) {
    float lv = sanitize_lse(recv_buf[static_cast<int64_t>(r) * stride_r + base_bh + D]);
    m = fmaxf(m, lv);
  }
  if (!isfinite(m)) {
    __half* dst = out_fp16 + (static_cast<int64_t>(b) * H_per_rank + h) * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      dst[d] = __float2half_rn(0.0f);
    }
    return;
  }

  float denom = expf(sink - m);
  for (int r = 0; r < N; ++r) {
    float lv = sanitize_lse(recv_buf[static_cast<int64_t>(r) * stride_r + base_bh + D]);
    if (isfinite(lv)) {
      denom += expf(lv - m);
    }
  }
  float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

  // Fast path for N == 2 (standard 1M DCP=2)
  __half* dst = out_fp16 + (static_cast<int64_t>(b) * H_per_rank + h) * D;
  if (N == 2) {
    float l0 = sanitize_lse(recv_buf[base_bh + D]);
    float l1 = sanitize_lse(recv_buf[stride_r + base_bh + D]);
    float s0 = isfinite(l0) ? (expf(l0 - m) * inv_denom) : 0.0f;
    float s1 = isfinite(l1) ? (expf(l1 - m) * inv_denom) : 0.0f;
    const float* p0 = recv_buf + base_bh;
    const float* p1 = recv_buf + stride_r + base_bh;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      dst[d] = __float2half_rn(p0[d] * s0 + p1[d] * s1);
    }
  } else {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float acc = 0.0f;
      for (int r = 0; r < N; ++r) {
        float lv = sanitize_lse(recv_buf[static_cast<int64_t>(r) * stride_r + base_bh + D]);
        if (isfinite(lv)) {
          acc += recv_buf[static_cast<int64_t>(r) * stride_r + base_bh + d] * (expf(lv - m) * inv_denom);
        }
      }
      dst[d] = __float2half_rn(acc);
    }
  }
}

torch::Tensor dcp_a2a_combine_sink_sm70(
    const torch::Tensor& recv_buf,
    const torch::Tensor& attn_sink) {
  TORCH_CHECK(recv_buf.is_cuda() && recv_buf.dtype() == torch::kFloat && recv_buf.dim() == 4 && recv_buf.is_contiguous());
  TORCH_CHECK(attn_sink.is_cuda() && (attn_sink.dtype() == torch::kFloat || attn_sink.dtype() == torch::kHalf));
  const int N = static_cast<int>(recv_buf.size(0));
  const int B = static_cast<int>(recv_buf.size(1));
  const int H_per_rank = static_cast<int>(recv_buf.size(2));
  const int D = static_cast<int>(recv_buf.size(3) - 1);
  const at::cuda::CUDAGuard guard(recv_buf.device());
  auto out = at::empty({B, H_per_rank, D}, recv_buf.options().dtype(torch::kHalf));
  if (B == 0) return out;
  auto sink_c = attn_sink.contiguous();
  const float* s_f32 = (sink_c.dtype() == torch::kFloat) ? sink_c.data_ptr<float>() : nullptr;
  const __half* s_f16 = (sink_c.dtype() == torch::kHalf) ? reinterpret_cast<const __half*>(sink_c.data_ptr<at::Half>()) : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(B), static_cast<unsigned>(H_per_rank));
  dcp_a2a_combine_sink_kernel<<<grid, 256, 0, stream>>>(
      recv_buf.data_ptr<float>(), s_f32, s_f16,
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      N, B, H_per_rank, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor dcp_a2a_combine_sink_sm70_meta(
    const torch::Tensor& recv_buf,
    const torch::Tensor&) {
  return at::empty({recv_buf.size(1), recv_buf.size(2), recv_buf.size(3) - 1},
                   recv_buf.options().dtype(torch::kHalf));
}

void dsa_map_slots_sm70_meta(
    const torch::Tensor& logical,
    const torch::Tensor& block_table,
    torch::Tensor& phys_slots,
    torch::Tensor& counts,
    int64_t page) {}


// =========================================================================
// FP16-latent + FP32-LSE DCP all-to-all (halves NVLink payload!)
// Row layout per (r, b, lh): D halves (1024 B) + float lse at [D..D+1] + 6 pad halves = D+8 halves (1040 B, 16-byte aligned).
// =========================================================================

template <bool SrcFp16>
__global__ void dcp_a2a_pack_fp16_kernel(
    const void* __restrict__ latent_void,
    int64_t lat_s0, int64_t lat_s1,
    const float* __restrict__ lse,
    int64_t lse_s0,
    __half* __restrict__ send_buf,
    int N, int B, int H_per_rank, int D) {
  const int b = blockIdx.x;
  const int lh = blockIdx.y;
  const int r = blockIdx.z;
  const int src_h = r * H_per_rank + lh;
  const int stride_row = D + 8;
  __half* dst = send_buf + ((static_cast<int64_t>(r) * B + b) * H_per_rank + lh) * stride_row;

  if constexpr (SrcFp16) {
    const __half* src = reinterpret_cast<const __half*>(latent_void) +
                        static_cast<int64_t>(b) * lat_s0 + static_cast<int64_t>(src_h) * lat_s1;
    const int d_u4 = D >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < d_u4; i += blockDim.x) {
      dst4[i] = __ldg(src4 + i);
    }
  } else {
    const float* src = reinterpret_cast<const float*>(latent_void) +
                       static_cast<int64_t>(b) * lat_s0 + static_cast<int64_t>(src_h) * lat_s1;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      dst[d] = __float2half_rn(src[d]);
    }
  }
  if (threadIdx.x == 0) {
    *reinterpret_cast<float*>(dst + D) = lse[static_cast<int64_t>(b) * lse_s0 + src_h];
  }
}

void dcp_a2a_pack_fp16_sm70(
    const torch::Tensor& latent,
    const torch::Tensor& lse,
    torch::Tensor& send_buf) {
  const bool is_f16 = (latent.dtype() == torch::kHalf);
  TORCH_CHECK(latent.is_cuda() && (is_f16 || latent.dtype() == torch::kFloat) &&
              latent.dim() == 3 && latent.stride(2) == 1);
  TORCH_CHECK(lse.is_cuda() && lse.dtype() == torch::kFloat && lse.dim() == 2 && lse.stride(1) == 1);
  TORCH_CHECK(send_buf.is_cuda() && send_buf.dtype() == torch::kHalf &&
              send_buf.dim() == 4 && send_buf.is_contiguous());
  const int N = static_cast<int>(send_buf.size(0));
  const int B = static_cast<int>(send_buf.size(1));
  const int H_per_rank = static_cast<int>(send_buf.size(2));
  const int D = static_cast<int>(latent.size(2));
  TORCH_CHECK((D & 7) == 0 && latent.size(0) == B && latent.size(1) == N * H_per_rank &&
              send_buf.size(3) == D + 8);
  if (B == 0) return;
  const at::cuda::CUDAGuard guard(latent.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(B), static_cast<unsigned>(H_per_rank), static_cast<unsigned>(N));
  if (is_f16) {
    dcp_a2a_pack_fp16_kernel<true><<<grid, 64, 0, stream>>>(
        latent.const_data_ptr(), latent.stride(0), latent.stride(1),
        lse.data_ptr<float>(), lse.stride(0),
        reinterpret_cast<__half*>(send_buf.data_ptr<at::Half>()),
        N, B, H_per_rank, D);
  } else {
    dcp_a2a_pack_fp16_kernel<false><<<grid, 256, 0, stream>>>(
        latent.const_data_ptr(), latent.stride(0), latent.stride(1),
        lse.data_ptr<float>(), lse.stride(0),
        reinterpret_cast<__half*>(send_buf.data_ptr<at::Half>()),
        N, B, H_per_rank, D);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp_a2a_pack_fp16_sm70_meta(const torch::Tensor&, const torch::Tensor&, torch::Tensor&) {}

__global__ void dcp_a2a_combine_sink_fp16_kernel(
    const __half* __restrict__ recv_buf,
    const float* __restrict__ sink_f32,
    const __half* __restrict__ sink_f16,
    __half* __restrict__ out_fp16,
    int N, int B, int H_per_rank, int D) {
  const int b = blockIdx.x;
  const int h = blockIdx.y;
  const int stride_row = D + 8;
  const int64_t stride_r = static_cast<int64_t>(B) * H_per_rank * stride_row;
  const int64_t base_bh = (static_cast<int64_t>(b) * H_per_rank + h) * stride_row;

  const float sink = (sink_f32 != nullptr) ? sink_f32[h] : __half2float(sink_f16[h]);
  float m = sink;
  for (int r = 0; r < N; ++r) {
    const float lv = sanitize_lse(*reinterpret_cast<const float*>(recv_buf + static_cast<int64_t>(r) * stride_r + base_bh + D));
    m = fmaxf(m, lv);
  }
  __half* dst = out_fp16 + (static_cast<int64_t>(b) * H_per_rank + h) * D;
  const int d_u4 = D >> 3;
  uint4* dst4 = reinterpret_cast<uint4*>(dst);
  if (!isfinite(m)) {
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = threadIdx.x; i < d_u4; i += blockDim.x) dst4[i] = zero4;
    return;
  }

  float denom = expf(sink - m);
  for (int r = 0; r < N; ++r) {
    const float lv = sanitize_lse(*reinterpret_cast<const float*>(recv_buf + static_cast<int64_t>(r) * stride_r + base_bh + D));
    if (isfinite(lv)) denom += expf(lv - m);
  }
  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

  if (N == 2) {
    const float l0 = sanitize_lse(*reinterpret_cast<const float*>(recv_buf + base_bh + D));
    const float l1 = sanitize_lse(*reinterpret_cast<const float*>(recv_buf + stride_r + base_bh + D));
    const float s0 = isfinite(l0) ? (expf(l0 - m) * inv_denom) : 0.0f;
    const float s1 = isfinite(l1) ? (expf(l1 - m) * inv_denom) : 0.0f;
    const uint4* p0 = reinterpret_cast<const uint4*>(recv_buf + base_bh);
    const uint4* p1 = reinterpret_cast<const uint4*>(recv_buf + stride_r + base_bh);
    for (int i = threadIdx.x; i < d_u4; i += blockDim.x) {
      const uint4 v0 = __ldg(p0 + i);
      const uint4 v1 = __ldg(p1 + i);
      const __half* h0 = reinterpret_cast<const __half*>(&v0);
      const __half* h1 = reinterpret_cast<const __half*>(&v1);
      __half oh[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        oh[k] = __float2half_rn(__half2float(h0[k]) * s0 + __half2float(h1[k]) * s1);
      }
      dst4[i] = *reinterpret_cast<const uint4*>(oh);
    }
  } else {
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
      float acc = 0.0f;
      for (int r = 0; r < N; ++r) {
        const __half* pr = recv_buf + static_cast<int64_t>(r) * stride_r + base_bh;
        const float lv = sanitize_lse(*reinterpret_cast<const float*>(pr + D));
        if (isfinite(lv)) {
          acc += __half2float(pr[d]) * (expf(lv - m) * inv_denom);
        }
      }
      dst[d] = __float2half_rn(acc);
    }
  }
}

torch::Tensor dcp_a2a_combine_sink_fp16_sm70(
    const torch::Tensor& recv_buf,
    const torch::Tensor& attn_sink) {
  TORCH_CHECK(recv_buf.is_cuda() && recv_buf.dtype() == torch::kHalf &&
              recv_buf.dim() == 4 && recv_buf.is_contiguous());
  TORCH_CHECK(attn_sink.is_cuda() && (attn_sink.dtype() == torch::kFloat || attn_sink.dtype() == torch::kHalf));
  const int N = static_cast<int>(recv_buf.size(0));
  const int B = static_cast<int>(recv_buf.size(1));
  const int H_per_rank = static_cast<int>(recv_buf.size(2));
  const int D = static_cast<int>(recv_buf.size(3) - 8);
  TORCH_CHECK(D > 0 && (D & 7) == 0);
  const at::cuda::CUDAGuard guard(recv_buf.device());
  auto out = at::empty({B, H_per_rank, D}, recv_buf.options().dtype(torch::kHalf));
  if (B == 0) return out;
  auto sink_c = attn_sink.contiguous();
  const float* s_f32 = (sink_c.dtype() == torch::kFloat) ? sink_c.data_ptr<float>() : nullptr;
  const __half* s_f16 = (sink_c.dtype() == torch::kHalf) ? reinterpret_cast<const __half*>(sink_c.data_ptr<at::Half>()) : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(B), static_cast<unsigned>(H_per_rank));
  dcp_a2a_combine_sink_fp16_kernel<<<grid, (N == 2 ? 64 : 256), 0, stream>>>(
      reinterpret_cast<const __half*>(recv_buf.data_ptr<at::Half>()), s_f32, s_f16,
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
      N, B, H_per_rank, D);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor dcp_a2a_combine_sink_fp16_sm70_meta(
    const torch::Tensor& recv_buf,
    const torch::Tensor&) {
  return at::empty({recv_buf.size(1), recv_buf.size(2), recv_buf.size(3) - 8},
                   recv_buf.options().dtype(torch::kHalf));
}


// =========================================================================
// Phase 3: H=16 Single-CTA Paged Prefill for DCP=2 (100% O(1) at 128K..1M!)
// Reads & decodes each FP8 KV token ONCE across all 16 gathered heads (2x
// less KV bandwidth & FP8 decode than 8-head hy4_paged_prefill), reads
// logical indices + block_table directly (zero slot-mapping kernel), writes
// FP16/FP32 latent + FP32 LSE. Bit-exact to hy4_paged_prefill<IsFp8, 8>.
// =========================================================================

struct PagedPrefillH16DcpParams {
  const half* q;            // [rows, 16, 576]
  const char* cache;        // [num_pages, page, 656 or 576*2]
  const int32_t* block_table;
  const int32_t* logical;   // [rows, width]
  half* out_f16;            // [rows, 16, 512] (mutually exclusive with out_f32)
  float* out_f32;           // [rows, 16, 512]
  float* lse;               // [rows, 16]
  int64_t q_row_stride, q_head_stride;
  int64_t cache_page_bytes, cache_row_bytes;
  int64_t logical_stride;
  int page, local_width, dcp_world, dcp_rank;
  float scale;
};

template <bool IsFp8, int Mode>
__global__ void __launch_bounds__(256, 2)
hy4_paged_prefill_h16_dcp(const PagedPrefillH16DcpParams p) {
  constexpr bool PromotePvStep = (Mode & kPrefillPromotePvStep) != 0;
  constexpr int Tile = 16;
  constexpr int KeyStride = kKvADim + 16;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad = (lane >> 2) & 3;
  const int frag = (lane & 3) + ((lane & 16) ? 4 : 0);

  __shared__ __align__(16) half keys[Tile][KeyStride];      // 18,944 B
  __shared__ __align__(16) uint2 v_t[Tile / 4][kKvRank + 8]; // 16,640 B (transposed V for LDS.64 PV!)
  __shared__ volatile float scores[2][4][8][Tile];          //  4,096 B
  __shared__ volatile float rope_scores[2][4][8][Tile];     //  4,096 B
  __shared__ __align__(16) half probs[16][Tile];            //    512 B
  __shared__ float rescale[16];
  __shared__ float inv_denominator[16];
  __shared__ const char* s_src[Tile];
  __shared__ int8_t slot_ok[Tile];                          // Total SMEM = 44.5 KiB <= 48 KiB (2 CTAs/SM!)

  const int h_all = tid / Tile;  // 0..15
  const int n = tid % Tile;      // 0..15
  const int hg = h_all >> 3;     // 0 or 1
  const int h8 = h_all & 7;      // 0..7
  float maximum = -INFINITY;
  float total = 0.f;

  const half* query0 = p.q + static_cast<int64_t>(row) * p.q_row_stride +
                       static_cast<int64_t>(frag) * p.q_head_stride;
  const half* query1 = p.q + static_cast<int64_t>(row) * p.q_row_stride +
                       static_cast<int64_t>(8 + frag) * p.q_head_stride;
  const int32_t* lrow = p.logical + static_cast<int64_t>(row) * p.logical_stride;
  const int pv_col = (warp * 4 + quad) * 8;
  float values0[2][8] = {};
  float values1[2][8] = {};

#pragma unroll 1
  for (int start = 0; start < p.local_width; start += Tile) {
    // Compact logical layout: if first entry of tile is -1, all remaining are -1.
    if (__ldg(lrow + start * p.dcp_world + p.dcp_rank) < 0) break;

    // Resolve 16 KV cache pointers once per tile.
    if (tid < Tile) {
      const int lj = start + tid;
      const char* src = nullptr;
      int8_t ok = 0;
      if (lj < p.local_width) {
        const int gpos = __ldg(lrow + lj * p.dcp_world + p.dcp_rank);
        if (gpos >= 0) {
          ok = 1;
          const int pos = (p.dcp_world == 1) ? gpos : (gpos / p.dcp_world);
          const int blk_idx = pos / p.page;
          const int blk = __ldg(p.block_table + blk_idx);
          const int off = pos - blk_idx * p.page;
          src = p.cache + static_cast<int64_t>(blk) * p.cache_page_bytes +
                static_cast<int64_t>(off) * p.cache_row_bytes;
        }
      }
      s_src[tid] = src;
      slot_ok[tid] = ok;
    }
    __syncthreads();

    // Coalesced 4-key x 128-dim load + FP8 decode + in-register 4x4 PRMT transpose to v_t!
    // 16 tasks = 4 key-groups (jg=0..3) x 4 scale-chunks (cg=0..3) across 8 warps (2 tasks/warp).
#pragma unroll 1
    for (int task = warp; task < 16; task += 8) {
      const int jg = task >> 2;
      const int cg = task & 3;
      const int j0 = jg * 4;
      const int d_base = cg * 128 + lane * 4;
      const char* s0 = s_src[j0 + 0];
      const char* s1 = s_src[j0 + 1];
      const char* s2 = s_src[j0 + 2];
      const char* s3 = s_src[j0 + 3];
      uint2 h0, h1, h2, h3;
      if constexpr (IsFp8) {
        const uint32_t w0 = s0 ? __ldg(reinterpret_cast<const uint32_t*>(s0 + d_base)) : 0u;
        const uint32_t w1 = s1 ? __ldg(reinterpret_cast<const uint32_t*>(s1 + d_base)) : 0u;
        const uint32_t w2 = s2 ? __ldg(reinterpret_cast<const uint32_t*>(s2 + d_base)) : 0u;
        const uint32_t w3 = s3 ? __ldg(reinterpret_cast<const uint32_t*>(s3 + d_base)) : 0u;
        const float sc0 = s0 ? __ldg(reinterpret_cast<const float*>(s0 + kKvRank) + cg) : 0.f;
        const float sc1 = s1 ? __ldg(reinterpret_cast<const float*>(s1 + kKvRank) + cg) : 0.f;
        const float sc2 = s2 ? __ldg(reinterpret_cast<const float*>(s2 + kKvRank) + cg) : 0.f;
        const float sc3 = s3 ? __ldg(reinterpret_cast<const float*>(s3 + kKvRank) + cg) : 0.f;
        h0 = decode_legacy_fp8x4<true>(w0, sc0);
        h1 = decode_legacy_fp8x4<true>(w1, sc1);
        h2 = decode_legacy_fp8x4<true>(w2, sc2);
        h3 = decode_legacy_fp8x4<true>(w3, sc3);
        if (cg == 0) {
          reinterpret_cast<uint32_t*>(keys[j0 + 0] + kKvRank)[lane] =
              s0 ? __ldg(reinterpret_cast<const uint32_t*>(s0 + kKvRank + 16) + lane) : 0u;
          reinterpret_cast<uint32_t*>(keys[j0 + 1] + kKvRank)[lane] =
              s1 ? __ldg(reinterpret_cast<const uint32_t*>(s1 + kKvRank + 16) + lane) : 0u;
          reinterpret_cast<uint32_t*>(keys[j0 + 2] + kKvRank)[lane] =
              s2 ? __ldg(reinterpret_cast<const uint32_t*>(s2 + kKvRank + 16) + lane) : 0u;
          reinterpret_cast<uint32_t*>(keys[j0 + 3] + kKvRank)[lane] =
              s3 ? __ldg(reinterpret_cast<const uint32_t*>(s3 + kKvRank + 16) + lane) : 0u;
        }
      } else {
        h0 = s0 ? __ldg(reinterpret_cast<const uint2*>(s0 + d_base * 2)) : make_uint2(0, 0);
        h1 = s1 ? __ldg(reinterpret_cast<const uint2*>(s1 + d_base * 2)) : make_uint2(0, 0);
        h2 = s2 ? __ldg(reinterpret_cast<const uint2*>(s2 + d_base * 2)) : make_uint2(0, 0);
        h3 = s3 ? __ldg(reinterpret_cast<const uint2*>(s3 + d_base * 2)) : make_uint2(0, 0);
        if (cg == 0) {
          reinterpret_cast<uint32_t*>(keys[j0 + 0] + kKvRank)[lane] =
              s0 ? __ldg(reinterpret_cast<const uint32_t*>(s0 + 2 * kKvRank) + lane) : 0u;
          reinterpret_cast<uint32_t*>(keys[j0 + 1] + kKvRank)[lane] =
              s1 ? __ldg(reinterpret_cast<const uint32_t*>(s1 + 2 * kKvRank) + lane) : 0u;
          reinterpret_cast<uint32_t*>(keys[j0 + 2] + kKvRank)[lane] =
              s2 ? __ldg(reinterpret_cast<const uint32_t*>(s2 + 2 * kKvRank) + lane) : 0u;
          reinterpret_cast<uint32_t*>(keys[j0 + 3] + kKvRank)[lane] =
              s3 ? __ldg(reinterpret_cast<const uint32_t*>(s3 + 2 * kKvRank) + lane) : 0u;
        }
      }
      *reinterpret_cast<uint2*>(&keys[j0 + 0][d_base]) = h0;
      *reinterpret_cast<uint2*>(&keys[j0 + 1][d_base]) = h1;
      *reinterpret_cast<uint2*>(&keys[j0 + 2][d_base]) = h2;
      *reinterpret_cast<uint2*>(&keys[j0 + 3][d_base]) = h3;
      // Exact 4x4 half transpose via 8 single-cycle PRMT instructions (0 LDS, 0 shuffles!).
      v_t[jg][d_base + 0] = make_uint2(__byte_perm(h0.x, h1.x, 0x5410u), __byte_perm(h2.x, h3.x, 0x5410u));
      v_t[jg][d_base + 1] = make_uint2(__byte_perm(h0.x, h1.x, 0x7632u), __byte_perm(h2.x, h3.x, 0x7632u));
      v_t[jg][d_base + 2] = make_uint2(__byte_perm(h0.y, h1.y, 0x5410u), __byte_perm(h2.y, h3.y, 0x5410u));
      v_t[jg][d_base + 3] = make_uint2(__byte_perm(h0.y, h1.y, 0x7632u), __byte_perm(h2.y, h3.y, 0x7632u));
    }
    __syncthreads();

    const half* key = keys[(warp / 4) * 8 + frag];
    const int split_dim = (warp % 4 * 4 + quad) * 4;
    float dots0[8] = {};
    float dots1[8] = {};
    __syncwarp();
#pragma unroll 1
    for (int offset = 0; offset < kKvRank / 4; offset += 16) {
      const int d = offset + (warp % 4) * (kKvRank / 4) + quad * 4;
      const uint2 b = *reinterpret_cast<const uint2*>(key + d);
      const uint2 a0 = __ldg(reinterpret_cast<const uint2*>(query0 + d));
      const uint2 a1 = __ldg(reinterpret_cast<const uint2*>(query1 + d));
      HY4_F7_OUT_MMA(dots0, a0.x, a0.y, b.x, b.y);
      HY4_F7_OUT_MMA(dots1, a1.x, a1.y, b.x, b.y);
    }
    const int rope_dim = kKvRank + split_dim;
    const uint2 kr = *reinterpret_cast<const uint2*>(key + rope_dim);
    const uint2 qr0 = __ldg(reinterpret_cast<const uint2*>(query0 + rope_dim));
    const uint2 qr1 = __ldg(reinterpret_cast<const uint2*>(query1 + rope_dim));
    float rdot0[8] = {};
    float rdot1[8] = {};
    __syncwarp();
    HY4_F7_OUT_MMA(rdot0, qr0.x, qr0.y, kr.x, kr.y);
    HY4_F7_OUT_MMA(rdot1, qr1.x, qr1.y, kr.x, kr.y);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float ls0 = dots0[i] + __shfl_xor_sync(0xffffffffu, dots0[i], 4);
      float rs0 = rdot0[i] + __shfl_xor_sync(0xffffffffu, rdot0[i], 4);
      ls0 += __shfl_xor_sync(0xffffffffu, ls0, 8);
      rs0 += __shfl_xor_sync(0xffffffffu, rs0, 8);
      float ls1 = dots1[i] + __shfl_xor_sync(0xffffffffu, dots1[i], 4);
      float rs1 = rdot1[i] + __shfl_xor_sync(0xffffffffu, rdot1[i], 4);
      ls1 += __shfl_xor_sync(0xffffffffu, ls1, 8);
      rs1 += __shfl_xor_sync(0xffffffffu, rs1, 8);
      if (quad == 0) {
        const int hr = out_acc_row(i, lane);
        const int nc = (warp / 4) * 8 + out_acc_col(i, lane);
        scores[0][warp % 4][hr][nc] = ls0;
        rope_scores[0][warp % 4][hr][nc] = rs0;
        scores[1][warp % 4][hr][nc] = ls1;
        rope_scores[1][warp % 4][hr][nc] = rs1;
      }
    }
    __syncthreads();

    {
      const bool valid_n = (slot_ok[n] != 0);
      const float latent_sum = (scores[hg][0][h8][n] + scores[hg][1][h8][n]) +
                               (scores[hg][2][h8][n] + scores[hg][3][h8][n]);
      const float rope_sum = (rope_scores[hg][0][h8][n] + rope_scores[hg][1][h8][n]) +
                             (rope_scores[hg][2][h8][n] + rope_scores[hg][3][h8][n]);
      const float score = valid_n ? (latent_sum + rope_sum) * p.scale : -INFINITY;
      float tile_max = score;
      __syncwarp();
#pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset, Tile));
      }
      const float next_max = fmaxf(maximum, tile_max);
      const float alpha = (total > 0.f && isfinite(maximum) && isfinite(next_max))
                              ? prefill_exp(maximum - next_max)
                              : 0.f;
      const float prob = (valid_n && isfinite(next_max))
                             ? prefill_exp(score - next_max)
                             : 0.f;
      maximum = next_max;
      probs[h_all][n] = __float2half_rn(prob);
      float sum = prob;
      __syncwarp();
#pragma unroll
      for (int offset = Tile / 2; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset, Tile);
      }
      total = total * alpha + sum;
      if (n == 0) rescale[h_all] = alpha;
    }
    __syncthreads();

#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int r = out_acc_row(i, lane);
        values0[part][i] = __fmul_rn(values0[part][i], rescale[r]);
        values1[part][i] = __fmul_rn(values1[part][i], rescale[8 + r]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int jg = 0; jg < Tile / 4; ++jg) {
      const int j = jg * 4;
      const uint2 a0 = *reinterpret_cast<const uint2*>(&probs[frag][j]);
      const uint2 a1 = *reinterpret_cast<const uint2*>(&probs[8 + frag][j]);
#pragma unroll
      for (int part = 0; part < 2; ++part) {
        const int d = part * 256 + pv_col + frag;
        const uint2 b = v_t[jg][d];
        if constexpr (PromotePvStep) {
          float s0[8] = {};
          HY4_F7_OUT_MMA(s0, a0.x, a0.y, b.x, b.y);
#pragma unroll
          for (int i = 0; i < 8; ++i) values0[part][i] = __fadd_rn(values0[part][i], s0[i]);
          float s1[8] = {};
          HY4_F7_OUT_MMA(s1, a1.x, a1.y, b.x, b.y);
#pragma unroll
          for (int i = 0; i < 8; ++i) values1[part][i] = __fadd_rn(values1[part][i], s1[i]);
        } else {
          HY4_F7_OUT_MMA(values0[part], a0.x, a0.y, b.x, b.y);
          HY4_F7_OUT_MMA(values1[part], a1.x, a1.y, b.x, b.y);
        }
      }
    }
    __syncthreads();
  }

  if (n == 0) {
    const bool ok = (total > 0.f && isfinite(maximum));
    inv_denominator[h_all] = ok ? __frcp_rn(total) : 0.f;
    p.lse[static_cast<int64_t>(row) * 16 + h_all] = ok ? (maximum + __logf(total)) : -INFINITY;
  }
  __syncthreads();
#pragma unroll
  for (int part = 0; part < 2; ++part) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = out_acc_row(i, lane);
      const int col = part * 256 + pv_col + out_acc_col(i, lane);
      const int64_t idx0 = (static_cast<int64_t>(row) * 16 + r) * kKvRank + col;
      const int64_t idx1 = (static_cast<int64_t>(row) * 16 + 8 + r) * kKvRank + col;
      const float o0 = values0[part][i] * inv_denominator[r];
      const float o1 = values1[part][i] * inv_denominator[8 + r];
      if (p.out_f16) {
        p.out_f16[idx0] = __float2half_rn(o0);
        p.out_f16[idx1] = __float2half_rn(o1);
      } else {
        p.out_f32[idx0] = o0;
        p.out_f32[idx1] = o1;
      }
    }
  }
}

void paged_prefill_h16_dcp_sm70(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    const torch::Tensor& logical,
    torch::Tensor& out,
    torch::Tensor& lse,
    double scale,
    int64_t dcp_world,
    int64_t dcp_rank,
    int64_t mode) {
  const int rows = static_cast<int>(q.size(0));
  const int heads = static_cast<int>(q.size(1));
  const bool fp8 = cache.scalar_type() == at::kByte;
  const bool out_f16 = out.scalar_type() == at::kHalf;
  TORCH_CHECK(heads == 16 && q.is_cuda() && q.scalar_type() == at::kHalf &&
              q.size(2) == kKvADim && q.stride(2) == 1);
  TORCH_CHECK(fp8 ? cache.size(2) == 656 : (cache.scalar_type() == at::kHalf && cache.size(2) == kKvADim));
  TORCH_CHECK(cache.stride(2) == 1 && block_table.is_cuda() && block_table.dim() == 1 &&
              block_table.is_contiguous() && block_table.scalar_type() == at::kInt);
  TORCH_CHECK(logical.is_cuda() && logical.scalar_type() == at::kInt &&
              logical.dim() == 2 && logical.stride(1) == 1 && logical.size(0) == rows);
  TORCH_CHECK(out.is_cuda() && (out_f16 || out.scalar_type() == at::kFloat) &&
              out.is_contiguous() && out.sizes() == at::IntArrayRef({rows, 16, kKvRank}));
  TORCH_CHECK(lse.is_cuda() && lse.scalar_type() == at::kFloat &&
              lse.is_contiguous() && lse.sizes() == at::IntArrayRef({rows, 16}));
  TORCH_CHECK(dcp_world >= 1 && dcp_rank >= 0 && dcp_rank < dcp_world);
  TORCH_CHECK(mode == 0 || mode == 8, "paged_prefill_h16_dcp_sm70 supports mode 0 or 8");
  if (rows == 0) return;

  const c10::cuda::CUDAGuard guard(q.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const PagedPrefillH16DcpParams p{
      reinterpret_cast<const half*>(q.const_data_ptr<at::Half>()),
      static_cast<const char*>(cache.const_data_ptr()),
      block_table.const_data_ptr<int32_t>(),
      logical.const_data_ptr<int32_t>(),
      out_f16 ? reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>()) : nullptr,
      out_f16 ? nullptr : out.mutable_data_ptr<float>(),
      lse.mutable_data_ptr<float>(),
      q.stride(0), q.stride(1),
      cache.stride(0) * static_cast<int64_t>(cache.element_size()),
      cache.stride(1) * static_cast<int64_t>(cache.element_size()),
      logical.stride(0),
      static_cast<int>(cache.size(1)),
      static_cast<int>(logical.size(1) / dcp_world),
      static_cast<int>(dcp_world),
      static_cast<int>(dcp_rank),
      static_cast<float>(scale)};
  if (fp8) {
    if (mode == 8) {
      hy4_paged_prefill_h16_dcp<true, 8><<<rows, 256, 0, stream>>>(p);
    } else {
      hy4_paged_prefill_h16_dcp<true, 0><<<rows, 256, 0, stream>>>(p);
    }
  } else {
    if (mode == 8) {
      hy4_paged_prefill_h16_dcp<false, 8><<<rows, 256, 0, stream>>>(p);
    } else {
      hy4_paged_prefill_h16_dcp<false, 0><<<rows, 256, 0, stream>>>(p);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void paged_prefill_h16_dcp_sm70_meta(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    torch::Tensor&, torch::Tensor&, double, int64_t, int64_t, int64_t) {}


// =========================================================================
// Direct 2-GPU NVLink P2P IPC DCP=2 Decode & DFly2 Kernels (Zero NCCL!)
// =========================================================================

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

void dcp_p2p_zero_sm70(int64_t local_ptr) {
  TORCH_CHECK(local_ptr != 0, "dcp_p2p_zero_sm70: null pointer");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(
      reinterpret_cast<void*>(local_ptr), 0, hy4_dcp_p2p::kBufBytes, stream));
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void dcp_p2p_zero_sm70_meta(int64_t) {}

// Channel 0: Direct NVLink P2P AllGather of q [B, 8, 576] -> [B, 16, 576] FP16.
__global__ __launch_bounds__(128, 4) void dcp_p2p_allgather_q_kernel(
    const uint4* __restrict__ q,
    uint4* __restrict__ out,
    int B,
    int dcp_rank,
    void* local_base,
    void* peer_base) {
  constexpr int kHeadU4 = kKvADim / 8;  // 576 / 8 = 72 uint4s per head
  const int bid = blockIdx.x;           // 0 .. B*8 - 1
  const int b = bid >> 3;
  const int h = bid & 7;
  const int tid = threadIdx.x;

  auto* local_ctrl = hy4_dcp_p2p::ctrl_of(local_base);
  auto* peer_ctrl = hy4_dcp_p2p::ctrl_of(peer_base);
  const uint32_t gen = hy4_dcp_p2p::ld_acq_sys_u32(&local_ctrl->send_epoch[0]) + 1u;
  const uint32_t slot = gen & 1u;

  const uint4* src = q + static_cast<int64_t>(bid) * kHeadU4;
  uint4* peer_dst = hy4_dcp_p2p::ch0_slot(peer_base, slot) + static_cast<int64_t>(bid) * kHeadU4;
  uint4* out_own = out + static_cast<int64_t>(b * 16 + dcp_rank * 8 + h) * kHeadU4;
  uint4* out_peer = out + static_cast<int64_t>(b * 16 + (1 - dcp_rank) * 8 + h) * kHeadU4;

  if (tid < kHeadU4) {
    const uint4 v = __ldg(src + tid);
    out_own[tid] = v;
    peer_dst[tid] = v;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    if (atomicAdd(&local_ctrl->cta_done_send[0][slot], 1u) == gridDim.x - 1u) {
      local_ctrl->cta_done_send[0][slot] = 0u;
      __threadfence_system();
      hy4_dcp_p2p::st_rel_sys_u32(&peer_ctrl->ready_epoch[0][slot], gen);
    }
    while (hy4_dcp_p2p::ld_acq_sys_u32(&local_ctrl->ready_epoch[0][slot]) != gen) {
    }
  }
  __syncthreads();

  const uint4* local_recv =
      hy4_dcp_p2p::ch0_slot(local_base, slot) + static_cast<int64_t>(bid) * kHeadU4;
  if (tid < kHeadU4) {
    out_peer[tid] = ld_cg_u4(local_recv + tid);
  }
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&local_ctrl->cta_done_end[0][slot], 1u) == gridDim.x - 1u) {
      local_ctrl->cta_done_end[0][slot] = 0u;
      local_ctrl->send_epoch[0] = gen;
    }
  }
}

void dcp_p2p_allgather_q_sm70(
    const torch::Tensor& q,
    torch::Tensor& out,
    int64_t ptr0,
    int64_t ptr1,
    int64_t dcp_rank) {
  const int B = static_cast<int>(q.size(0));
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
              q.is_contiguous() && q.size(1) == 8 && q.size(2) == kKvADim &&
              B <= hy4_dcp_p2p::kMaxRows);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kHalf && out.dim() == 3 &&
              out.is_contiguous() && out.size(0) == B && out.size(1) == 16 &&
              out.size(2) == kKvADim);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  if (B == 0) return;
  void* local_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr0 : ptr1);
  void* peer_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr1 : ptr0);
  const at::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dcp_p2p_allgather_q_kernel<<<static_cast<unsigned>(B * 8), 128, 0, stream>>>(
      reinterpret_cast<const uint4*>(q.const_data_ptr<at::Half>()),
      reinterpret_cast<uint4*>(out.mutable_data_ptr<at::Half>()),
      B, static_cast<int>(dcp_rank), local_base, peer_base);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp_p2p_allgather_q_sm70_meta(
    const torch::Tensor&, torch::Tensor&, int64_t, int64_t, int64_t) {}

// Channel 2 Producer: Fused split-K merge -> FP16 latent + FP32 LSE -> own local + peer NVLink P2P push!
// Eliminates Triton _decode_merge + dcp_a2a_pack_fp16 + ncclDevKernel_SendRecv!
__global__ __launch_bounds__(64, 8) void dcp_merge_p2p_push_fp16_kernel(
    const float* __restrict__ state,  // [>=B, 16, ws_splits, 2]
    const float* __restrict__ acc,    // [>=B, 16, ws_splits, 512]
    const int32_t* __restrict__ counts,
    int B,
    int ws_splits,
    int max_splits,
    int dcp_rank,
    void* local_base,
    void* peer_base) {
  __shared__ volatile float weights[kMaxSplitsCap];
  __shared__ volatile float totals[kMaxSplitsCap];
  __shared__ volatile float s_inv_denom;
  __shared__ volatile float s_lse;

  const int tid = threadIdx.x;  // 0..63 (each handles 8 dims -> 64*8 = 512)
  const int b = blockIdx.x;
  const int h = blockIdx.y;     // 0..15
  const int total_ctas = B * 16;

  auto* local_ctrl = hy4_dcp_p2p::ctrl_of(local_base);
  auto* peer_ctrl = hy4_dcp_p2p::ctrl_of(peer_base);
  const uint32_t gen = hy4_dcp_p2p::ld_acq_sys_u32(&local_ctrl->send_epoch[2]) + 1u;
  const uint32_t slot = gen & 1u;

  const int length = __ldg(counts + b);
  const int ns = compute_num_splits(length, max_splits);
  const int64_t base_slot = static_cast<int64_t>(b * 16 + h) * ws_splits;

  if (tid < 32) {
    if (ns == 0) {
      if (tid == 0) {
        s_inv_denom = 0.0f;
        s_lse = -INFINITY;
      }
    } else {
      float val = (tid < ns) ? state[2 * (base_slot + tid)] : -INFINITY;
      float maximum = val;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, off));
      }
      maximum = __shfl_sync(0xffffffffu, maximum, 0);
      if (tid < ns) {
        weights[tid] = isfinite(maximum) && isfinite(val) ? expf(val - maximum) : 0.0f;
        totals[tid] = state[2 * (base_slot + tid) + 1];
      }
      __syncwarp();
      if (tid == 0) {
        float denom = 0.0f;
        for (int s = 0; s < ns; ++s) {
          denom = __fadd_rn(denom, __fmul_rn(totals[s], weights[s]));
        }
        const bool ok = (denom > 0.0f && isfinite(maximum));
        s_inv_denom = ok ? (1.0f / denom) : 0.0f;
        s_lse = ok ? (maximum + logf(denom)) : -INFINITY;
      }
    }
  }
  __syncthreads();

  const float inv_denom = s_inv_denom;
  const float lse_val = s_lse;
  const int owner_rank = h >> 3;
  const int lh = h & 7;
  constexpr int kRowHalfs = kKvRank + 8;  // 520 halves = 1040 B (16B aligned)
  const int64_t row_off = static_cast<int64_t>(b * 8 + lh) * kRowHalfs;
  half* dst_row = (owner_rank == dcp_rank)
                      ? (hy4_dcp_p2p::ch2_own(local_base) + row_off)
                      : (hy4_dcp_p2p::ch2_slot(peer_base, slot) + row_off);

  uint4 out4 = make_uint4(0, 0, 0, 0);
  if (ns > 0 && inv_denom > 0.0f) {
    float num[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int d0 = tid * 8;
    const float* a_base = acc + base_slot * kKvRank + d0;
    for (int s = 0; s < ns; ++s) {
      const float w = weights[s];
      const float4 f0 = *reinterpret_cast<const float4*>(a_base + s * kKvRank);
      const float4 f1 = *reinterpret_cast<const float4*>(a_base + s * kKvRank + 4);
      num[0] = __fadd_rn(num[0], __fmul_rn(f0.x, w));
      num[1] = __fadd_rn(num[1], __fmul_rn(f0.y, w));
      num[2] = __fadd_rn(num[2], __fmul_rn(f0.z, w));
      num[3] = __fadd_rn(num[3], __fmul_rn(f0.w, w));
      num[4] = __fadd_rn(num[4], __fmul_rn(f1.x, w));
      num[5] = __fadd_rn(num[5], __fmul_rn(f1.y, w));
      num[6] = __fadd_rn(num[6], __fmul_rn(f1.z, w));
      num[7] = __fadd_rn(num[7], __fmul_rn(f1.w, w));
    }
    half oh[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) oh[k] = __float2half_rn(num[k] * inv_denom);
    out4 = *reinterpret_cast<const uint4*>(oh);
  }
  reinterpret_cast<uint4*>(dst_row)[tid] = out4;
  if (tid == 0) {
    *reinterpret_cast<float*>(dst_row + kKvRank) = lse_val;
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    if (atomicAdd(&local_ctrl->cta_done_send[2][slot], 1u) == static_cast<uint32_t>(total_ctas - 1)) {
      local_ctrl->cta_done_send[2][slot] = 0u;
      local_ctrl->send_epoch[2] = gen;
      __threadfence_system();
      hy4_dcp_p2p::st_rel_sys_u32(&peer_ctrl->ready_epoch[2][slot], gen);
    }
  }
}

void dcp_merge_p2p_push_fp16_sm70(
    const torch::Tensor& state,
    const torch::Tensor& acc,
    const torch::Tensor& counts,
    int64_t max_splits,
    int64_t ptr0,
    int64_t ptr1,
    int64_t dcp_rank) {
  const int B = static_cast<int>(counts.size(0));
  const int ws_splits = static_cast<int>(acc.size(2));
  TORCH_CHECK(state.is_cuda() && state.scalar_type() == at::kFloat &&
              acc.is_cuda() && acc.scalar_type() == at::kFloat &&
              acc.size(1) == 16 && acc.size(3) == kKvRank &&
              counts.is_cuda() && counts.scalar_type() == at::kInt &&
              counts.is_contiguous() && B <= hy4_dcp_p2p::kMaxRows &&
              max_splits >= 1 && max_splits <= kMaxSplitsCap && max_splits <= ws_splits);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  if (B == 0) return;
  void* local_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr0 : ptr1);
  void* peer_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr1 : ptr0);
  const at::cuda::CUDAGuard guard(acc.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(B), 16u);
  dcp_merge_p2p_push_fp16_kernel<<<grid, 64, 0, stream>>>(
      state.const_data_ptr<float>(),
      acc.const_data_ptr<float>(),
      counts.const_data_ptr<int32_t>(),
      B, ws_splits, static_cast<int>(max_splits), static_cast<int>(dcp_rank),
      local_base, peer_base);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp_merge_p2p_push_fp16_sm70_meta(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    int64_t, int64_t, int64_t, int64_t) {}

// Channel 2 Consumer: wait for peer P2P, combine local_own + peer_recv + attn_sink ->
// either [H=8, B, 512] (OutHmd=true for fused W8 V-gate) or [B, 8, 512] (OutHmd=false).
template <bool OutHmd>
__global__ __launch_bounds__(64, 8) void dcp_p2p_combine_sink_fp16_kernel(
    const float* __restrict__ sink_f32,
    const half* __restrict__ sink_f16,
    half* __restrict__ out_fp16,
    int B,
    void* local_base) {
  const int tid = threadIdx.x;  // 0..63
  const int b = blockIdx.x;
  const int h = blockIdx.y;     // 0..7
  auto* local_ctrl = hy4_dcp_p2p::ctrl_of(local_base);
  const uint32_t gen = hy4_dcp_p2p::ld_acq_sys_u32(&local_ctrl->send_epoch[2]);
  const uint32_t slot = gen & 1u;

  if (tid == 0) {
    while (hy4_dcp_p2p::ld_acq_sys_u32(&local_ctrl->ready_epoch[2][slot]) != gen) {
    }
  }
  __syncthreads();

  constexpr int kRowHalfs = kKvRank + 8;
  const int64_t row_off = static_cast<int64_t>(b * 8 + h) * kRowHalfs;
  const half* p_own = hy4_dcp_p2p::ch2_own(local_base) + row_off;
  const half* p_peer = hy4_dcp_p2p::ch2_slot(local_base, slot) + row_off;

  const float sink = (sink_f32 != nullptr) ? __ldg(sink_f32 + h) : __half2float(__ldg(sink_f16 + h));
  const float l0 = sanitize_lse(__ldcg(reinterpret_cast<const float*>(p_own + kKvRank)));
  const float l1 = sanitize_lse(__ldcg(reinterpret_cast<const float*>(p_peer + kKvRank)));
  const float m = fmaxf(sink, fmaxf(l0, l1));

  half* dst = OutHmd
                  ? (out_fp16 + (static_cast<int64_t>(h) * B + b) * kKvRank)
                  : (out_fp16 + (static_cast<int64_t>(b) * 8 + h) * kKvRank);

  if (!isfinite(m)) {
    reinterpret_cast<uint4*>(dst)[tid] = make_uint4(0, 0, 0, 0);
    return;
  }
  float denom = expf(sink - m);
  if (isfinite(l0)) denom += expf(l0 - m);
  if (isfinite(l1)) denom += expf(l1 - m);
  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  const float s0 = isfinite(l0) ? (expf(l0 - m) * inv_denom) : 0.0f;
  const float s1 = isfinite(l1) ? (expf(l1 - m) * inv_denom) : 0.0f;

  const uint4 v0 = ld_cg_u4(reinterpret_cast<const uint4*>(p_own) + tid);
  const uint4 v1 = ld_cg_u4(reinterpret_cast<const uint4*>(p_peer) + tid);
  const half* h0 = reinterpret_cast<const half*>(&v0);
  const half* h1 = reinterpret_cast<const half*>(&v1);
  half oh[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    oh[k] = __float2half_rn(__half2float(h0[k]) * s0 + __half2float(h1[k]) * s1);
  }
  reinterpret_cast<uint4*>(dst)[tid] = *reinterpret_cast<const uint4*>(oh);
}

void dcp_p2p_combine_v_gate_w8_sm70(
    const torch::Tensor& sinks,
    const torch::Tensor& w_uv,
    const torch::Tensor& gate_sig,
    torch::Tensor& o_latent_scratch,
    torch::Tensor& out,
    int64_t ptr0,
    int64_t ptr1,
    int64_t dcp_rank) {
  const int B = static_cast<int>(out.size(0));
  TORCH_CHECK(B >= 1 && B <= 24 && out.size(1) == 8 && out.size(2) == kVHead &&
              out.is_cuda() && out.scalar_type() == at::kHalf && out.is_contiguous());
  TORCH_CHECK(w_uv.is_cuda() && w_uv.scalar_type() == at::kByte && w_uv.is_contiguous() &&
              w_uv.dim() == 3 && w_uv.size(0) == 8);
  TORCH_CHECK(gate_sig.is_cuda() && gate_sig.scalar_type() == at::kHalf && gate_sig.is_contiguous());
  TORCH_CHECK(o_latent_scratch.is_cuda() && o_latent_scratch.scalar_type() == at::kHalf &&
              o_latent_scratch.is_contiguous() &&
              o_latent_scratch.numel() >= static_cast<int64_t>(8) * B * kKvRank);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  void* local_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr0 : ptr1);
  auto sink_c = sinks.contiguous();
  const float* s_f32 = (sink_c.dtype() == torch::kFloat) ? sink_c.data_ptr<float>() : nullptr;
  const half* s_f16 = (sink_c.dtype() == torch::kHalf) ? reinterpret_cast<const half*>(sink_c.data_ptr<at::Half>()) : nullptr;
  const at::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  dim3 grid_c(static_cast<unsigned>(B), 8u);
  dcp_p2p_combine_sink_fp16_kernel<true><<<grid_c, 64, 0, stream>>>(
      s_f32, s_f16,
      reinterpret_cast<half*>(o_latent_scratch.mutable_data_ptr<at::Half>()),
      B, local_base);

  MergeVGateParams p{};
  p.m = B;
  p.heads = 8;
  p.uv8 = w_uv.const_data_ptr<uint8_t>();
  p.gate_sig = reinterpret_cast<const half*>(gate_sig.const_data_ptr<at::Half>());
  p.o_latent = reinterpret_cast<half*>(o_latent_scratch.mutable_data_ptr<at::Half>());
  p.out = reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>());
  const dim3 vg_grid(kVHead / kNarrowMergeCols, 8u);
  if (B <= 8) {
    hy4_attn_v_gate_w8_narrow_kernel<1><<<vg_grid, kNarrowMergeThreads, 0, stream>>>(p);
  } else if (B <= 16) {
    hy4_attn_v_gate_w8_narrow_kernel<2><<<vg_grid, kNarrowMergeThreads, 0, stream>>>(p);
  } else {
    hy4_attn_v_gate_w8_narrow_kernel<3><<<vg_grid, kNarrowMergeThreads, 0, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp_p2p_combine_v_gate_w8_sm70_meta(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    torch::Tensor&, torch::Tensor&, int64_t, int64_t, int64_t) {}

void dcp_p2p_combine_sink_fp16_sm70(
    const torch::Tensor& sinks,
    torch::Tensor& out,
    int64_t ptr0,
    int64_t ptr1,
    int64_t dcp_rank) {
  const int B = static_cast<int>(out.size(0));
  TORCH_CHECK(B <= hy4_dcp_p2p::kMaxRows && out.is_cuda() && out.scalar_type() == at::kHalf &&
              out.dim() == 3 && out.is_contiguous() && out.size(1) == 8 && out.size(2) == kKvRank);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  if (B == 0) return;
  void* local_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr0 : ptr1);
  auto sink_c = sinks.contiguous();
  const float* s_f32 = (sink_c.dtype() == torch::kFloat) ? sink_c.data_ptr<float>() : nullptr;
  const half* s_f16 = (sink_c.dtype() == torch::kHalf) ? reinterpret_cast<const half*>(sink_c.data_ptr<at::Half>()) : nullptr;
  const at::cuda::CUDAGuard guard(out.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid_c(static_cast<unsigned>(B), 8u);
  dcp_p2p_combine_sink_fp16_kernel<false><<<grid_c, 64, 0, stream>>>(
      s_f32, s_f16,
      reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>()),
      B, local_base);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dcp_p2p_combine_sink_fp16_sm70_meta(
    const torch::Tensor&, torch::Tensor&, int64_t, int64_t, int64_t) {}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hy4_f7_attn, m) {
  m.def(
      "paged_prefill_sm70(Tensor q, Tensor cache, Tensor slots, Tensor counts, "
      "Tensor? sinks, Tensor(a!) out, Tensor(b!)? lse, float scale, int mode=0) -> ()");
  m.def(
      "swa_prefill_h16_sm70(Tensor q, Tensor cache, Tensor block_table, "
      "Tensor sinks, Tensor(a!) out, int prefix, int window, float scale, int mode=8) -> ()");
  m.def(
      "swa_prefill_gemm_sm70(Tensor q, Tensor cache, Tensor block_table, "
      "Tensor? sinks, Tensor(a!) out, int prefix, int window, float scale) -> ()");
  m.def(
      "dsa_prefill_union_sm70(Tensor q, Tensor cache, Tensor block_table, "
      "Tensor logical, Tensor? sinks, Tensor(a!) out, int seq_len, float scale, "
      "int bq_tile=64, int max_u=6144, int fallback_mode=8, "
      "Tensor(b!)? lse=None, int dcp_world=1, int dcp_rank=0) -> (int, int, int)");
  m.def("dsa_map_slots_sm70(Tensor logical, Tensor block_table, Tensor(a!) phys_slots, Tensor(b!) counts, int page) -> ()");
  m.def("bmm_q_rope_sm70(Tensor q_nope, Tensor w_uk, Tensor q_pe, Tensor k_pe, Tensor cos, Tensor sin) -> (Tensor, Tensor)");
  m.def("rope_tail_sm70(Tensor x, Tensor cos, Tensor sin, int rope_dim) -> Tensor");
  m.def("dcp_a2a_pack_sm70(Tensor latent, Tensor lse, Tensor(a!) send_buf) -> ()");
  m.def("dcp_a2a_combine_sink_sm70(Tensor recv_buf, Tensor attn_sink) -> Tensor");
  m.def("dcp_a2a_pack_fp16_sm70(Tensor latent, Tensor lse, Tensor(a!) send_buf) -> ()");
  m.def("dcp_a2a_combine_sink_fp16_sm70(Tensor recv_buf, Tensor attn_sink) -> Tensor");
  m.def("dcp_p2p_zero_sm70(int local_ptr) -> ()", &dcp_p2p_zero_sm70);
  m.def("dcp_p2p_allgather_q_sm70(Tensor q, Tensor(a!) out, int ptr0, int ptr1, int dcp_rank) -> ()");
  m.def("dcp_merge_p2p_push_fp16_sm70(Tensor state, Tensor acc, Tensor counts, int max_splits, int ptr0, int ptr1, int dcp_rank) -> ()");
  m.def("dcp_p2p_combine_v_gate_w8_sm70(Tensor sinks, Tensor w_uv, Tensor gate_sig, Tensor(a!) o_latent_scratch, Tensor(b!) out, int ptr0, int ptr1, int dcp_rank) -> ()");
  m.def("dcp_p2p_combine_sink_fp16_sm70(Tensor sinks, Tensor(a!) out, int ptr0, int ptr1, int dcp_rank) -> ()");
  m.def("paged_prefill_h16_dcp_sm70(Tensor q, Tensor cache, Tensor block_table, Tensor logical, Tensor(a!) out, Tensor(b!) lse, float scale, int dcp_world=2, int dcp_rank=0, int mode=8) -> ()");
  m.def(
      "attn_splitk_sm70("
      "Tensor q, Tensor kv_cache, Tensor? draft_kv, Tensor indices, Tensor counts,"
      "Tensor(a!) state, Tensor(b!) acc, float scale, int max_splits, int query_width, bool short_splits=False, bool prmt_fp8=False, bool swa_tensor=False) -> ()");
  m.def(
      "attn_merge_v_gate_sm70("
      "Tensor state, Tensor acc, Tensor counts, Tensor sinks, Tensor w_uv, Tensor gate_sig,"
      "Tensor(a!) o_latent_scratch, Tensor(b!) out, int max_splits, bool short_splits=False, bool narrow_w8=False) -> ()");
  m.def("transpose_sigmoid_mul_sm70(Tensor x, Tensor gate) -> Tensor");
}

TORCH_LIBRARY_IMPL(hy4_f7_attn, CUDA, m) {
  m.impl("paged_prefill_sm70", &paged_prefill_sm70);
  m.impl("swa_prefill_h16_sm70", &swa_prefill_h16_sm70);
  m.impl("swa_prefill_gemm_sm70", &swa_prefill_gemm_sm70);
  m.impl("dsa_prefill_union_sm70", &dsa_prefill_union_sm70);
  m.impl("transpose_sigmoid_mul_sm70", &transpose_sigmoid_mul_sm70);
  m.impl("dsa_map_slots_sm70", &dsa_map_slots_sm70);
  m.impl("bmm_q_rope_sm70", &bmm_q_rope_sm70);
  m.impl("rope_tail_sm70", &rope_tail_sm70);
  m.impl("dcp_a2a_pack_sm70", &dcp_a2a_pack_sm70);
  m.impl("dcp_a2a_combine_sink_sm70", &dcp_a2a_combine_sink_sm70);
  m.impl("dcp_a2a_pack_fp16_sm70", &dcp_a2a_pack_fp16_sm70);
  m.impl("dcp_a2a_combine_sink_fp16_sm70", &dcp_a2a_combine_sink_fp16_sm70);
  m.impl("dcp_p2p_allgather_q_sm70", &dcp_p2p_allgather_q_sm70);
  m.impl("dcp_merge_p2p_push_fp16_sm70", &dcp_merge_p2p_push_fp16_sm70);
  m.impl("dcp_p2p_combine_v_gate_w8_sm70", &dcp_p2p_combine_v_gate_w8_sm70);
  m.impl("dcp_p2p_combine_sink_fp16_sm70", &dcp_p2p_combine_sink_fp16_sm70);
  m.impl("paged_prefill_h16_dcp_sm70", &paged_prefill_h16_dcp_sm70);
  m.impl("attn_splitk_sm70", &attn_splitk_sm70);
  m.impl("attn_merge_v_gate_sm70", &attn_merge_v_gate_sm70);
}

TORCH_LIBRARY_IMPL(hy4_f7_attn, Meta, m) {
  m.impl("paged_prefill_sm70", &paged_prefill_sm70_meta);
  m.impl("swa_prefill_h16_sm70", &swa_prefill_h16_sm70_meta);
  m.impl("swa_prefill_gemm_sm70", &swa_prefill_gemm_sm70_meta);
  m.impl("dsa_prefill_union_sm70", &dsa_prefill_union_sm70_meta);
  m.impl("transpose_sigmoid_mul_sm70", &transpose_sigmoid_mul_sm70_meta);
  m.impl("dsa_map_slots_sm70", &dsa_map_slots_sm70_meta);
  m.impl("bmm_q_rope_sm70", &bmm_q_rope_sm70_meta);
  m.impl("rope_tail_sm70", &rope_tail_sm70_meta);
  m.impl("dcp_a2a_pack_sm70", &dcp_a2a_pack_sm70_meta);
  m.impl("dcp_a2a_combine_sink_sm70", &dcp_a2a_combine_sink_sm70_meta);
  m.impl("dcp_a2a_pack_fp16_sm70", &dcp_a2a_pack_fp16_sm70_meta);
  m.impl("dcp_a2a_combine_sink_fp16_sm70", &dcp_a2a_combine_sink_fp16_sm70_meta);
  m.impl("dcp_p2p_allgather_q_sm70", &dcp_p2p_allgather_q_sm70_meta);
  m.impl("dcp_merge_p2p_push_fp16_sm70", &dcp_merge_p2p_push_fp16_sm70_meta);
  m.impl("dcp_p2p_combine_v_gate_w8_sm70", &dcp_p2p_combine_v_gate_w8_sm70_meta);
  m.impl("dcp_p2p_combine_sink_fp16_sm70", &dcp_p2p_combine_sink_fp16_sm70_meta);
  m.impl("paged_prefill_h16_dcp_sm70", &paged_prefill_h16_dcp_sm70_meta);
  m.impl("attn_splitk_sm70", &attn_splitk_sm70_meta);
  m.impl("attn_merge_v_gate_sm70", &attn_merge_v_gate_sm70_meta);
}
