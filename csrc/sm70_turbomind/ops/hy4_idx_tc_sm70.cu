// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// IDXDEC (HY4_IDX_TC): SM70 IndexPool decode scoring and history selection.
//   idx_tc_scores: logits[row, g] = sum_h w[row, h] * relu(q[row, h] . key[g])
//     with m8n8k4 HMMA (FP16 inputs, FP32 accumulate). One thread owns one
//     FP16 key row (256 B in registers), so each CTA streams 128 keys once and
//     reuses them for every query row of a verify request (query_width rows).
//   idx_tc_select: per-row radix select of the top `history` live logits,
//     written as ascending group IDs (stream compaction keeps index order, so
//     no sort is needed). Ties at the threshold take the lowest group IDs.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>
#include <torch/library.h>
#include "hy4_dcp_p2p_sm70.cuh"

#include <cstdint>

namespace {

constexpr int kHeads = 16;
constexpr int kDim = 128;
constexpr int kQPitch = kDim + 8;  // halves; 16-byte skew keeps LDS.128 conflict-free
constexpr int kScoreThreads = 128;
constexpr int kGroupsPerCta = 128;
constexpr int kMaxWidth = 8;
constexpr int kSelectThreads = 1024;
constexpr int kSelectBatch = 8;

#define IDX_TC_MMA(C, A0, A1, B0, B1)                                \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};"                                  \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ int acc_row(int i, int lane) {
  return (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
}
__device__ __forceinline__ int acc_col(int i, int lane) {
  return (i & 1) | (lane & 2) | (i & 4);
}

template <typename SlotT>
__device__ __forceinline__ int live_groups(const int* lengths, const SlotT* slots, int row,
                                           int ratio, int group_topk, int world, int rank) {
  const int length = lengths[row];
  const bool active = slots[row] >= 0 && length > group_topk * ratio;
  int upper = active ? (length - 1) / ratio : 0;
  if (world > 1) upper = (upper + world - 1 - rank) / world;
  return upper;
}

struct ScoreParams {
  const half* q;
  const float* w;
  const half* pool;
  const int* table;
  const int* lengths;
  const void* slots;
  float* logits;
  int64_t stride_qt, stride_qh, stride_pool_p, stride_pool_g, stride_table, stride_logits;
  int groups, ratio, group_topk, page, pages_per_block, world, rank, width;
  bool fill;
};

template <typename SlotT>
__global__ __launch_bounds__(kScoreThreads, 4) void idx_tc_scores_kernel(ScoreParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  half* qs = reinterpret_cast<half*>(smem_raw);  // [width][16][kQPitch]
  __shared__ float ws[kMaxWidth][kHeads];
  __shared__ int uppers[kMaxWidth];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int width = p.width;
  const int request = blockIdx.x;
  const int row0 = request * width;
  const int start = blockIdx.y * kGroupsPerCta;
  const SlotT* slots = static_cast<const SlotT*>(p.slots);

  if (tid < width) {
    uppers[tid] = live_groups(p.lengths, slots, row0 + tid, p.ratio, p.group_topk, p.world, p.rank);
  }
  __syncthreads();
  int max_upper = 0;
  for (int r = 0; r < width; ++r) max_upper = max(max_upper, uppers[r]);

  if (start >= max_upper) {
    if (p.fill && (p.world == 1 || start < max_upper)) {
      for (int i = tid; i < width * kGroupsPerCta; i += kScoreThreads) {
        const int r = i / kGroupsPerCta;
        const int g = start + i % kGroupsPerCta;
        if (g < p.groups) p.logits[(row0 + r) * p.stride_logits + g] = -INFINITY;
      }
    }
    return;
  }

  // Stage Q (width x 16 x 128 FP16) and head weights.
  for (int i = tid; i < width * kHeads * (kDim / 8); i += kScoreThreads) {
    const int r = i / (kHeads * (kDim / 8));
    const int h = (i / (kDim / 8)) % kHeads;
    const int c = i % (kDim / 8);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
        p.q + (row0 + r) * p.stride_qt + h * p.stride_qh + c * 8));
    *reinterpret_cast<uint4*>(qs + (r * kHeads + h) * kQPitch + c * 8) = v;
  }
  for (int i = tid; i < width * kHeads; i += kScoreThreads) {
    ws[i / kHeads][i % kHeads] = p.w[(row0 + i / kHeads) * kHeads + i % kHeads];
  }

  // One key row per thread: B-fragment column = (lane & 3) + 4 * (lane >= 16).
  const int quad = (lane >> 2) & 3;
  const int frag = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = start + warp * 32 + quad * 8;
  const int g = tile + frag;
  uint4 k[kDim / 8];
  if (g < max_upper) {
    const int logical = g / p.page;
    const int64_t page =
        static_cast<int64_t>(p.table[request * p.stride_table + logical / p.pages_per_block]) *
            p.pages_per_block +
        logical % p.pages_per_block;
    const uint4* src = reinterpret_cast<const uint4*>(
        p.pool + page * p.stride_pool_p + (g % p.page) * p.stride_pool_g);
#pragma unroll
    for (int j = 0; j < kDim / 8; ++j) k[j] = __ldg(src + j);
  } else {
#pragma unroll
    for (int j = 0; j < kDim / 8; ++j) k[j] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  __syncwarp();

#pragma unroll 1
  for (int r = 0; r < width; ++r) {
    float acc[2][8];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[mt][i] = 0.f;
    const half* qrow = qs + r * kHeads * kQPitch + frag * kQPitch;
#pragma unroll
    for (int j = 0; j < kDim / 8; ++j) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const uint4 a = *reinterpret_cast<const uint4*>(qrow + mt * 8 * kQPitch + j * 8);
        IDX_TC_MMA(acc[mt], a.x, a.y, k[j].x, k[j].y);
        IDX_TC_MMA(acc[mt], a.z, a.w, k[j].z, k[j].w);
      }
    }
    // Weighted ReLU head sum. Column c of the quad's 8x8 tile is spread over
    // rows (i & 2), lane bit 0 and lane bit 4 for each 8-head tile.
    float part[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int i = (c & 1) | ((c & 2) << 1);
      float s = 0.f;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        s += fmaxf(acc[mt][i], 0.f) * ws[r][mt * 8 + acc_row(i, lane)];
        s += fmaxf(acc[mt][i | 2], 0.f) * ws[r][mt * 8 + acc_row(i | 2, lane)];
      }
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      s += __shfl_xor_sync(0xffffffffu, s, 16);
      part[c] = s;
    }
    if ((lane & 17) == 0) {
      const int upper = uppers[r];
      float* out = p.logits + (row0 + r) * p.stride_logits;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int i = (c & 1) | ((c & 2) << 1);
        const int gg = tile + acc_col(i, lane);
        if (gg < p.groups && (p.fill || gg < upper)) out[gg] = gg < upper ? part[c] : -INFINITY;
      }
    }
  }
}

__device__ __forceinline__ uint32_t order_key(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct SelectParams {
  const float* logits;
  const int* lengths;
  const void* slots;
  int64_t* out;
  int64_t stride_logits, stride_out;
  int ratio, group_topk, history, world, rank;
};

// Block-wide exclusive scan of one int per thread (1024 threads).
__device__ __forceinline__ int block_exclusive_scan(int v, int* warp_sums) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int t = warp_sums[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, t, o);
      if (lane >= o) t += y;
    }
    warp_sums[lane] = t;
  }
  __syncthreads();
  const int before = (warp ? warp_sums[warp - 1] : 0) + x - v;
  __syncthreads();
  return before;
}

template <typename SlotT>
__global__ __launch_bounds__(kSelectThreads, 1) void idx_tc_select_kernel(SelectParams p) {
  __shared__ int hist[256];
  __shared__ int warp_sums[32];
  __shared__ int found_bin, found_above;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int row = blockIdx.x;
  const int k = p.history;
  const SlotT* slots = static_cast<const SlotT*>(p.slots);
  const int upper = live_groups(p.lengths, slots, row, p.ratio, p.group_topk, p.world, p.rank);
  int64_t* out = p.out + row * p.stride_out;
  if (upper <= k) {
    // Inactive rows: decode_slots ignores the selection. Keep it defined.
    for (int i = tid; i < k; i += kSelectThreads) out[i] = i < upper ? i : 0;
    return;
  }
  const float* v = p.logits + row * p.stride_logits;

  uint32_t desired = 0, mask = 0;
  int remaining = k;
#pragma unroll 1
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
    // Batch the loads for memory-level parallelism, then aggregate equal bins
    // across the warp: scores share a few exponents, so plain atomics serialize.
#pragma unroll 1
    for (int base = 0; base < upper; base += kSelectThreads * kSelectBatch) {
      uint32_t keys[kSelectBatch];
#pragma unroll
      for (int u = 0; u < kSelectBatch; ++u) {
        const int i = base + u * kSelectThreads + tid;
        keys[u] = i < upper ? order_key(__ldg(v + i)) : 0u;
      }
#pragma unroll
      for (int u = 0; u < kSelectBatch; ++u) {
        const int i = base + u * kSelectThreads + tid;
        const bool hit = i < upper && (keys[u] & mask) == desired;
        const int bin = hit ? static_cast<int>((keys[u] >> shift) & 255u) : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, bin);
        if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
      }
    }
    __syncthreads();
    if (tid < 32) {
      // Lane L owns bins [8L, 8L + 8); count from the top bin down.
      int counts[8];
      int total = 0;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        counts[b] = hist[tid * 8 + b];
        total += counts[b];
      }
      int suffix = total;  // inclusive sum over lanes >= tid
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(0xffffffffu, suffix, o);
        if (tid + o < 32) suffix += y;
      }
      int above = suffix - total;
#pragma unroll
      for (int b = 7; b >= 0; --b) {
        if (above < remaining && above + counts[b] >= remaining) {
          found_bin = tid * 8 + b;
          found_above = above;
        }
        above += counts[b];
      }
    }
    __syncthreads();
    desired |= static_cast<uint32_t>(found_bin) << shift;
    mask |= 255u << shift;
    remaining -= found_above;
    __syncthreads();
  }

  // `desired` is the k-th largest key; take `remaining` of its ties.
  // Contiguous per-thread chunks (multiples of 4, so float4 loads stay aligned)
  // keep the output in index order with one block scan per counter.
  const int chunk = ((upper + kSelectThreads - 1) / kSelectThreads + 3) & ~3;
  const int begin = min(tid * chunk, upper);
  const int end = min(begin + chunk, upper);
  int gt = 0, eq = 0;
#pragma unroll 4
  for (int i = begin; i < end; i += 4) {
    const float4 x = __ldg(reinterpret_cast<const float4*>(v + i));
    const float xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t key = order_key(xs[u]);
      const bool live = i + u < end;
      gt += live && key > desired;
      eq += live && key == desired;
    }
  }
  const int gt_before = block_exclusive_scan(gt, warp_sums);
  int eq_seen = block_exclusive_scan(eq, warp_sums);
  int pos = gt_before + min(eq_seen, remaining);
  if (gt == 0 && (eq == 0 || eq_seen >= remaining)) return;
  for (int i = begin; i < end; i += 4) {
    const float4 x = __ldg(reinterpret_cast<const float4*>(v + i));
    const float xs[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const uint32_t key = order_key(xs[u]);
      if (i + u >= end) break;
      if (key > desired) {
        out[pos++] = i + u;
      } else if (key == desired) {
        if (eq_seen < remaining) out[pos++] = i + u;
        ++eq_seen;
      }
    }
  }
}

void check_rows(const at::Tensor& lengths, const at::Tensor& slots, int64_t rows) {
  // Graph-padded rows may lie past the live metadata, as in the Triton path;
  // padded rows read negative slots and never touch the pool.
  (void)rows;
  TORCH_CHECK(lengths.is_cuda() && lengths.scalar_type() == at::kInt);
  TORCH_CHECK(slots.is_cuda() &&
              (slots.scalar_type() == at::kLong || slots.scalar_type() == at::kInt));
}

void idx_tc_scores(const at::Tensor& q, const at::Tensor& w, const at::Tensor& pool,
                   const at::Tensor& table, at::Tensor& logits, const at::Tensor& lengths,
                   const at::Tensor& slots, int64_t ratio, int64_t group_topk,
                   int64_t pages_per_block, int64_t world, int64_t rank, int64_t width,
                   bool fill) {
  const int64_t rows = q.size(0);
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
              q.size(1) == kHeads && q.size(2) == kDim && q.stride(2) == 1 &&
              q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
  TORCH_CHECK(w.scalar_type() == at::kFloat && w.is_contiguous() && w.size(0) == rows &&
              w.size(1) == kHeads);
  TORCH_CHECK(pool.scalar_type() == at::kHalf && pool.dim() == 3 && pool.size(2) == kDim &&
              pool.stride(2) == 1 && pool.stride(1) % 8 == 0 && pool.stride(0) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(pool.data_ptr()) % 16 == 0);
  TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.stride(1) == 1);
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.dim() == 2 && logits.stride(1) == 1 &&
              logits.size(0) >= rows);
  TORCH_CHECK(width >= 1 && width <= kMaxWidth && rows % width == 0);
  check_rows(lengths, slots, rows);
  if (rows == 0) return;

  ScoreParams p{};
  p.q = reinterpret_cast<const half*>(q.const_data_ptr<at::Half>());
  p.w = w.const_data_ptr<float>();
  p.pool = reinterpret_cast<const half*>(pool.const_data_ptr<at::Half>());
  p.table = table.const_data_ptr<int>();
  p.lengths = lengths.const_data_ptr<int>();
  p.slots = slots.const_data_ptr();
  p.logits = logits.mutable_data_ptr<float>();
  p.stride_qt = q.stride(0);
  p.stride_qh = q.stride(1);
  p.stride_pool_p = pool.stride(0);
  p.stride_pool_g = pool.stride(1);
  p.stride_table = table.stride(0);
  p.stride_logits = logits.stride(0);
  p.groups = static_cast<int>(logits.size(1));
  p.ratio = static_cast<int>(ratio);
  p.group_topk = static_cast<int>(group_topk);
  p.page = static_cast<int>(pool.size(1));
  p.pages_per_block = static_cast<int>(pages_per_block);
  p.world = static_cast<int>(world);
  p.rank = static_cast<int>(rank);
  p.width = static_cast<int>(width);
  p.fill = fill;

  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid(static_cast<unsigned>(rows / width),
                  static_cast<unsigned>((p.groups + kGroupsPerCta - 1) / kGroupsPerCta));
  const size_t smem = static_cast<size_t>(width) * kHeads * kQPitch * sizeof(half);
  if (slots.scalar_type() == at::kLong) {
    idx_tc_scores_kernel<int64_t><<<grid, kScoreThreads, smem, stream>>>(p);
  } else {
    idx_tc_scores_kernel<int32_t><<<grid, kScoreThreads, smem, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void idx_tc_select(const at::Tensor& logits, const at::Tensor& lengths, const at::Tensor& slots,
                   at::Tensor& out, int64_t ratio, int64_t group_topk, int64_t world,
                   int64_t rank) {
  const int64_t rows = out.size(0);
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2 &&
              logits.stride(1) == 1 && logits.size(0) >= rows);
  TORCH_CHECK(out.scalar_type() == at::kLong && out.dim() == 2 && out.stride(1) == 1);
  TORCH_CHECK(logits.stride(0) % 4 == 0 && reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0);
  check_rows(lengths, slots, rows);
  if (rows == 0) return;
  SelectParams p{};
  p.logits = logits.const_data_ptr<float>();
  p.lengths = lengths.const_data_ptr<int>();
  p.slots = slots.const_data_ptr();
  p.out = out.mutable_data_ptr<int64_t>();
  p.stride_logits = logits.stride(0);
  p.stride_out = out.stride(0);
  p.ratio = static_cast<int>(ratio);
  p.group_topk = static_cast<int>(group_topk);
  p.history = static_cast<int>(out.size(1));
  p.world = static_cast<int>(world);
  p.rank = static_cast<int>(rank);
  const c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (slots.scalar_type() == at::kLong) {
    idx_tc_select_kernel<int64_t><<<rows, kSelectThreads, 0, stream>>>(p);
  } else {
    idx_tc_select_kernel<int32_t><<<rows, kSelectThreads, 0, stream>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


__global__ void idx_tc_expand_groups_kernel(
    const int64_t* __restrict__ selected,
    int64_t sel_stride,
    const int64_t* __restrict__ positions,
    int32_t* __restrict__ out,
    int64_t out_stride,
    int history,
    int ratio) {
  const int row = blockIdx.x;
  const int64_t* sel_row = selected + static_cast<int64_t>(row) * sel_stride;
  int32_t* out_row = out + static_cast<int64_t>(row) * out_stride;
  const int64_t pos = positions[row];

  for (int g = threadIdx.x; g <= history; g += blockDim.x) {
    if (g < history) {
      const int32_t base = static_cast<int32_t>(sel_row[g]) * ratio;
      if (ratio == 4) {
        *reinterpret_cast<int4*>(out_row + g * 4) =
            make_int4(base, base + 1, base + 2, base + 3);
      } else {
        for (int r = 0; r < ratio; ++r) {
          out_row[g * ratio + r] = base + r;
        }
      }
    } else {
      const int64_t base = (pos / ratio) * ratio;
      for (int r = 0; r < ratio; ++r) {
        const int64_t t = base + r;
        out_row[history * ratio + r] = (t <= pos) ? static_cast<int32_t>(t) : -1;
      }
    }
  }
}

void idx_tc_expand_groups(const at::Tensor& selected, const at::Tensor& positions,
                          at::Tensor& out, int64_t ratio) {
  const int64_t rows = selected.size(0);
  const int64_t history = selected.size(1);
  TORCH_CHECK(selected.is_cuda() && selected.scalar_type() == at::kLong &&
              selected.dim() == 2 && selected.stride(1) == 1);
  TORCH_CHECK(positions.is_cuda() && positions.scalar_type() == at::kLong &&
              positions.dim() == 1 && positions.size(0) == rows);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kInt &&
              out.dim() == 2 && out.stride(1) == 1 &&
              out.size(0) == rows && out.size(1) == (history + 1) * ratio);
  if (rows == 0) return;
  auto pos_c = positions.contiguous();
  const c10::cuda::CUDAGuard guard(selected.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  idx_tc_expand_groups_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
      selected.const_data_ptr<int64_t>(),
      selected.stride(0),
      pos_c.const_data_ptr<int64_t>(),
      out.mutable_data_ptr<int32_t>(),
      out.stride(0),
      static_cast<int>(history),
      static_cast<int>(ratio));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void idx_tc_expand_groups_meta(const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t) {}


// ============================================================================
// Phase 3: Prefill tiled TC scorer (64x2048 tile, L2-resident K) & DCP top-512
// ============================================================================

constexpr int kPfThreads = 256;
constexpr int kPfQ = 16;
constexpr int kPfGStep = 256;

struct PrefillScoreParams {
  const half* q;
  const float* w;
  const half* pool;
  const int* table;
  const int* lengths;
  float* logits;
  int64_t stride_qt, stride_qh, stride_pool_p, stride_pool_g, stride_logits;
  int rows, groups, ratio, group_topk, page, pages_per_block, world, rank, g_steps;
  bool fill;
};

__global__ __launch_bounds__(kPfThreads, 1) void idx_tc_prefill_scores_kernel(
    PrefillScoreParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  half* qs = reinterpret_cast<half*>(smem_raw);  // [kPfQ][kHeads][kQPitch] = 69,632 B
  __shared__ float ws[kPfQ][kHeads];
  __shared__ float s_out[2][8][32];              // 2,048 B warp-private coalesced logits staging
  __shared__ int uppers[kPfQ];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.x * kPfQ;
  const int n_rows = min(kPfQ, p.rows - row0);
  if (n_rows <= 0) return;

  const int g_base = blockIdx.y * (kPfGStep * p.g_steps);
  if (g_base >= p.groups) return;

  if (tid < kPfQ) {
    int upper = 0;
    if (tid < n_rows) {
      const int length = p.lengths[row0 + tid];
      if (length > p.group_topk * p.ratio) {
        upper = (length - 1) / p.ratio;
        if (p.world > 1) upper = (upper + p.world - 1 - p.rank) / p.world;
      }
    }
    uppers[tid] = upper;
  }
  __syncthreads();

  int max_upper = 0;
#pragma unroll
  for (int r = 0; r < kPfQ; ++r) max_upper = max(max_upper, uppers[r]);

  if (g_base >= max_upper) {
    if (p.fill) {
      const int g_end = min(g_base + kPfGStep * p.g_steps, p.groups);
      for (int r = 0; r < n_rows; ++r) {
        float* out = p.logits + (row0 + r) * p.stride_logits;
        for (int g = g_base + tid; g < g_end; g += kPfThreads) {
          out[g] = -INFINITY;
        }
      }
    }
    return;
  }

  // Stage n_rows (up to 16) x 16 x 128 FP16 queries and weights ONCE for all g_steps.
  const int total_q_vecs = n_rows * kHeads * (kDim / 8);
  for (int i = tid; i < total_q_vecs; i += kPfThreads) {
    const int r = i / (kHeads * (kDim / 8));
    const int h = (i / (kDim / 8)) % kHeads;
    const int c = i % (kDim / 8);
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
        p.q + (row0 + r) * p.stride_qt + h * p.stride_qh + c * 8));
    *reinterpret_cast<uint4*>(qs + (r * kHeads + h) * kQPitch + c * 8) = v;
  }
  for (int i = tid; i < n_rows * kHeads; i += kPfThreads) {
    ws[i / kHeads][i % kHeads] = p.w[(row0 + i / kHeads) * kHeads + i % kHeads];
  }
  __syncthreads();

  const int quad = (lane >> 2) & 3;
  const int frag = (lane & 3) + ((lane & 16) ? 4 : 0);

#pragma unroll 1
  for (int gs = 0; gs < p.g_steps; ++gs) {
    const int start = g_base + gs * kPfGStep;
    if (start >= p.groups) break;
    if (start >= max_upper) {
      if (p.fill) {
        const int g_end = min(start + kPfGStep, p.groups);
        for (int r = 0; r < n_rows; ++r) {
          float* out = p.logits + (row0 + r) * p.stride_logits;
          const int g = start + tid;
          if (g < g_end) out[g] = -INFINITY;
        }
      }
      continue;
    }

    const int tile = start + warp * 32 + quad * 8;
    const int g = tile + frag;
    uint4 k[kDim / 8];
    if (g < max_upper) {
      const int logical = g / p.page;
      const int64_t page =
          static_cast<int64_t>(p.table[logical / p.pages_per_block]) * p.pages_per_block +
          logical % p.pages_per_block;
      const uint4* src = reinterpret_cast<const uint4*>(
          p.pool + page * p.stride_pool_p + (g % p.page) * p.stride_pool_g);
#pragma unroll
      for (int j = 0; j < kDim / 8; ++j) k[j] = __ldg(src + j);
    } else {
#pragma unroll
      for (int j = 0; j < kDim / 8; ++j) k[j] = make_uint4(0, 0, 0, 0);
    }
    __syncwarp();

    // Process 2 query rows at a time (4 independent accumulators hide 8-cycle HMMA latency!)
    const int n_pairs = n_rows >> 1;
#pragma unroll 1
    for (int pr = 0; pr < n_pairs; ++pr) {
      const int r0 = pr * 2;
      const int r1 = r0 + 1;
      float acc0[2][8];
      float acc1[2][8];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc0[mt][i] = 0.f;
          acc1[mt][i] = 0.f;
        }
      }
      const half* qrow0 = qs + r0 * kHeads * kQPitch + frag * kQPitch;
      const half* qrow1 = qs + r1 * kHeads * kQPitch + frag * kQPitch;
#pragma unroll
      for (int j = 0; j < kDim / 8; ++j) {
        const uint4 a00 = *reinterpret_cast<const uint4*>(qrow0 + j * 8);
        const uint4 a01 = *reinterpret_cast<const uint4*>(qrow0 + 8 * kQPitch + j * 8);
        const uint4 a10 = *reinterpret_cast<const uint4*>(qrow1 + j * 8);
        const uint4 a11 = *reinterpret_cast<const uint4*>(qrow1 + 8 * kQPitch + j * 8);
        IDX_TC_MMA(acc0[0], a00.x, a00.y, k[j].x, k[j].y);
        IDX_TC_MMA(acc0[1], a01.x, a01.y, k[j].x, k[j].y);
        IDX_TC_MMA(acc1[0], a10.x, a10.y, k[j].x, k[j].y);
        IDX_TC_MMA(acc1[1], a11.x, a11.y, k[j].x, k[j].y);
        IDX_TC_MMA(acc0[0], a00.z, a00.w, k[j].z, k[j].w);
        IDX_TC_MMA(acc0[1], a01.z, a01.w, k[j].z, k[j].w);
        IDX_TC_MMA(acc1[0], a10.z, a10.w, k[j].z, k[j].w);
        IDX_TC_MMA(acc1[1], a11.z, a11.w, k[j].z, k[j].w);
      }
      float part0[4], part1[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int i = (c & 1) | ((c & 2) << 1);
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int h_lo = mt * 8 + acc_row(i, lane);
          const int h_hi = mt * 8 + acc_row(i | 2, lane);
          s0 += fmaxf(acc0[mt][i], 0.f) * ws[r0][h_lo];
          s0 += fmaxf(acc0[mt][i | 2], 0.f) * ws[r0][h_hi];
          s1 += fmaxf(acc1[mt][i], 0.f) * ws[r1][h_lo];
          s1 += fmaxf(acc1[mt][i | 2], 0.f) * ws[r1][h_hi];
        }
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
        part0[c] = s0;
        part1[c] = s1;
      }
      if ((lane & 17) == 0) {
        const int base_q = quad * 8;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int i = (c & 1) | ((c & 2) << 1);
          const int lg = base_q + acc_col(i, lane);
          s_out[0][warp][lg] = part0[c];
          s_out[1][warp][lg] = part1[c];
        }
      }
      __syncwarp();
      {
        const int gg = start + warp * 32 + lane;
        if (gg < p.groups) {
          const int upper0 = uppers[r0];
          const int upper1 = uppers[r1];
          if (p.fill || gg < upper0)
            p.logits[(row0 + r0) * p.stride_logits + gg] = gg < upper0 ? s_out[0][warp][lane] : -INFINITY;
          if (p.fill || gg < upper1)
            p.logits[(row0 + r1) * p.stride_logits + gg] = gg < upper1 ? s_out[1][warp][lane] : -INFINITY;
        }
      }
    }
    if (n_rows & 1) {
      const int r = n_rows - 1;
      float acc[2][8];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[mt][i] = 0.f;
      const half* qrow = qs + r * kHeads * kQPitch + frag * kQPitch;
#pragma unroll
      for (int j = 0; j < kDim / 8; ++j) {
        const uint4 a0 = *reinterpret_cast<const uint4*>(qrow + j * 8);
        const uint4 a1 = *reinterpret_cast<const uint4*>(qrow + 8 * kQPitch + j * 8);
        IDX_TC_MMA(acc[0], a0.x, a0.y, k[j].x, k[j].y);
        IDX_TC_MMA(acc[1], a1.x, a1.y, k[j].x, k[j].y);
        IDX_TC_MMA(acc[0], a0.z, a0.w, k[j].z, k[j].w);
        IDX_TC_MMA(acc[1], a1.z, a1.w, k[j].z, k[j].w);
      }
      float part[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int i = (c & 1) | ((c & 2) << 1);
        float s = 0.f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          s += fmaxf(acc[mt][i], 0.f) * ws[r][mt * 8 + acc_row(i, lane)];
          s += fmaxf(acc[mt][i | 2], 0.f) * ws[r][mt * 8 + acc_row(i | 2, lane)];
        }
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        part[c] = s;
      }
      if ((lane & 17) == 0) {
        const int base_q = quad * 8;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int i = (c & 1) | ((c & 2) << 1);
          s_out[0][warp][base_q + acc_col(i, lane)] = part[c];
        }
      }
      __syncwarp();
      {
        const int gg = start + warp * 32 + lane;
        const int upper = uppers[r];
        if (gg < p.groups && (p.fill || gg < upper)) {
          p.logits[(row0 + r) * p.stride_logits + gg] = gg < upper ? s_out[0][warp][lane] : -INFINITY;
        }
      }
    }
  }
}

void idx_tc_prefill_scores(const at::Tensor& q, const at::Tensor& w, const at::Tensor& pool,
                           const at::Tensor& table, at::Tensor& logits, const at::Tensor& lengths,
                           int64_t ratio, int64_t group_topk, int64_t pages_per_block,
                           int64_t world, int64_t rank, bool fill) {
  const int64_t rows = q.size(0);
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
              q.size(1) == kHeads && q.size(2) == kDim && q.stride(2) == 1 &&
              q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0);
  TORCH_CHECK(w.scalar_type() == at::kFloat && w.is_contiguous() && w.size(0) == rows &&
              w.size(1) == kHeads);
  TORCH_CHECK(pool.scalar_type() == at::kHalf && pool.dim() == 3 && pool.size(2) == kDim &&
              pool.stride(2) == 1 && pool.stride(1) % 8 == 0 && pool.stride(0) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(pool.data_ptr()) % 16 == 0);
  TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt && table.dim() == 1 &&
              table.is_contiguous());
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.dim() == 2 && logits.stride(1) == 1 &&
              logits.size(0) >= rows);
  TORCH_CHECK(lengths.is_cuda() && lengths.scalar_type() == at::kInt && lengths.dim() == 1 &&
              lengths.is_contiguous() && lengths.size(0) >= rows);
  if (rows == 0 || logits.size(1) == 0) return;

  const int groups = static_cast<int>(logits.size(1));
  const int num_q_tiles = static_cast<int>((rows + kPfQ - 1) / kPfQ);
  int g_steps = 1;
  if (num_q_tiles >= 32) {
    g_steps = 8;
  } else if (num_q_tiles >= 16) {
    g_steps = 4;
  } else if (num_q_tiles >= 8) {
    g_steps = 2;
  }
  const int g_tile = kPfGStep * g_steps;
  const int num_g_tiles = (groups + g_tile - 1) / g_tile;

  PrefillScoreParams p{};
  p.q = reinterpret_cast<const half*>(q.const_data_ptr<at::Half>());
  p.w = w.const_data_ptr<float>();
  p.pool = reinterpret_cast<const half*>(pool.const_data_ptr<at::Half>());
  p.table = table.const_data_ptr<int>();
  p.lengths = lengths.const_data_ptr<int>();
  p.logits = logits.mutable_data_ptr<float>();
  p.stride_qt = q.stride(0);
  p.stride_qh = q.stride(1);
  p.stride_pool_p = pool.stride(0);
  p.stride_pool_g = pool.stride(1);
  p.stride_logits = logits.stride(0);
  p.rows = static_cast<int>(rows);
  p.groups = groups;
  p.ratio = static_cast<int>(ratio);
  p.group_topk = static_cast<int>(group_topk);
  p.page = static_cast<int>(pool.size(1));
  p.pages_per_block = static_cast<int>(pages_per_block);
  p.world = static_cast<int>(world);
  p.rank = static_cast<int>(rank);
  p.g_steps = g_steps;
  p.fill = fill;

  const c10::cuda::CUDAGuard guard(q.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  constexpr size_t kPfSmem = static_cast<size_t>(kPfQ) * kHeads * kQPitch * sizeof(half);
  static bool smem_configured = false;
  if (!smem_configured) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        idx_tc_prefill_scores_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kPfSmem)));
    smem_configured = true;
  }
  const dim3 grid(static_cast<unsigned>(num_q_tiles), static_cast<unsigned>(num_g_tiles));
  idx_tc_prefill_scores_kernel<<<grid, kPfThreads, kPfSmem, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__device__ __forceinline__ uint32_t order_key_canon(float v) {
  uint32_t u = __float_as_uint(v);
  if (u == 0x80000000u) u = 0u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

constexpr int kDcpTopK = 512;
constexpr int kCoarseBits = 11;
constexpr int kCoarseBins = 1 << kCoarseBits;  // 2048
constexpr int kCoarseShift = 32 - kCoarseBits; // 21
constexpr int kSmemCandCap = 4096;
constexpr int kStage1Cap = 8192;

__device__ __forceinline__ float unorder_key_canon(uint32_t key) {
  const uint32_t u = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
  return __uint_as_float(u);
}

// Warp-level suffix scan over 2048 bins (64 bins per lane) to find the threshold bin.
__device__ __forceinline__ void find_bin_2048(
    const int* hist, int remaining, int tid,
    int& found_bin, int& found_above, int& found_count) {
  if (tid < 32) {
    int total = 0;
    const int base = tid * 64;
#pragma unroll 8
    for (int b = 0; b < 64; ++b) total += hist[base + b];
    int suffix = total;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_down_sync(0xffffffffu, suffix, o);
      if (tid + o < 32) suffix += y;
    }
    int above = suffix - total;
    if (above < remaining && above + total >= remaining) {
      for (int b = 63; b >= 0; --b) {
        const int c = hist[base + b];
        if (above < remaining && above + c >= remaining) {
          found_bin = base + b;
          found_above = above;
          found_count = c;
          break;
        }
        above += c;
      }
    }
  }
}

// Warp-level suffix scan over 128 bins (4 bins per lane) for 7-bit radix passes.
__device__ __forceinline__ void find_bin_128(
    const int* hist, int remaining, int tid,
    int& found_bin, int& found_above, int& found_count) {
  if (tid < 32) {
    int counts[4];
    int total = 0;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      counts[b] = hist[tid * 4 + b];
      total += counts[b];
    }
    int suffix = total;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_down_sync(0xffffffffu, suffix, o);
      if (tid + o < 32) suffix += y;
    }
    int above = suffix - total;
#pragma unroll
    for (int b = 3; b >= 0; --b) {
      if (above < remaining && above + counts[b] >= remaining) {
        found_bin = tid * 4 + b;
        found_above = above;
        found_count = counts[b];
      }
      above += counts[b];
    }
  }
}

// 2-pass 11-bit coarse radix top-512 select+pack (1024 threads, 32 KiB SMEM).
// Reads global logits only TWICE in >99.9% of rows (vs 5-6x for 4-pass 8-bit).
__global__ __launch_bounds__(kSelectThreads, 1) void idx_tc_dcp_select_pack_kernel(
    const float* __restrict__ logits,
    int64_t stride_logits,
    int cols,
    const int* __restrict__ lengths,
    float* __restrict__ packed,
    int world,
    int rank) {
  __shared__ union {
    int hist11[kCoarseBins];
    struct {
      uint32_t keys[kSmemCandCap];
      int32_t idxs[kSmemCandCap];
    } cand;
  } sm;
  __shared__ int hist7[128];
  __shared__ int warp_sums[32];
  __shared__ int found_bin, found_above, found_count, out_idx, cand_cnt;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int row = blockIdx.x;
  const int upper = max(0, min(lengths[row], cols));
  const float* v = logits + static_cast<int64_t>(row) * stride_logits;
  float* out = packed + static_cast<int64_t>(row) * (kDcpTopK * 2);

  if (upper <= kDcpTopK) {
    if (tid < kDcpTopK) {
      if (tid < upper) {
        out[tid * 2] = __ldg(v + tid);
        out[tid * 2 + 1] = static_cast<float>(tid * world + rank);
      } else {
        out[tid * 2] = -INFINITY;
        out[tid * 2 + 1] = -1.0f;
      }
    }
    return;
  }

  // Pass 1: 11-bit coarse histogram over all `upper` elements.
  sm.hist11[tid] = 0;
  sm.hist11[tid + 1024] = 0;
  __syncthreads();

#pragma unroll 1
  for (int base = 0; base < upper; base += kSelectThreads * kSelectBatch) {
    uint32_t keys[kSelectBatch];
#pragma unroll
    for (int u = 0; u < kSelectBatch; ++u) {
      const int i = base + u * kSelectThreads + tid;
      keys[u] = i < upper ? order_key_canon(__ldg(v + i)) : 0u;
    }
#pragma unroll
    for (int u = 0; u < kSelectBatch; ++u) {
      const int i = base + u * kSelectThreads + tid;
      const int bin = (i < upper) ? static_cast<int>(keys[u] >> kCoarseShift) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, bin);
      if (i < upper && lane == __ffs(peers) - 1) atomicAdd(&sm.hist11[bin], __popc(peers));
    }
  }
  __syncthreads();

  find_bin_2048(sm.hist11, kDcpTopK, tid, found_bin, found_above, found_count);
  __syncthreads();

  const uint32_t b_thr = static_cast<uint32_t>(found_bin);
  int remaining = kDcpTopK - found_above;
  const int thr_cnt = found_count;
  __syncthreads();

  // Fast 2-pass path: all elements in b_thr fit in SMEM (<= 4096).
  if (thr_cnt <= kSmemCandCap) {
    if (tid == 0) {
      out_idx = 0;
      cand_cnt = 0;
    }
    __syncthreads();

    // Pass 2 (FINAL global read): emit bin > b_thr directly, gather bin == b_thr to SMEM.
#pragma unroll 1
    for (int base = 0; base < upper; base += kSelectThreads * kSelectBatch) {
      float vals[kSelectBatch];
#pragma unroll
      for (int u = 0; u < kSelectBatch; ++u) {
        const int i = base + u * kSelectThreads + tid;
        vals[u] = i < upper ? __ldg(v + i) : -INFINITY;
      }
#pragma unroll
      for (int u = 0; u < kSelectBatch; ++u) {
        const int i = base + u * kSelectThreads + tid;
        if (i < upper) {
          const uint32_t key = order_key_canon(vals[u]);
          const uint32_t b = key >> kCoarseShift;
          if (b > b_thr) {
            const int dst = atomicAdd(&out_idx, 1);
            out[dst * 2] = vals[u];
            out[dst * 2 + 1] = static_cast<float>(i * world + rank);
          } else if (b == b_thr) {
            const int c = atomicAdd(&cand_cnt, 1);
            sm.cand.keys[c] = key;
            sm.cand.idxs[c] = i;
          }
        }
      }
    }
    __syncthreads();

    const int n_cand = cand_cnt;
    if (n_cand == remaining) {
      for (int c = tid; c < n_cand; c += kSelectThreads) {
        const int dst = atomicAdd(&out_idx, 1);
        out[dst * 2] = unorder_key_canon(sm.cand.keys[c]);
        out[dst * 2 + 1] = static_cast<float>(sm.cand.idxs[c] * world + rank);
      }
      return;
    }

    // Refine remaining 21 bits in 3x 7-bit passes ENTIRELY IN SMEM!
    uint32_t desired = b_thr << kCoarseShift;
    uint32_t mask = 0xFFE00000u;
#pragma unroll 1
    for (int shift = 14; shift >= 0; shift -= 7) {
      if (tid < 128) hist7[tid] = 0;
      __syncthreads();
      for (int base = 0; base < n_cand; base += kSelectThreads) {
        const int c = base + tid;
        const bool live = (c < n_cand);
        const uint32_t key = live ? sm.cand.keys[c] : 0u;
        const bool hit = live && ((key & mask) == desired);
        const int bin = hit ? static_cast<int>((key >> shift) & 127u) : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, bin);
        if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist7[bin], __popc(peers));
      }
      __syncthreads();
      find_bin_128(hist7, remaining, tid, found_bin, found_above, found_count);
      __syncthreads();
      desired |= static_cast<uint32_t>(found_bin) << shift;
      mask |= 127u << shift;
      remaining -= found_above;
      __syncthreads();
    }

    if (found_count == remaining) {
      // Zero ties at threshold: emit all cand with key >= desired directly from SMEM!
      for (int c = tid; c < n_cand; c += kSelectThreads) {
        const uint32_t key = sm.cand.keys[c];
        if (key >= desired) {
          const int dst = atomicAdd(&out_idx, 1);
          out[dst * 2] = unorder_key_canon(key);
          out[dst * 2 + 1] = static_cast<float>(sm.cand.idxs[c] * world + rank);
        }
      }
      return;
    }

    // Exact 32-bit float tie at threshold inside SMEM: emit key > desired, then pick
    // `remaining` elements with key == desired having the SMALLEST sm.cand.idxs[c].
    for (int c = tid; c < n_cand; c += kSelectThreads) {
      const uint32_t key = sm.cand.keys[c];
      if (key > desired) {
        const int dst = atomicAdd(&out_idx, 1);
        out[dst * 2] = unorder_key_canon(key);
        out[dst * 2 + 1] = static_cast<float>(sm.cand.idxs[c] * world + rank);
      }
    }
    __syncthreads();
    // Select `remaining` largest (~idx) = smallest idx among key == desired in SMEM!
    uint32_t idx_des = 0u, idx_msk = 0u;
    int idx_rem = remaining;
#pragma unroll 1
    for (int shift = 21; shift >= 0; shift -= 7) {
      if (tid < 128) hist7[tid] = 0;
      __syncthreads();
      for (int base = 0; base < n_cand; base += kSelectThreads) {
        const int c = base + tid;
        const bool live = (c < n_cand);
        const bool is_eq = live && (sm.cand.keys[c] == desired);
        const uint32_t ikey = live ? (0x0FFFFFFFu - static_cast<uint32_t>(sm.cand.idxs[c])) : 0u;
        const bool hit = is_eq && ((ikey & idx_msk) == idx_des);
        const int bin = hit ? static_cast<int>((ikey >> shift) & 127u) : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, bin);
        if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist7[bin], __popc(peers));
      }
      __syncthreads();
      find_bin_128(hist7, idx_rem, tid, found_bin, found_above, found_count);
      __syncthreads();
      idx_des |= static_cast<uint32_t>(found_bin) << shift;
      idx_msk |= 127u << shift;
      idx_rem -= found_above;
      __syncthreads();
    }
    // All local indices are distinct, so idx_des uniquely identifies the idx_rem-th smallest idx!
    const float thr_val = unorder_key_canon(desired);
    for (int c = tid; c < n_cand; c += kSelectThreads) {
      if (sm.cand.keys[c] == desired &&
          (0x0FFFFFFFu - static_cast<uint32_t>(sm.cand.idxs[c])) >= idx_des) {
        const int dst = atomicAdd(&out_idx, 1);
        out[dst * 2] = thr_val;
        out[dst * 2 + 1] = static_cast<float>(sm.cand.idxs[c] * world + rank);
      }
    }
    return;
  }

  // Fallback (thr_cnt > 4096, e.g. massive ties / all zeros): 3x 7-bit passes in global memory.
  uint32_t desired = b_thr << kCoarseShift;
  uint32_t mask = 0xFFE00000u;
#pragma unroll 1
  for (int shift = 14; shift >= 0; shift -= 7) {
    if (tid < 128) hist7[tid] = 0;
    __syncthreads();
#pragma unroll 1
    for (int base = 0; base < upper; base += kSelectThreads * kSelectBatch) {
      uint32_t keys[kSelectBatch];
#pragma unroll
      for (int u = 0; u < kSelectBatch; ++u) {
        const int i = base + u * kSelectThreads + tid;
        keys[u] = i < upper ? order_key_canon(__ldg(v + i)) : 0u;
      }
#pragma unroll
      for (int u = 0; u < kSelectBatch; ++u) {
        const int i = base + u * kSelectThreads + tid;
        const bool hit = i < upper && (keys[u] & mask) == desired;
        const int bin = hit ? static_cast<int>((keys[u] >> shift) & 127u) : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, bin);
        if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist7[bin], __popc(peers));
      }
    }
    __syncthreads();
    find_bin_128(hist7, remaining, tid, found_bin, found_above, found_count);
    __syncthreads();
    desired |= static_cast<uint32_t>(found_bin) << shift;
    mask |= 127u << shift;
    remaining -= found_above;
    __syncthreads();
  }

  const int chunk = (upper + kSelectThreads - 1) / kSelectThreads;
  const int begin = min(tid * chunk, upper);
  const int end = min(begin + chunk, upper);
  int gt = 0, eq = 0;
  for (int i = begin; i < end; ++i) {
    const uint32_t key = order_key_canon(__ldg(v + i));
    gt += (key > desired);
    eq += (key == desired);
  }
  const int gt_before = block_exclusive_scan(gt, warp_sums);
  int eq_seen = block_exclusive_scan(eq, warp_sums);
  int pos = gt_before + min(eq_seen, remaining);
  if (gt == 0 && (eq == 0 || eq_seen >= remaining)) return;
  for (int i = begin; i < end; ++i) {
    const float val = __ldg(v + i);
    const uint32_t key = order_key_canon(val);
    if (key > desired) {
      out[pos * 2] = val;
      out[pos * 2 + 1] = static_cast<float>(i * world + rank);
      ++pos;
    } else if (key == desired) {
      if (eq_seen < remaining) {
        out[pos * 2] = val;
        out[pos * 2 + 1] = static_cast<float>(i * world + rank);
        ++pos;
      }
      ++eq_seen;
    }
  }
}

// ============================================================================
// Multi-CTA split top-512 for low-batch decode (rows <= 8, cols up to 131072)
// Stage 1: S CTAs/row each load <=8192 floats ONCE into SMEM and select top-512.
// Stage 2: 1 CTA/row selects global top-512 from S*512 (<=8192) candidates in SMEM.
// ============================================================================

__global__ __launch_bounds__(512, 1) void idx_tc_dcp_split_stage1_kernel(
    const float* __restrict__ logits,
    int64_t stride_logits,
    int cols,
    const int* __restrict__ lengths,
    uint32_t* __restrict__ tmp_keys,  // [rows, S * 512]
    int32_t* __restrict__ tmp_idxs,   // [rows, S * 512]
    int num_splits) {
  __shared__ uint32_t s_keys[kStage1Cap];  // 32 KiB
  __shared__ int hist[kCoarseBins];        // 8 KiB (total 40 KiB <= 48 KiB!)
  __shared__ int found_bin, found_above, found_count, out_idx;

  const int tid = threadIdx.x;  // 0..511
  const int lane = tid & 31;
  const int row = blockIdx.x;
  const int s = blockIdx.y;

  const int upper = max(0, min(lengths[row], cols));
  const int slice_len = (cols + num_splits - 1) / num_splits;
  const int s_begin = s * slice_len;
  const int s_end = min(upper, min(cols, s_begin + slice_len));
  const int n = max(0, s_end - s_begin);

  uint32_t* dst_k = tmp_keys + (static_cast<int64_t>(row) * num_splits + s) * kDcpTopK;
  int32_t* dst_i = tmp_idxs + (static_cast<int64_t>(row) * num_splits + s) * kDcpTopK;
  const float* v = logits + static_cast<int64_t>(row) * stride_logits + s_begin;

  if (n <= kDcpTopK) {
    if (tid < n) {
      dst_k[tid] = order_key_canon(__ldg(v + tid));
      dst_i[tid] = s_begin + tid;
    } else {
      dst_k[tid] = 0u;
      dst_i[tid] = -1;
    }
    return;
  }

  // Zero 2048-bin histogram (4 writes/thread) and load ALL n keys ONCE into SMEM!
#pragma unroll
  for (int b = 0; b < 4; ++b) hist[b * 512 + tid] = 0;
  __syncthreads();

  for (int base = 0; base < n; base += 512) {
    const int i = base + tid;
    const bool live = (i < n);
    uint32_t key = 0u;
    if (live) {
      key = order_key_canon(__ldg(v + i));
      s_keys[i] = key;
    }
    const int bin = live ? static_cast<int>(key >> kCoarseShift) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, bin);
    if (live && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
  }
  __syncthreads();

  find_bin_2048(hist, kDcpTopK, tid, found_bin, found_above, found_count);
  __syncthreads();

  uint32_t desired = static_cast<uint32_t>(found_bin) << kCoarseShift;
  uint32_t mask = 0xFFE00000u;
  int remaining = kDcpTopK - found_above;
  __syncthreads();

  // 3x 7-bit radix passes ENTIRELY IN SMEM!
#pragma unroll 1
  for (int shift = 14; shift >= 0; shift -= 7) {
    if (tid < 128) hist[tid] = 0;
    __syncthreads();
    for (int base = 0; base < n; base += 512) {
      const int i = base + tid;
      const bool live = (i < n);
      const uint32_t key = live ? s_keys[i] : 0u;
      const bool hit = live && ((key & mask) == desired);
      const int bin = hit ? static_cast<int>((key >> shift) & 127u) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, bin);
      if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
    }
    __syncthreads();
    find_bin_128(hist, remaining, tid, found_bin, found_above, found_count);
    __syncthreads();
    desired |= static_cast<uint32_t>(found_bin) << shift;
    mask |= 127u << shift;
    remaining -= found_above;
    __syncthreads();
  }

  if (tid == 0) out_idx = 0;
  __syncthreads();

  if (found_count == remaining) {
    for (int i = tid; i < n; i += 512) {
      const uint32_t key = s_keys[i];
      if (key >= desired) {
        const int dst = atomicAdd(&out_idx, 1);
        dst_k[dst] = key;
        dst_i[dst] = s_begin + i;
      }
    }
    return;
  }

  // Tie case: emit key > desired, then select `remaining` smallest `i` with key == desired.
  for (int i = tid; i < n; i += 512) {
    const uint32_t key = s_keys[i];
    if (key > desired) {
      const int dst = atomicAdd(&out_idx, 1);
      dst_k[dst] = key;
      dst_i[dst] = s_begin + i;
    }
  }
  __syncthreads();
  // `i` is in [0, 8191] (13 bits): 2 passes of 7-bit radix on `~i` in SMEM!
  uint32_t i_des = 0u, i_msk = 0u;
  int i_rem = remaining;
#pragma unroll 1
  for (int shift = 7; shift >= 0; shift -= 7) {
    if (tid < 128) hist[tid] = 0;
    __syncthreads();
    for (int base = 0; base < n; base += 512) {
      const int i = base + tid;
      const bool live = (i < n);
      const bool is_eq = live && (s_keys[i] == desired);
      const uint32_t ikey = live ? static_cast<uint32_t>(16383 - i) : 0u;
      const bool hit = is_eq && ((ikey & i_msk) == i_des);
      const int bin = hit ? static_cast<int>((ikey >> shift) & 127u) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, bin);
      if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
    }
    __syncthreads();
    find_bin_128(hist, i_rem, tid, found_bin, found_above, found_count);
    __syncthreads();
    i_des |= static_cast<uint32_t>(found_bin) << shift;
    i_msk |= 127u << shift;
    i_rem -= found_above;
    __syncthreads();
  }
  for (int i = tid; i < n; i += 512) {
    if (s_keys[i] == desired && static_cast<uint32_t>(16383 - i) >= i_des) {
      const int dst = atomicAdd(&out_idx, 1);
      dst_k[dst] = desired;
      dst_i[dst] = s_begin + i;
    }
  }
}

__global__ __launch_bounds__(512, 1) void idx_tc_dcp_split_stage2_kernel(
    const uint32_t* __restrict__ tmp_keys,  // [rows, M]
    const int32_t* __restrict__ tmp_idxs,   // [rows, M]
    int M,                                  // S * 512 <= 8192
    float* __restrict__ packed,
    int world,
    int rank) {
  __shared__ uint32_t s_keys[kStage1Cap];  // 32 KiB
  __shared__ int hist[kCoarseBins];        // 8 KiB
  __shared__ int found_bin, found_above, found_count, out_idx, valid_cnt;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int row = blockIdx.x;
  const uint32_t* src_k = tmp_keys + static_cast<int64_t>(row) * M;
  const int32_t* src_i = tmp_idxs + static_cast<int64_t>(row) * M;
  float* out = packed + static_cast<int64_t>(row) * (kDcpTopK * 2);

#pragma unroll
  for (int b = 0; b < 4; ++b) hist[b * 512 + tid] = 0;
  if (tid == 0) {
    out_idx = 0;
    valid_cnt = 0;
  }
  __syncthreads();

  int my_valid = 0;
  for (int base = 0; base < M; base += 512) {
    const int i = base + tid;
    const int32_t idx = (i < M) ? __ldg(src_i + i) : -1;
    const bool live = (idx >= 0);
    const uint32_t key = live ? __ldg(src_k + i) : 0u;
    if (i < M) s_keys[i] = key;
    if (live) ++my_valid;
    const int bin = live ? static_cast<int>(key >> kCoarseShift) : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, bin);
    if (live && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
  }
  if (my_valid) atomicAdd(&valid_cnt, my_valid);
  __syncthreads();

  const int total_valid = valid_cnt;
  if (total_valid <= kDcpTopK) {
    for (int i = tid; i < M; i += 512) {
      const int32_t idx = __ldg(src_i + i);
      if (idx >= 0) {
        const int dst = atomicAdd(&out_idx, 1);
        out[dst * 2] = unorder_key_canon(s_keys[i]);
        out[dst * 2 + 1] = static_cast<float>(idx * world + rank);
      }
    }
    __syncthreads();
    if (tid >= total_valid) {
      out[tid * 2] = -INFINITY;
      out[tid * 2 + 1] = -1.0f;
    }
    return;
  }

  find_bin_2048(hist, kDcpTopK, tid, found_bin, found_above, found_count);
  __syncthreads();

  uint32_t desired = static_cast<uint32_t>(found_bin) << kCoarseShift;
  uint32_t mask = 0xFFE00000u;
  int remaining = kDcpTopK - found_above;
  __syncthreads();

#pragma unroll 1
  for (int shift = 14; shift >= 0; shift -= 7) {
    if (tid < 128) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < M; i += 512) {
      const bool live = (__ldg(src_i + i) >= 0);
      const uint32_t key = s_keys[i];
      const bool hit = live && ((key & mask) == desired);
      const int bin = hit ? static_cast<int>((key >> shift) & 127u) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, bin);
      if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
    }
    __syncthreads();
    find_bin_128(hist, remaining, tid, found_bin, found_above, found_count);
    __syncthreads();
    desired |= static_cast<uint32_t>(found_bin) << shift;
    mask |= 127u << shift;
    remaining -= found_above;
    __syncthreads();
  }

  if (found_count == remaining) {
    for (int i = tid; i < M; i += 512) {
      const int32_t idx = __ldg(src_i + i);
      if (idx >= 0 && s_keys[i] >= desired) {
        const int dst = atomicAdd(&out_idx, 1);
        out[dst * 2] = unorder_key_canon(s_keys[i]);
        out[dst * 2 + 1] = static_cast<float>(idx * world + rank);
      }
    }
    return;
  }

  // Tie case: emit key > desired, then pick `remaining` smallest `idx` among key == desired.
  for (int i = tid; i < M; i += 512) {
    const int32_t idx = __ldg(src_i + i);
    if (idx >= 0 && s_keys[i] > desired) {
      const int dst = atomicAdd(&out_idx, 1);
      out[dst * 2] = unorder_key_canon(s_keys[i]);
      out[dst * 2 + 1] = static_cast<float>(idx * world + rank);
    }
  }
  __syncthreads();
  uint32_t idx_des = 0u, idx_msk = 0u;
  int idx_rem = remaining;
#pragma unroll 1
  for (int shift = 21; shift >= 0; shift -= 7) {
    if (tid < 128) hist[tid] = 0;
    __syncthreads();
    for (int i = tid; i < M; i += 512) {
      const int32_t idx = __ldg(src_i + i);
      const bool is_eq = (idx >= 0) && (s_keys[i] == desired);
      const uint32_t ikey = (idx >= 0) ? (0x0FFFFFFFu - static_cast<uint32_t>(idx)) : 0u;
      const bool hit = is_eq && ((ikey & idx_msk) == idx_des);
      const int bin = hit ? static_cast<int>((ikey >> shift) & 127u) : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, bin);
      if (hit && lane == __ffs(peers) - 1) atomicAdd(&hist[bin], __popc(peers));
    }
    __syncthreads();
    find_bin_128(hist, idx_rem, tid, found_bin, found_above, found_count);
    __syncthreads();
    idx_des |= static_cast<uint32_t>(found_bin) << shift;
    idx_msk |= 127u << shift;
    idx_rem -= found_above;
    __syncthreads();
  }
  const float thr_val = unorder_key_canon(desired);
  for (int i = tid; i < M; i += 512) {
    const int32_t idx = __ldg(src_i + i);
    if (idx >= 0 && s_keys[i] == desired && (0x0FFFFFFFu - static_cast<uint32_t>(idx)) >= idx_des) {
      const int dst = atomicAdd(&out_idx, 1);
      out[dst * 2] = thr_val;
      out[dst * 2 + 1] = static_cast<float>(idx * world + rank);
    }
  }
}

__device__ __forceinline__ uint64_t dcp_stable_key(float score, float gid_f) {
  const int32_t gid = static_cast<int32_t>(gid_f);
  if (gid < 0) return 0ULL;
  const uint32_t ordered = order_key_canon(score);
  return (1ULL << 62) | (static_cast<uint64_t>(ordered) << 30) |
         static_cast<uint64_t>(((1u << 30) - 1u) - static_cast<uint32_t>(gid));
}

__global__ __launch_bounds__(512, 2) void idx_tc_dcp_merge_sort_w2_kernel(
    const float* __restrict__ gathered,
    int32_t* __restrict__ out) {
  __shared__ uint64_t s_keys[1024];
  __shared__ int32_t s_gids[512];

  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  const float* src = gathered + static_cast<int64_t>(row) * (1024 * 2);

  s_keys[tid] = dcp_stable_key(__ldg(src + tid * 2), __ldg(src + tid * 2 + 1));
  s_keys[tid + 512] =
      dcp_stable_key(__ldg(src + (tid + 512) * 2), __ldg(src + (tid + 512) * 2 + 1));
  __syncthreads();

  // 1024-element descending bitonic sort on s_keys.
  for (int size = 2; size <= 1024; size <<= 1) {
    for (int stride = size >> 1; stride >= 1; stride >>= 1) {
      const int pos = 2 * tid - (tid & (stride - 1));
      const int partner = pos + stride;
      const bool want_desc = ((pos & size) == 0);
      const uint64_t a = s_keys[pos];
      const uint64_t b = s_keys[partner];
      if (want_desc ? (a < b) : (a > b)) {
        s_keys[pos] = b;
        s_keys[partner] = a;
      }
      if (stride >= 64) {
        __syncthreads();
      } else {
        __syncwarp();
      }
    }
    if (size >= 64 && size < 1024) __syncthreads();
  }
  __syncthreads();

  // Extract top 511 winners (gid or -1) + INT32_MAX sentinel at slot 511.
  constexpr uint64_t kValidBit = 1ULL << 62;
  constexpr uint64_t kIdMask = (1ULL << 30) - 1ULL;
  if (tid < 511) {
    const uint64_t k = s_keys[tid];
    s_gids[tid] = (k >= kValidBit) ? static_cast<int32_t>(kIdMask - (k & kIdMask)) : -1;
  } else {
    s_gids[511] = INT32_MAX;
  }
  __syncthreads();

  // 512-element ascending bitonic sort on s_gids (256 active threads).
  for (int size = 2; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride >= 1; stride >>= 1) {
      if (tid < 256) {
        const int pos = 2 * tid - (tid & (stride - 1));
        const int partner = pos + stride;
        const bool want_asc = ((pos & size) == 0);
        const int32_t a = s_gids[pos];
        const int32_t b = s_gids[partner];
        if (want_asc ? (a > b) : (a < b)) {
          s_gids[pos] = b;
          s_gids[partner] = a;
        }
      }
      if (stride >= 64) {
        __syncthreads();
      } else if (tid < 256) {
        __syncwarp();
      }
    }
    if (size >= 64 && size < 512) __syncthreads();
  }
  __syncthreads();

  if (tid < 511) {
    out[static_cast<int64_t>(row) * 511 + tid] = s_gids[tid];
  }
}

void idx_tc_dcp_select_pack(const at::Tensor& logits, const at::Tensor& lengths,
                            at::Tensor& packed, int64_t world, int64_t rank) {
  const int64_t rows = logits.size(0);
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.dim() == 2 &&
              logits.stride(1) == 1);
  TORCH_CHECK(lengths.is_cuda() && lengths.scalar_type() == at::kInt && lengths.dim() == 1 &&
              lengths.size(0) >= rows);
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kFloat && packed.dim() == 3 &&
              packed.is_contiguous() && packed.size(0) == rows && packed.size(1) == kDcpTopK &&
              packed.size(2) == 2);
  if (rows == 0) return;
  auto len_c = lengths.contiguous();
  const int cols = static_cast<int>(logits.size(1));
  const c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (rows <= 32 && cols >= 16384 && cols <= 16 * kStage1Cap) {
    const int num_splits = std::min(16, std::max(4, (cols + 4095) / 4096));
    const int M = num_splits * kDcpTopK;
    struct DcpSplitScratch {
      uint32_t* keys = nullptr;
      int32_t* idxs = nullptr;
      int64_t cap = 0;
    };
    static DcpSplitScratch scratch_by_dev[16];
    const int dev = logits.device().index();
    DcpSplitScratch& sc = scratch_by_dev[dev & 15];
    const int64_t need = rows * M;
    if (sc.cap < need) {
      if (sc.keys) C10_CUDA_CHECK(cudaFree(sc.keys));
      if (sc.idxs) C10_CUDA_CHECK(cudaFree(sc.idxs));
      const int64_t alloc_n = std::max<int64_t>(need, 32LL * 16 * kDcpTopK);
      C10_CUDA_CHECK(cudaMalloc(&sc.keys, static_cast<size_t>(alloc_n) * sizeof(uint32_t)));
      C10_CUDA_CHECK(cudaMalloc(&sc.idxs, static_cast<size_t>(alloc_n) * sizeof(int32_t)));
      sc.cap = alloc_n;
    }
    const dim3 grid1(static_cast<unsigned>(rows), static_cast<unsigned>(num_splits));
    idx_tc_dcp_split_stage1_kernel<<<grid1, 512, 0, stream>>>(
        logits.const_data_ptr<float>(),
        logits.stride(0),
        cols,
        len_c.const_data_ptr<int>(),
        sc.keys,
        sc.idxs,
        num_splits);
    idx_tc_dcp_split_stage2_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
        sc.keys,
        sc.idxs,
        M,
        packed.mutable_data_ptr<float>(),
        static_cast<int>(world),
        static_cast<int>(rank));
  } else {
    idx_tc_dcp_select_pack_kernel<<<static_cast<unsigned>(rows), kSelectThreads, 0, stream>>>(
        logits.const_data_ptr<float>(),
        logits.stride(0),
        cols,
        len_c.const_data_ptr<int>(),
        packed.mutable_data_ptr<float>(),
        static_cast<int>(world),
        static_cast<int>(rank));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void idx_tc_dcp_merge_sort_w2(const at::Tensor& gathered, at::Tensor& out) {
  const int64_t rows = gathered.size(0);
  TORCH_CHECK(gathered.is_cuda() && gathered.scalar_type() == at::kFloat && gathered.dim() == 3 &&
              gathered.is_contiguous() && gathered.size(1) == 1024 && gathered.size(2) == 2);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kInt && out.dim() == 2 &&
              out.is_contiguous() && out.size(0) == rows && out.size(1) == 511);
  if (rows == 0) return;
  const c10::cuda::CUDAGuard guard(gathered.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  idx_tc_dcp_merge_sort_w2_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
      gathered.const_data_ptr<float>(),
      out.mutable_data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


__global__ __launch_bounds__(512, 2) void idx_tc_dcp_p2p_merge_sort_w2_kernel(
    const float* __restrict__ packed,
    int32_t* __restrict__ out,
    void* local_base,
    void* peer_base) {
  __shared__ uint64_t s_keys[1024];
  __shared__ int32_t s_gids[512];

  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  auto* local_ctrl = hy4_dcp_p2p::ctrl_of(local_base);
  auto* peer_ctrl = hy4_dcp_p2p::ctrl_of(peer_base);
  const uint32_t gen = hy4_dcp_p2p::ld_acq_sys_u32(&local_ctrl->send_epoch[1]) + 1u;
  const uint32_t slot = gen & 1u;

  const float* src = packed + static_cast<int64_t>(row) * (512 * 2);
  float* peer_dst = hy4_dcp_p2p::ch1_slot(peer_base, slot) + static_cast<int64_t>(row) * (512 * 2);
  const float* local_recv = hy4_dcp_p2p::ch1_slot(local_base, slot) + static_cast<int64_t>(row) * (512 * 2);

  // Push 512 x 2 floats (4,096 B) via 256 uint4 stores over NVLink P2P.
  if (tid < 256) {
    reinterpret_cast<uint4*>(peer_dst)[tid] = __ldg(reinterpret_cast<const uint4*>(src) + tid);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    if (atomicAdd(&local_ctrl->cta_done_send[1][slot], 1u) == gridDim.x - 1u) {
      local_ctrl->cta_done_send[1][slot] = 0u;
      __threadfence_system();
      hy4_dcp_p2p::st_rel_sys_u32(&peer_ctrl->ready_epoch[1][slot], gen);
    }
    while (hy4_dcp_p2p::ld_acq_sys_u32(&local_ctrl->ready_epoch[1][slot]) != gen) {
    }
  }
  __syncthreads();

  // Local 512 candidates + peer 512 candidates (L2-coherent __ldcg for P2P-written memory!).
  s_keys[tid] = dcp_stable_key(__ldg(src + tid * 2), __ldg(src + tid * 2 + 1));
  s_keys[tid + 512] = dcp_stable_key(__ldcg(local_recv + tid * 2), __ldcg(local_recv + tid * 2 + 1));
  __syncthreads();

  for (int size = 2; size <= 1024; size <<= 1) {
    for (int stride = size >> 1; stride >= 1; stride >>= 1) {
      const int pos = 2 * tid - (tid & (stride - 1));
      const int partner = pos + stride;
      const bool want_desc = ((pos & size) == 0);
      const uint64_t a = s_keys[pos];
      const uint64_t b = s_keys[partner];
      if (want_desc ? (a < b) : (a > b)) {
        s_keys[pos] = b;
        s_keys[partner] = a;
      }
      if (stride >= 64) {
        __syncthreads();
      } else {
        __syncwarp();
      }
    }
    if (size >= 64 && size < 1024) __syncthreads();
  }
  __syncthreads();

  constexpr uint64_t kValidBit = 1ULL << 62;
  constexpr uint64_t kIdMask = (1ULL << 30) - 1ULL;
  if (tid < 511) {
    const uint64_t k = s_keys[tid];
    s_gids[tid] = (k >= kValidBit) ? static_cast<int32_t>(kIdMask - (k & kIdMask)) : -1;
  } else {
    s_gids[511] = INT32_MAX;
  }
  __syncthreads();

  for (int size = 2; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride >= 1; stride >>= 1) {
      if (tid < 256) {
        const int pos = 2 * tid - (tid & (stride - 1));
        const int partner = pos + stride;
        const bool want_asc = ((pos & size) == 0);
        const int32_t a = s_gids[pos];
        const int32_t b = s_gids[partner];
        if (want_asc ? (a > b) : (a < b)) {
          s_gids[pos] = b;
          s_gids[partner] = a;
        }
      }
      if (stride >= 64) {
        __syncthreads();
      } else {
        __syncwarp();
      }
    }
    if (size >= 64 && size < 512) __syncthreads();
  }
  __syncthreads();

  if (tid < 511) {
    out[static_cast<int64_t>(row) * 511 + tid] = s_gids[tid];
  }
  __syncthreads();
  if (tid == 0) {
    if (atomicAdd(&local_ctrl->cta_done_end[1][slot], 1u) == gridDim.x - 1u) {
      local_ctrl->cta_done_end[1][slot] = 0u;
      local_ctrl->send_epoch[1] = gen;
    }
  }
}

void idx_tc_dcp_p2p_merge_sort_w2(
    const at::Tensor& packed,
    at::Tensor& out,
    int64_t ptr0,
    int64_t ptr1,
    int64_t dcp_rank) {
  const int64_t rows = packed.size(0);
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kFloat && packed.dim() == 3 &&
              packed.is_contiguous() && packed.size(1) == 512 && packed.size(2) == 2 &&
              rows <= hy4_dcp_p2p::kMaxRows);
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kInt && out.dim() == 2 &&
              out.is_contiguous() && out.size(0) == rows && out.size(1) == 511);
  TORCH_CHECK(dcp_rank == 0 || dcp_rank == 1);
  if (rows == 0) return;
  void* local_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr0 : ptr1);
  void* peer_base = reinterpret_cast<void*>(dcp_rank == 0 ? ptr1 : ptr0);
  const c10::cuda::CUDAGuard guard(packed.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  idx_tc_dcp_p2p_merge_sort_w2_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
      packed.const_data_ptr<float>(),
      out.mutable_data_ptr<int32_t>(),
      local_base,
      peer_base);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void idx_tc_dcp_p2p_merge_sort_w2_meta(
    const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t) {}

void idx_tc_prefill_scores_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                const at::Tensor&, at::Tensor&, const at::Tensor&, int64_t,
                                int64_t, int64_t, int64_t, int64_t, bool) {}
void idx_tc_dcp_select_pack_meta(const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t,
                                 int64_t) {}
void idx_tc_dcp_merge_sort_w2_meta(const at::Tensor&, at::Tensor&) {}

void idx_tc_scores_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                        const at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&,
                        int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, bool) {}
void idx_tc_select_meta(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
                        int64_t, int64_t, int64_t, int64_t) {}

}  // namespace

TORCH_LIBRARY(hy4_idx_tc, m) {
  m.def(
      "scores(Tensor q, Tensor w, Tensor pool, Tensor table, Tensor(a!) logits,"
      "Tensor lengths, Tensor slots, int ratio, int group_topk, int pages_per_block,"
      "int world, int rank, int width, bool fill) -> ()");
  m.def(
      "prefill_scores(Tensor q, Tensor w, Tensor pool, Tensor table, Tensor(a!) logits,"
      "Tensor lengths, int ratio, int group_topk, int pages_per_block,"
      "int world, int rank, bool fill) -> ()");
  m.def(
      "expand_groups(Tensor selected, Tensor positions, Tensor(a!) out, int ratio) -> ()");
  m.def(
      "select(Tensor logits, Tensor lengths, Tensor slots, Tensor(a!) out,"
      "int ratio, int group_topk, int world, int rank) -> ()");
  m.def(
      "dcp_select_pack(Tensor logits, Tensor lengths, Tensor(a!) packed,"
      "int world, int rank) -> ()");
  m.def(
      "dcp_merge_sort_w2(Tensor gathered, Tensor(a!) out) -> ()");
  m.def(
      "dcp_p2p_merge_sort_w2(Tensor packed, Tensor(a!) out, int ptr0, int ptr1, int dcp_rank) -> ()");
}

TORCH_LIBRARY_IMPL(hy4_idx_tc, CUDA, m) {
  m.impl("scores", &idx_tc_scores);
  m.impl("prefill_scores", &idx_tc_prefill_scores);
  m.impl("select", &idx_tc_select);
  m.impl("expand_groups", &idx_tc_expand_groups);
  m.impl("dcp_select_pack", &idx_tc_dcp_select_pack);
  m.impl("dcp_merge_sort_w2", &idx_tc_dcp_merge_sort_w2);
  m.impl("dcp_p2p_merge_sort_w2", &idx_tc_dcp_p2p_merge_sort_w2);
}

TORCH_LIBRARY_IMPL(hy4_idx_tc, Meta, m) {
  m.impl("scores", &idx_tc_scores_meta);
  m.impl("prefill_scores", &idx_tc_prefill_scores_meta);
  m.impl("select", &idx_tc_select_meta);
  m.impl("expand_groups", &idx_tc_expand_groups_meta);
  m.impl("dcp_select_pack", &idx_tc_dcp_select_pack_meta);
  m.impl("dcp_merge_sort_w2", &idx_tc_dcp_merge_sort_w2_meta);
  m.impl("dcp_p2p_merge_sort_w2", &idx_tc_dcp_p2p_merge_sort_w2_meta);
}
