// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "hy4_w8_sm70.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <math_constants.h>
#include <torch/library.h>
#include <type_traits>

namespace {

using namespace hy4_w8;

// One warp reduces a weight group and writes its chunks directly into the
// streaming layout. The loader needs no FP16 or FP32 staging matrices.
template <int GroupSize>
__global__ void pack_groups(
    const half* input, uint8_t* output, int n, int k,
    int64_t batch_stride, int64_t row_stride, int64_t col_stride) {
  const int n_pad = padded_n(n);
  const int count = groups(k, GroupSize);
  const int group_row = blockIdx.x * 4 + threadIdx.x / 32;
  if (group_row >= n_pad * count) return;
  const int group = group_row % count;
  const int row = group_row / count;
  const int lane = threadIdx.x & 31;
  const int col = group * GroupSize + lane * 4;
  const int chunk = col / 16;

  float values[4] = {};
  float maximum = 0.0f;
  if (lane < GroupSize / 4 && row < n && col < k) {
    const half* src = input + blockIdx.y * batch_stride + row * row_stride + col * col_stride;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      values[i] = __half2float(src[i * col_stride]);
      maximum = fmaxf(maximum, fabsf(values[i]));
    }
  }
#pragma unroll
  for (int stride = 16; stride > 0; stride >>= 1) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, stride));
  }
  const half scale = __float2half_rn(__fdiv_rn(maximum, 127.0f));
  const half nonzero = __half_as_ushort(scale) ? scale : __ushort_as_half(1);
  const float scale_f = __half2float(nonzero);
  uint8_t* matrix = output + blockIdx.y * matrix_bytes(n, k, GroupSize);
  if (lane == 0) {
    auto* scales = reinterpret_cast<half*>(matrix + n_pad * k);
    scales[(row / 8 * count + group) * 8 + row % 8] = nonzero;
  }
  if (lane < GroupSize / 4 && col < k) {
    uint32_t packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int q = __float2int_rn(__fdiv_rn(values[i], scale_f));
      packed |= static_cast<uint32_t>(min(max(q, -127), 127) + 128) << (8 * i);
    }
    auto* dest = reinterpret_cast<uint32_t*>(matrix);
    dest[((row / 8 * (k / 16) + chunk) * 8 + row % 8) * 4 + lane % 4] = packed;
  }
}

template <int GroupSize>
at::Tensor pack_fp16_group(const at::Tensor& weight) {
  TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kHalf &&
              (weight.dim() == 2 || weight.dim() == 3) &&
              weight.size(-2) > 0 && weight.size(-1) > 0 &&
              weight.size(-1) % 16 == 0,
              "Unsupported Hy4 W8 pack shape or dtype");
  const c10::cuda::CUDAGuard guard(weight.device());
  auto shape = weight.sizes().vec();
  const int n = weight.size(-2);
  const int k = weight.size(-1);
  const int batch = weight.dim() == 3 ? weight.size(0) : 1;
  shape[shape.size() - 2] = padded_n(n);
  shape.back() = k + 2 * groups(k, GroupSize);
  auto out = at::empty(shape, weight.options().dtype(at::kByte));
  if (batch > 0) {
    const int count = padded_n(n) * groups(k, GroupSize);
    const auto stream = at::cuda::getCurrentCUDAStream();
    pack_groups<GroupSize><<<dim3((count + 3) / 4, batch), 128, 0, stream>>>(
        reinterpret_cast<const half*>(weight.const_data_ptr<at::Half>()),
        out.mutable_data_ptr<uint8_t>(), n, k,
        weight.dim() == 3 ? weight.stride(0) : 0, weight.stride(-2), weight.stride(-1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

at::Tensor pack_fp16_grouped(const at::Tensor& weight, int64_t group_size) {
  switch (group_size) {
    case 32: return pack_fp16_group<32>(weight);
    case 64: return pack_fp16_group<64>(weight);
    case 128: return pack_fp16_group<128>(weight);
    default: TORCH_CHECK(false, "Unsupported Hy4 W8 group size");
  }
}

struct FusedScratch {
  int32_t* counters = nullptr;
  int counter_cap = 0;
  float* partial = nullptr;
  int64_t partial_cap = 0;
};

FusedScratch& get_fused_scratch(int device_idx, int need_tiles, int64_t need_floats,
                                cudaStream_t stream, bool& ready) {
  static FusedScratch table[16];
  FusedScratch& s = table[device_idx & 15];
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  if (s.counter_cap < need_tiles) {
    if (capturing) {
      ready = false;
      return s;
    }
    const int new_cap = need_tiles < 4096 ? 4096 : ((need_tiles + 1023) & ~1023);
    if (s.counters) cudaFree(s.counters);
    C10_CUDA_CHECK(cudaMalloc(&s.counters, static_cast<size_t>(new_cap) * sizeof(int32_t)));
    C10_CUDA_CHECK(cudaMemset(s.counters, 0, static_cast<size_t>(new_cap) * sizeof(int32_t)));
    s.counter_cap = new_cap;
  }
  if (s.partial_cap < need_floats) {
    if (capturing) {
      ready = false;
      return s;
    }
    const int64_t min_floats = 2 * 1024 * 1024;  // 8 MB covers all Hy4 decode/verify shapes
    const int64_t new_cap = need_floats < min_floats ? min_floats : need_floats;
    if (s.partial) cudaFree(s.partial);
    C10_CUDA_CHECK(cudaMalloc(&s.partial, static_cast<size_t>(new_cap) * sizeof(float)));
    s.partial_cap = new_cap;
  }
  ready = true;
  return s;
}

template <bool SplitK, int GroupSize, typename Output, bool FusedFinish = false, int RB = 1>
__global__ void __launch_bounds__(128) w8_project(
    const half* input, const uint8_t* packed, Output* output, float* partial,
    int32_t* counters, int m, int n, int k) {
  const int batch = blockIdx.z;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int tile = blockIdx.x * 4 + quad;
  const int col_tiles = padded_n(n) / 8;
  const int split = blockIdx.y * 4 + warp;
  const int chunks = k / 16;
  const int splits = SplitK ? gridDim.y * 4 : 4;
  const int begin = chunks * split / splits;
  const int end = chunks * (split + 1) / splits;
  float acc[RB][8] = {};
  warp_project<RB, false, false, GroupSize>(
      input + batch * m * k, packed + batch * matrix_bytes(n, k, GroupSize),
      m, n, k, min(tile, col_tiles - 1), begin, end, end - begin, acc);

  __shared__ float red[4][RB * 8][32];
  if (tile < col_tiles) {
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        red[warp][rb * 8 + acc_row(i, lane)][quad * 8 + acc_col(i, lane)] = acc[rb][i];
      }
    }
  }
  __syncthreads();
  const int local_col = threadIdx.x & 31;
  const int col = blockIdx.x * 32 + local_col;
  if constexpr (SplitK && FusedFinish) {
    const int tile_idx = batch * gridDim.x + blockIdx.x;
    const int64_t tile_base =
        static_cast<int64_t>(tile_idx) * gridDim.y * m * 32;
    if (col < n) {
      for (int row = warp; row < m; row += 4) {
        float sum = red[0][row][local_col] + red[1][row][local_col]
                  + red[2][row][local_col] + red[3][row][local_col];
        partial[tile_base + (blockIdx.y * m + row) * 32 + local_col] = sum;
      }
    }
    __threadfence();
    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
      const int done = atomicAdd(&counters[tile_idx], 1) + 1;
      is_last = (done == gridDim.y) ? 1 : 0;
      if (is_last) {
        counters[tile_idx] = 0;
      }
    }
    __syncthreads();
    if (is_last && col < n) {
      for (int row = warp; row < m; row += 4) {
        float total = __ldcg(&partial[tile_base + row * 32 + local_col]);
        for (int s = 1; s < gridDim.y; ++s) {
          total += __ldcg(&partial[tile_base + (s * m + row) * 32 + local_col]);
        }
        output[(batch * m + row) * n + col] = static_cast<Output>(total);
      }
    }
  } else {
    if (col >= n) return;
    for (int row = warp; row < m; row += 4) {
      float sum = red[0][row][local_col] + red[1][row][local_col]
                + red[2][row][local_col] + red[3][row][local_col];
      const int offset = (batch * m + row) * n + col;
      if constexpr (!SplitK) {
        output[offset] = static_cast<Output>(sum);
      } else {
        partial[blockIdx.y * gridDim.z * m * n + offset] = sum;
      }
    }
  }
}

template <typename Output>
__global__ void finish(const float* partial, Output* output, int count, int splits) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  float sum = partial[idx];
  for (int s = 1; s < splits; ++s) sum += partial[s * count + idx];
  output[idx] = static_cast<Output>(sum);
}

template <bool SplitK, int GroupSize>
__global__ void __launch_bounds__(128) w8_project_cond(
    const half* input, const uint8_t* packed, half* output, float* partial,
    int m, int n, int k,
    const half* conf_logits, int slot_idx, float logit_thresh) {
#pragma unroll
  for (int j = 0; j <= 4; ++j) {
    if (j <= slot_idx && __half2float(__ldg(conf_logits + j)) < logit_thresh) {
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int tile = blockIdx.x * 4 + quad;
  const int col_tiles = padded_n(n) / 8;
  const int split = blockIdx.y * 4 + warp;
  const int chunks = k / 16;
  const int splits = SplitK ? gridDim.y * 4 : 4;
  const int begin = chunks * split / splits;
  const int end = chunks * (split + 1) / splits;
  float acc[1][8] = {};
  warp_project<1, false, false, GroupSize>(
      input, packed, m, n, k, min(tile, col_tiles - 1), begin, end, end - begin, acc);
  __shared__ float red[4][8][32];
  if (tile < col_tiles) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      red[warp][acc_row(i, lane)][quad * 8 + acc_col(i, lane)] = acc[0][i];
    }
  }
  __syncthreads();
  const int local_col = threadIdx.x & 31;
  const int col = blockIdx.x * 32 + local_col;
  if (col >= n) return;
  for (int row = warp; row < m; row += 4) {
    float sum = red[0][row][local_col] + red[1][row][local_col]
              + red[2][row][local_col] + red[3][row][local_col];
    const int offset = row * n + col;
    if constexpr (!SplitK) {
      output[offset] = static_cast<half>(sum);
    } else {
      partial[blockIdx.y * m * n + offset] = sum;
    }
  }
}

__global__ void finish_cond(
    const float* partial, half* output, int count, int splits,
    const half* conf_logits, int slot_idx, float logit_thresh) {
#pragma unroll
  for (int j = 0; j <= 4; ++j) {
    if (j <= slot_idx && __half2float(__ldg(conf_logits + j)) < logit_thresh) {
      return;
    }
  }
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  float sum = partial[idx];
  for (int s = 1; s < splits; ++s) sum += partial[s * count + idx];
  output[idx] = static_cast<half>(sum);
}

// 1-pass coalesced unpack matching w8.unpack() bit-for-bit.
template <int GroupSize>
__global__ void unpack_groups(
    const uint8_t* __restrict__ packed, half* __restrict__ output, int n, int k) {
  const int n_pad = padded_n(n);
  const int num_chunks = k / 16;
  const int num_groups = groups(k, GroupSize);
  const int64_t total_chunks = static_cast<int64_t>(n_pad) * num_chunks;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_chunks) return;
  const int batch = blockIdx.y;
  const int row_in_tile = static_cast<int>(idx & 7);
  const int tile_chunk = static_cast<int>(idx >> 3);
  const int chunk = tile_chunk % num_chunks;
  const int tile = tile_chunk / num_chunks;
  const int row = tile * 8 + row_in_tile;
  if (row >= n) return;
  const uint8_t* matrix =
      packed + static_cast<int64_t>(batch) * matrix_bytes(n, k, GroupSize);
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(matrix) + idx);
  const int group = (chunk * 16) / GroupSize;
  const auto* scales =
      reinterpret_cast<const uint16_t*>(matrix + static_cast<int64_t>(n_pad) * k);
  const uint32_t s = __ldg(scales + (tile * num_groups + group) * 8 + row_in_tile);
  const uint32_t scale2 = s | (s << 16);
  uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
  dequant(raw.x, scale2, d0, d1);
  dequant(raw.y, scale2, d2, d3);
  dequant(raw.z, scale2, d4, d5);
  dequant(raw.w, scale2, d6, d7);
  half* dst = output + (static_cast<int64_t>(batch) * n + row) * k + chunk * 16;
  reinterpret_cast<uint4*>(dst)[0] = make_uint4(d0, d1, d2, d3);
  reinterpret_cast<uint4*>(dst)[1] = make_uint4(d4, d5, d6, d7);
}

template <int GroupSize>
at::Tensor unpack_fp16_group(const at::Tensor& packed, int64_t n, int64_t k) {
  TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kByte &&
              packed.is_contiguous() && (packed.dim() == 2 || packed.dim() == 3) &&
              n > 0 && k > 0 && k % 16 == 0,
              "Unsupported Hy4 W8 unpack shape or dtype");
  const int b = packed.dim() == 3 ? packed.size(0) : 1;
  TORCH_CHECK(packed.numel() == static_cast<int64_t>(b) * matrix_bytes(n, k, GroupSize),
              "Hy4 W8 unpack byte count mismatch");
  const c10::cuda::CUDAGuard guard(packed.device());
  auto out = packed.dim() == 3
      ? at::empty({b, n, k}, packed.options().dtype(at::kHalf))
      : at::empty({n, k}, packed.options().dtype(at::kHalf));
  if (b > 0) {
    const int64_t total_chunks = static_cast<int64_t>(padded_n(n)) * (k / 16);
    const int threads = 256;
    const dim3 grid(static_cast<unsigned>((total_chunks + threads - 1) / threads), b);
    const auto stream = at::cuda::getCurrentCUDAStream();
    unpack_groups<GroupSize><<<grid, threads, 0, stream>>>(
        packed.const_data_ptr<uint8_t>(),
        reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>()),
        static_cast<int>(n), static_cast<int>(k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

at::Tensor unpack_fp16_grouped(
    const at::Tensor& packed, int64_t n, int64_t k, int64_t group_size) {
  switch (group_size) {
    case 32: return unpack_fp16_group<32>(packed, n, k);
    case 64: return unpack_fp16_group<64>(packed, n, k);
    case 128: return unpack_fp16_group<128>(packed, n, k);
    default: TORCH_CHECK(false, "Unsupported Hy4 W8 unpack group size");
  }
}

at::Tensor unpack_fp16_meta(
    const at::Tensor& packed, int64_t n, int64_t k, int64_t) {
  if (packed.dim() == 3) {
    return at::empty({packed.size(0), n, k}, packed.options().dtype(at::kHalf));
  }
  return at::empty({n, k}, packed.options().dtype(at::kHalf));
}

// Coalesced streaming m=1 W8 LM-head tile argmax (1 warp = 1 tile of 8 rows,
// 32 lanes read 32 consecutive uint4s = 512 contiguous bytes per warp load).
// Optional GPU-side confidence early exit: if conf_logits != nullptr and any
// conf_logits[0..slot_idx] < logit_thresh, returns immediately in ~1.5 us.
template <int GroupSize>
__global__ void __launch_bounds__(128) w8_head_tile_max_m1(
    const half* __restrict__ input, const uint8_t* __restrict__ packed,
    float* __restrict__ tile_vals, int32_t* __restrict__ tile_cols,
    int n, int valid_n, int k,
    const half* __restrict__ conf_logits, int slot_idx, float logit_thresh) {
  if (conf_logits != nullptr) {
#pragma unroll
    for (int j = 0; j <= 4; ++j) {
      if (j <= slot_idx && __half2float(__ldg(conf_logits + j)) < logit_thresh) {
        return;
      }
    }
  }
  extern __shared__ half sx[];
  auto* sx4 = reinterpret_cast<uint4*>(sx);
  const auto* x4 = reinterpret_cast<const uint4*>(input);
  const int k8 = k >> 3;
  for (int i = threadIdx.x; i < k8; i += 128) {
    sx4[i] = x4[i];
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x * 4 + warp;
  const int num_tiles = padded_n(n) >> 3;
  if (tile >= num_tiles) return;

  const int r = lane & 7;
  const int sub = lane >> 3;  // 0..3 -> 4 consecutive chunks = 512B coalesced
  const int num_chunks = k >> 4;
  const int num_groups = groups(k, GroupSize);
  constexpr int group_chunks = GroupSize / 16;  // 8 for g128, 4 for g64

  const auto* w_u4 = reinterpret_cast<const uint4*>(packed) + static_cast<int64_t>(tile) * num_chunks * 8;
  const auto* scales =
      reinterpret_cast<const uint16_t*>(packed + static_cast<int64_t>(padded_n(n)) * k) +
      static_cast<int64_t>(tile) * num_groups * 8;

  float acc = 0.0f;
  for (int g = 0; g < num_groups; ++g) {
    const float sc = __half2float(__ushort_as_half(__ldg(scales + g * 8 + r)));
    float g_acc = 0.0f;
#pragma unroll
    for (int c_off = 0; c_off < group_chunks; c_off += 4) {
      const int c = g * group_chunks + c_off + sub;
      const uint4 raw = __ldcs(w_u4 + c * 8 + r);
      const uint4 xv0 = sx4[c * 2];
      const uint4 xv1 = sx4[c * 2 + 1];
      const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
      const uint32_t xh[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w = words[j];
        const uint32_t a = __byte_perm(w, 0x64646464u, 0x4140);
        const uint32_t b = __byte_perm(w, 0x64646464u, 0x4342);
        uint32_t d0, d1;
        asm("sub.f16x2 %0, %1, %2;" : "=r"(d0) : "r"(a), "r"(0x64806480));
        asm("sub.f16x2 %0, %1, %2;" : "=r"(d1) : "r"(b), "r"(0x64806480));
        const float2 w0 = __half22float2(*reinterpret_cast<const half2*>(&d0));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2*>(&d1));
        const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xh[2 * j]));
        const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xh[2 * j + 1]));
        g_acc = fmaf(w0.x, x0.x, g_acc);
        g_acc = fmaf(w0.y, x0.y, g_acc);
        g_acc = fmaf(w1.x, x1.x, g_acc);
        g_acc = fmaf(w1.y, x1.y, g_acc);
      }
    }
    acc = fmaf(g_acc, sc, acc);
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 16);
  acc += __shfl_xor_sync(0xffffffffu, acc, 8);

  const int col = tile * 8 + r;
  float best_v = col < valid_n ? acc : -INFINITY;
  int best_c = col < valid_n ? col : valid_n;
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    const int oc = __shfl_xor_sync(0xffffffffu, best_c, off);
    if (ov > best_v || (ov == best_v && oc < best_c)) {
      best_v = ov;
      best_c = oc;
    }
  }
  if (lane == 0) {
    tile_vals[tile] = best_v;
    tile_cols[tile] = best_c;
  }
}

__global__ void w8_head_reduce_top1_cond(
    const float* tile_vals, const int32_t* tile_cols, float* out_pair,
    int tiles, int vocab_start,
    const half* __restrict__ conf_logits, int slot_idx, float logit_thresh) {
  if (conf_logits != nullptr) {
#pragma unroll
    for (int j = 0; j <= 4; ++j) {
      if (j <= slot_idx && __half2float(__ldg(conf_logits + j)) < logit_thresh) {
        if (threadIdx.x == 0) {
          out_pair[blockIdx.x * 2 + 0] = 0.0f;
          out_pair[blockIdx.x * 2 + 1] = 0.0f;
        }
        return;
      }
    }
  }
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float v = -INFINITY;
  int c = 0x7fffffff;
  const float* rv = tile_vals + row * tiles;
  const int32_t* rc = tile_cols + row * tiles;
  for (int i = tid; i < tiles; i += blockDim.x) {
    const float iv = rv[i];
    const int ic = rc[i];
    if (iv > v || (iv == v && ic < c)) {
      v = iv;
      c = ic;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, off);
    const int oc = __shfl_xor_sync(0xffffffffu, c, off);
    if (ov > v || (ov == v && oc < c)) {
      v = ov;
      c = oc;
    }
  }
  __shared__ float sv[8];
  __shared__ int sc[8];
  if (lane == 0) {
    sv[warp] = v;
    sc[warp] = c;
  }
  __syncthreads();
  if (warp == 0) {
    v = lane < 8 ? sv[lane] : -INFINITY;
    c = lane < 8 ? sc[lane] : 0x7fffffff;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int oc = __shfl_xor_sync(0xffffffffu, c, off);
      if (ov > v || (ov == v && oc < c)) {
        v = ov;
        c = oc;
      }
    }
    if (lane == 0) {
      out_pair[row * 2 + 0] = v;
      out_pair[row * 2 + 1] = static_cast<float>(vocab_start + c);
    }
  }
}

// Coalesced streaming small-M (M=2,3,4) W8 LM-head tile argmax.
// Reads each 512B weight chunk ONCE across all M rows (sx[M * k] in SMEM).
template <int GroupSize, int M>
__global__ void __launch_bounds__(128) w8_head_tile_max_small_m(
    const half* __restrict__ input, const uint8_t* __restrict__ packed,
    float* __restrict__ tile_vals, int32_t* __restrict__ tile_cols,
    int n, int valid_n, int k) {
  extern __shared__ half sx[];
  auto* sx4 = reinterpret_cast<uint4*>(sx);
  const auto* x4 = reinterpret_cast<const uint4*>(input);
  const int total_u4 = (M * k) >> 3;
  for (int i = threadIdx.x; i < total_u4; i += 128) {
    sx4[i] = x4[i];
  }
  __syncthreads();

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int tile = blockIdx.x * 4 + warp;
  const int num_tiles = padded_n(n) >> 3;
  if (tile >= num_tiles) return;

  const int r = lane & 7;
  const int sub = lane >> 3;
  const int num_chunks = k >> 4;
  const int k8 = k >> 3;
  const int num_groups = groups(k, GroupSize);
  constexpr int group_chunks = GroupSize / 16;

  const auto* w_u4 = reinterpret_cast<const uint4*>(packed) + static_cast<int64_t>(tile) * num_chunks * 8;
  const auto* scales =
      reinterpret_cast<const uint16_t*>(packed + static_cast<int64_t>(padded_n(n)) * k) +
      static_cast<int64_t>(tile) * num_groups * 8;

  float acc[M];
#pragma unroll
  for (int row = 0; row < M; ++row) acc[row] = 0.0f;

  for (int g = 0; g < num_groups; ++g) {
    const float sc = __half2float(__ushort_as_half(__ldg(scales + g * 8 + r)));
    float g_acc[M];
#pragma unroll
    for (int row = 0; row < M; ++row) g_acc[row] = 0.0f;
#pragma unroll
    for (int c_off = 0; c_off < group_chunks; c_off += 4) {
      const int c = g * group_chunks + c_off + sub;
      const uint4 raw = __ldcs(w_u4 + c * 8 + r);
      const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
      float2 w0a[4], w1a[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wv = words[j];
        const uint32_t a = __byte_perm(wv, 0x64646464u, 0x4140);
        const uint32_t b = __byte_perm(wv, 0x64646464u, 0x4342);
        uint32_t d0, d1;
        asm("sub.f16x2 %0, %1, %2;" : "=r"(d0) : "r"(a), "r"(0x64806480));
        asm("sub.f16x2 %0, %1, %2;" : "=r"(d1) : "r"(b), "r"(0x64806480));
        w0a[j] = __half22float2(*reinterpret_cast<const half2*>(&d0));
        w1a[j] = __half22float2(*reinterpret_cast<const half2*>(&d1));
      }
#pragma unroll
      for (int row = 0; row < M; ++row) {
        const uint4 xv0 = sx4[row * k8 + c * 2];
        const uint4 xv1 = sx4[row * k8 + c * 2 + 1];
        const uint32_t xh[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 x0 = __half22float2(*reinterpret_cast<const half2*>(&xh[2 * j]));
          const float2 x1 = __half22float2(*reinterpret_cast<const half2*>(&xh[2 * j + 1]));
          g_acc[row] = fmaf(w0a[j].x, x0.x, g_acc[row]);
          g_acc[row] = fmaf(w0a[j].y, x0.y, g_acc[row]);
          g_acc[row] = fmaf(w1a[j].x, x1.x, g_acc[row]);
          g_acc[row] = fmaf(w1a[j].y, x1.y, g_acc[row]);
        }
      }
    }
#pragma unroll
    for (int row = 0; row < M; ++row) {
      acc[row] = fmaf(g_acc[row], sc, acc[row]);
    }
  }

  const int col = tile * 8 + r;
#pragma unroll
  for (int row = 0; row < M; ++row) {
    float v = acc[row];
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    float best_v = col < valid_n ? v : -INFINITY;
    int best_c = col < valid_n ? col : valid_n;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
      const int oc = __shfl_xor_sync(0xffffffffu, best_c, off);
      if (ov > best_v || (ov == best_v && oc < best_c)) {
        best_v = ov;
        best_c = oc;
      }
    }
    if (lane == 0) {
      tile_vals[row * num_tiles + tile] = best_v;
      tile_cols[row * num_tiles + tile] = best_c;
    }
  }
}

// Fused W8 LM-head tile argmax + 1-CTA final reduction -> [m, 2] FP32 (val, global_idx).
template <int GroupSize, int RB = 1>
__global__ void __launch_bounds__(128) w8_head_tile_max(
    const half* input, const uint8_t* packed, float* tile_vals, int32_t* tile_cols,
    int m, int n, int valid_n, int k) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int tile = blockIdx.x * 4 + quad;
  const int col_tiles = padded_n(n) / 8;
  const int chunks = k / 16;
  const int begin = chunks * warp / 4;
  const int end = chunks * (warp + 1) / 4;
  float acc[RB][8] = {};
  warp_project<RB, false, false, GroupSize>(
      input, packed, m, n, k, min(tile, col_tiles - 1), begin, end, end - begin, acc);

  __shared__ float red[4][RB * 8][32];
  if (tile < col_tiles) {
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        red[warp][rb * 8 + acc_row(i, lane)][quad * 8 + acc_col(i, lane)] = acc[rb][i];
      }
    }
  }
  __syncthreads();
  const int local_col = threadIdx.x & 31;
  const int col = blockIdx.x * 32 + local_col;
  for (int row = warp; row < m; row += 4) {
    float v = -INFINITY;
    int c = valid_n;
    if (col < valid_n) {
      v = red[0][row][local_col] + red[1][row][local_col]
        + red[2][row][local_col] + red[3][row][local_col];
      c = col;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int oc = __shfl_xor_sync(0xffffffffu, c, off);
      if (ov > v || (ov == v && oc < c)) {
        v = ov;
        c = oc;
      }
    }
    if (local_col == 0) {
      const int out_idx = row * gridDim.x + blockIdx.x;
      tile_vals[out_idx] = v;
      tile_cols[out_idx] = c;
    }
  }
}

__global__ void w8_head_reduce_top1(
    const float* tile_vals, const int32_t* tile_cols, float* out_pair,
    int tiles, int vocab_start) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  float v = -INFINITY;
  int c = 0x7fffffff;
  const float* rv = tile_vals + row * tiles;
  const int32_t* rc = tile_cols + row * tiles;
  for (int i = tid; i < tiles; i += blockDim.x) {
    const float iv = rv[i];
    const int ic = rc[i];
    if (iv > v || (iv == v && ic < c)) {
      v = iv;
      c = ic;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, off);
    const int oc = __shfl_xor_sync(0xffffffffu, c, off);
    if (ov > v || (ov == v && oc < c)) {
      v = ov;
      c = oc;
    }
  }
  __shared__ float sv[8];
  __shared__ int sc[8];
  if (lane == 0) {
    sv[warp] = v;
    sc[warp] = c;
  }
  __syncthreads();
  if (warp == 0) {
    v = lane < 8 ? sv[lane] : -INFINITY;
    c = lane < 8 ? sc[lane] : 0x7fffffff;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, off);
      const int oc = __shfl_xor_sync(0xffffffffu, c, off);
      if (ov > v || (ov == v && oc < c)) {
        v = ov;
        c = oc;
      }
    }
    if (lane == 0) {
      out_pair[row * 2 + 0] = v;
      out_pair[row * 2 + 1] = static_cast<float>(vocab_start + c);
    }
  }
}

template <int GroupSize>
at::Tensor head_top1_pair_group(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t valid_n, int64_t vocab_start) {
  TORCH_CHECK(x.dim() == 2);
  const int m = x.size(0);
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.device() == w.device() &&
              x.scalar_type() == at::kHalf && w.scalar_type() == at::kByte &&
              x.is_contiguous() && w.is_contiguous() &&
              x.storage_offset() % 8 == 0 && w.storage_offset() % 16 == 0 &&
              m >= 1 && m <= 64 && n > 0 && valid_n > 0 && valid_n <= n &&
              k > 0 && k % 16 == 0 && w.numel() == matrix_bytes(n, k, GroupSize),
              "Unsupported Hy4 W8 head top1 pair");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto out_pair = at::empty({m, 2}, x.options().dtype(at::kFloat));
  if (m == 1 && k <= 16384 && (k % GroupSize == 0)) {
    const int num_tiles = padded_n(static_cast<int>(n)) >> 3;
    const int blocks = (num_tiles + 3) / 4;
    auto tile_vals = at::empty({1, num_tiles}, x.options().dtype(at::kFloat));
    auto tile_cols = at::empty({1, num_tiles}, x.options().dtype(at::kInt));
    w8_head_tile_max_m1<GroupSize><<<dim3(blocks, 1, 1), 128, static_cast<size_t>(k) * sizeof(half), stream>>>(
        reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
        w.const_data_ptr<uint8_t>(),
        tile_vals.mutable_data_ptr<float>(),
        tile_cols.mutable_data_ptr<int32_t>(),
        static_cast<int>(n), static_cast<int>(valid_n), k,
        nullptr, 0, -INFINITY);
    w8_head_reduce_top1<<<1, 256, 0, stream>>>(
        tile_vals.const_data_ptr<float>(),
        tile_cols.const_data_ptr<int32_t>(),
        out_pair.mutable_data_ptr<float>(),
        num_tiles, static_cast<int>(vocab_start));
  } else if (m >= 2 && m <= 4 && k <= 4096 && (k % GroupSize == 0)) {
    const int num_tiles = padded_n(static_cast<int>(n)) >> 3;
    const int blocks = (num_tiles + 3) / 4;
    auto tile_vals = at::empty({m, num_tiles}, x.options().dtype(at::kFloat));
    auto tile_cols = at::empty({m, num_tiles}, x.options().dtype(at::kInt));
    const size_t smem = static_cast<size_t>(m) * k * sizeof(half);
    if (m == 2) {
      w8_head_tile_max_small_m<GroupSize, 2><<<dim3(blocks, 1, 1), 128, smem, stream>>>(
          reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
          w.const_data_ptr<uint8_t>(),
          tile_vals.mutable_data_ptr<float>(),
          tile_cols.mutable_data_ptr<int32_t>(),
          static_cast<int>(n), static_cast<int>(valid_n), k);
    } else if (m == 3) {
      w8_head_tile_max_small_m<GroupSize, 3><<<dim3(blocks, 1, 1), 128, smem, stream>>>(
          reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
          w.const_data_ptr<uint8_t>(),
          tile_vals.mutable_data_ptr<float>(),
          tile_cols.mutable_data_ptr<int32_t>(),
          static_cast<int>(n), static_cast<int>(valid_n), k);
    } else {
      w8_head_tile_max_small_m<GroupSize, 4><<<dim3(blocks, 1, 1), 128, smem, stream>>>(
          reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
          w.const_data_ptr<uint8_t>(),
          tile_vals.mutable_data_ptr<float>(),
          tile_cols.mutable_data_ptr<int32_t>(),
          static_cast<int>(n), static_cast<int>(valid_n), k);
    }
    w8_head_reduce_top1<<<m, 256, 0, stream>>>(
        tile_vals.const_data_ptr<float>(),
        tile_cols.const_data_ptr<int32_t>(),
        out_pair.mutable_data_ptr<float>(),
        num_tiles, static_cast<int>(vocab_start));
  } else {
    const int tiles = (static_cast<int>(valid_n) + 31) / 32;
    auto tile_vals = at::empty({m, tiles}, x.options().dtype(at::kFloat));
    auto tile_cols = at::empty({m, tiles}, x.options().dtype(at::kInt));
    const half* xptr = reinterpret_cast<const half*>(x.const_data_ptr<at::Half>());
    float* tv_ptr = tile_vals.mutable_data_ptr<float>();
    int32_t* tc_ptr = tile_cols.mutable_data_ptr<int32_t>();
    for (int r0 = 0; r0 < m; r0 += 24) {
      const int rm = std::min(24, m - r0);
      if (rm <= 8) {
        w8_head_tile_max<GroupSize, 1><<<dim3(tiles, 1, 1), 128, 0, stream>>>(
            xptr + static_cast<int64_t>(r0) * k, w.const_data_ptr<uint8_t>(),
            tv_ptr + static_cast<int64_t>(r0) * tiles,
            tc_ptr + static_cast<int64_t>(r0) * tiles,
            rm, static_cast<int>(n), static_cast<int>(valid_n), k);
      } else if (rm <= 16) {
        w8_head_tile_max<GroupSize, 2><<<dim3(tiles, 1, 1), 128, 0, stream>>>(
            xptr + static_cast<int64_t>(r0) * k, w.const_data_ptr<uint8_t>(),
            tv_ptr + static_cast<int64_t>(r0) * tiles,
            tc_ptr + static_cast<int64_t>(r0) * tiles,
            rm, static_cast<int>(n), static_cast<int>(valid_n), k);
      } else {
        w8_head_tile_max<GroupSize, 3><<<dim3(tiles, 1, 1), 128, 0, stream>>>(
            xptr + static_cast<int64_t>(r0) * k, w.const_data_ptr<uint8_t>(),
            tv_ptr + static_cast<int64_t>(r0) * tiles,
            tc_ptr + static_cast<int64_t>(r0) * tiles,
            rm, static_cast<int>(n), static_cast<int>(valid_n), k);
      }
    }
    w8_head_reduce_top1<<<m, 256, 0, stream>>>(
        tv_ptr, tc_ptr, out_pair.mutable_data_ptr<float>(),
        tiles, static_cast<int>(vocab_start));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_pair;
}

template <int GroupSize>
at::Tensor head_top1_pair_cond_group(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t valid_n, int64_t vocab_start,
    const at::Tensor& conf_logits, int64_t slot_idx, double logit_thresh) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) == 1);
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.device() == w.device() &&
              x.scalar_type() == at::kHalf && w.scalar_type() == at::kByte &&
              x.is_contiguous() && w.is_contiguous() &&
              conf_logits.is_cuda() && conf_logits.scalar_type() == at::kHalf &&
              conf_logits.is_contiguous() && conf_logits.numel() > slot_idx &&
              slot_idx >= 0 && slot_idx <= 4 &&
              k > 0 && k <= 16384 && (k % GroupSize == 0) &&
              w.numel() == matrix_bytes(n, k, GroupSize),
              "Unsupported Hy4 W8 conditional head top1 pair");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int num_tiles = padded_n(static_cast<int>(n)) >> 3;
  const int blocks = (num_tiles + 3) / 4;
  auto tile_vals = at::empty({1, num_tiles}, x.options().dtype(at::kFloat));
  auto tile_cols = at::empty({1, num_tiles}, x.options().dtype(at::kInt));
  auto out_pair = at::empty({1, 2}, x.options().dtype(at::kFloat));
  const auto* cptr = reinterpret_cast<const half*>(conf_logits.const_data_ptr<at::Half>());
  const float thresh = static_cast<float>(logit_thresh);
  w8_head_tile_max_m1<GroupSize><<<dim3(blocks, 1, 1), 128, static_cast<size_t>(k) * sizeof(half), stream>>>(
      reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
      w.const_data_ptr<uint8_t>(),
      tile_vals.mutable_data_ptr<float>(),
      tile_cols.mutable_data_ptr<int32_t>(),
      static_cast<int>(n), static_cast<int>(valid_n), k,
      cptr, static_cast<int>(slot_idx), thresh);
  w8_head_reduce_top1_cond<<<1, 256, 0, stream>>>(
      tile_vals.const_data_ptr<float>(),
      tile_cols.const_data_ptr<int32_t>(),
      out_pair.mutable_data_ptr<float>(),
      num_tiles, static_cast<int>(vocab_start),
      cptr, static_cast<int>(slot_idx), thresh);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_pair;
}

at::Tensor head_top1_pair_cond(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t valid_n,
    int64_t group_size, int64_t vocab_start,
    const at::Tensor& conf_logits, int64_t slot_idx, double logit_thresh) {
  switch (group_size) {
    case 64: return head_top1_pair_cond_group<64>(x, w, n, valid_n, vocab_start, conf_logits, slot_idx, logit_thresh);
    case 128: return head_top1_pair_cond_group<128>(x, w, n, valid_n, vocab_start, conf_logits, slot_idx, logit_thresh);
    default: TORCH_CHECK(false, "Unsupported Hy4 W8 head group size");
  }
}

at::Tensor head_top1_pair_cond_meta(
    const at::Tensor& x, const at::Tensor&, int64_t, int64_t, int64_t, int64_t,
    const at::Tensor&, int64_t, double) {
  return at::empty({x.size(0), 2}, x.options().dtype(at::kFloat));
}

at::Tensor head_top1_pair(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t valid_n,
    int64_t group_size, int64_t vocab_start) {
  switch (group_size) {
    case 64: return head_top1_pair_group<64>(x, w, n, valid_n, vocab_start);
    case 128: return head_top1_pair_group<128>(x, w, n, valid_n, vocab_start);
    default: TORCH_CHECK(false, "Unsupported Hy4 W8 head group size");
  }
}

at::Tensor head_top1_pair_meta(
    const at::Tensor& x, const at::Tensor&, int64_t, int64_t, int64_t, int64_t) {
  return at::empty({x.size(0), 2}, x.options().dtype(at::kFloat));
}

template <int GroupSize, bool FloatOutput = false>
at::Tensor projection_group(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t override_splits,
    bool fused_finish = false) {
  TORCH_CHECK(x.dim() == 2 || x.dim() == 3);
  const int b = x.dim() == 3 ? x.size(0) : 1;
  const int m = x.size(-2);
  const int k = x.size(-1);
  TORCH_CHECK(x.is_cuda() && x.device() == w.device() &&
              x.scalar_type() == at::kHalf && w.scalar_type() == at::kByte &&
              x.is_contiguous() && w.is_contiguous() &&
              x.storage_offset() % 8 == 0 && w.storage_offset() % 16 == 0 &&
              m >= 1 && m <= (b == 1 ? 64 : 24) && n > 0 && k > 0 && k % 16 == 0 &&
              w.numel() == b * matrix_bytes(n, k, GroupSize),
              "Unsupported Hy4 W8 projection");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto options = x.options().dtype(FloatOutput ? at::kFloat : at::kHalf);
  auto out = x.dim() == 3 ? at::empty({b, m, n}, options)
                          : at::empty({m, n}, options);
  const auto* in = reinterpret_cast<const half*>(x.const_data_ptr<at::Half>());
  const auto* packed = w.const_data_ptr<uint8_t>();
  using Output = std::conditional_t<FloatOutput, float, half>;
  auto* result = reinterpret_cast<Output*>(out.mutable_data_ptr());
  const int tiles = (n + 31) / 32;
  TORCH_CHECK(override_splits >= 0 && override_splits <= 16);
  // Use the same split count for all small batches, including DFly verify.
  int splits = static_cast<int>(override_splits);
  if (splits == 0) {
    if (k >= 1536 || (k >= 1024 && tiles * b < 80)) {
      splits = 8;
    } else {
      splits = k >= 512 ? 4 : 1;
    }
  }
  auto launch_proj = [&]<int RB>(const half* in_p, Output* out_p, int rm) {
    if (splits > 1) {
      if (fused_finish) {
        const int need_tiles = b * tiles;
        const int64_t need_floats = static_cast<int64_t>(need_tiles) * splits * rm * 32;
        bool ready = false;
        FusedScratch& scratch = get_fused_scratch(
            x.device().index(), need_tiles, need_floats, stream, ready);
        if (ready) {
          w8_project<true, GroupSize, Output, true, RB><<<dim3(tiles, splits, b), 128, 0, stream>>>(
              in_p, packed, out_p, scratch.partial, scratch.counters, rm, n, k);
          return;
        }
      }
      const int count = b * rm * n;
      auto scratch = at::empty({splits, count}, x.options().dtype(at::kFloat));
      auto* partial = scratch.mutable_data_ptr<float>();
      w8_project<true, GroupSize, Output, false, RB><<<dim3(tiles, splits, b), 128, 0, stream>>>(
          in_p, packed, out_p, partial, nullptr, rm, n, k);
      finish<Output><<<(count + 127) / 128, 128, 0, stream>>>(partial, out_p, count, splits);
    } else {
      w8_project<false, GroupSize, Output, false, RB><<<dim3(tiles, 1, b), 128, 0, stream>>>(
          in_p, packed, out_p, nullptr, nullptr, rm, n, k);
    }
  };
  for (int r0 = 0; r0 < m; r0 += 24) {
    const int rm = std::min(24, m - r0);
    const half* in_r = in + static_cast<int64_t>(r0) * k;
    Output* out_r = result + static_cast<int64_t>(r0) * n;
    if (rm <= 8) launch_proj.template operator()<1>(in_r, out_r, rm);
    else if (rm <= 16) launch_proj.template operator()<2>(in_r, out_r, rm);
    else launch_proj.template operator()<3>(in_r, out_r, rm);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor projection_grouped(
    const at::Tensor& x, const at::Tensor& w, int64_t n,
    int64_t group_size, int64_t override_splits, bool fused_finish = false) {
  switch (group_size) {
    case 32: return projection_group<32>(x, w, n, override_splits, fused_finish);
    case 64: return projection_group<64>(x, w, n, override_splits, fused_finish);
    case 128: return projection_group<128>(x, w, n, override_splits, fused_finish);
    default: TORCH_CHECK(false, "Unsupported Hy4 W8 group size");
  }
}

at::Tensor head_projection(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t group_size) {
  // The vocab shard supplies ample N tiles, so skip the split-K staging.
  switch (group_size) {
    case 64: return projection_group<64, true>(x, w, n, 1, false);
    case 128: return projection_group<128, true>(x, w, n, 1, false);
    default: TORCH_CHECK(false, "Unsupported Hy4 W8 head group size");
  }
}

at::Tensor head_projection_meta(
    const at::Tensor& x, const at::Tensor&, int64_t n, int64_t) {
  auto shape = x.sizes().vec();
  shape.back() = n;
  return at::empty(shape, x.options().dtype(at::kFloat));
}

at::Tensor projection_meta(
    const at::Tensor& x, const at::Tensor&, int64_t n, int64_t, bool) {
  auto shape = x.sizes().vec();
  shape.back() = n;
  return at::empty(shape, x.options());
}

at::Tensor projection_meta_grouped(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t, int64_t splits,
    bool fused_finish) {
  return projection_meta(x, w, n, splits, fused_finish);
}

template <int GroupSize>
at::Tensor projection_cond_group(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t override_splits,
    const at::Tensor& conf_logits, int64_t slot_idx, double logit_thresh) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) == 1);
  const int m = 1;
  const int k = static_cast<int>(x.size(1));
  TORCH_CHECK(x.is_cuda() && x.device() == w.device() &&
              x.scalar_type() == at::kHalf && w.scalar_type() == at::kByte &&
              x.is_contiguous() && w.is_contiguous() &&
              conf_logits.is_cuda() && conf_logits.scalar_type() == at::kHalf &&
              conf_logits.is_contiguous() && conf_logits.numel() > slot_idx &&
              slot_idx >= 0 && slot_idx <= 4 &&
              k > 0 && k % 16 == 0 && w.numel() == matrix_bytes(n, k, GroupSize));
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto out = at::empty({1, n}, x.options().dtype(at::kHalf));
  const auto* in = reinterpret_cast<const half*>(x.const_data_ptr<at::Half>());
  const auto* packed = w.const_data_ptr<uint8_t>();
  auto* result = reinterpret_cast<half*>(out.mutable_data_ptr<at::Half>());
  const auto* cptr = reinterpret_cast<const half*>(conf_logits.const_data_ptr<at::Half>());
  const float thresh = static_cast<float>(logit_thresh);
  const int tiles = (static_cast<int>(n) + 31) / 32;
  int splits = static_cast<int>(override_splits);
  if (splits == 0) {
    if (k >= 1536 || (k >= 1024 && tiles < 80)) splits = 8;
    else splits = k >= 512 ? 4 : 1;
  }
  if (splits > 1) {
    const int count = static_cast<int>(n);
    auto scratch = at::empty({splits, count}, x.options().dtype(at::kFloat));
    auto* partial = scratch.mutable_data_ptr<float>();
    w8_project_cond<true, GroupSize><<<dim3(tiles, splits, 1), 128, 0, stream>>>(
        in, packed, result, partial, m, static_cast<int>(n), k,
        cptr, static_cast<int>(slot_idx), thresh);
    finish_cond<<<(count + 127) / 128, 128, 0, stream>>>(
        partial, result, count, splits, cptr, static_cast<int>(slot_idx), thresh);
  } else {
    w8_project_cond<false, GroupSize><<<dim3(tiles, 1, 1), 128, 0, stream>>>(
        in, packed, result, nullptr, m, static_cast<int>(n), k,
        cptr, static_cast<int>(slot_idx), thresh);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor projection_cond(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t group_size,
    int64_t override_splits, const at::Tensor& conf_logits, int64_t slot_idx, double logit_thresh) {
  switch (group_size) {
    case 32: return projection_cond_group<32>(x, w, n, override_splits, conf_logits, slot_idx, logit_thresh);
    case 64: return projection_cond_group<64>(x, w, n, override_splits, conf_logits, slot_idx, logit_thresh);
    case 128: return projection_cond_group<128>(x, w, n, override_splits, conf_logits, slot_idx, logit_thresh);
    default: TORCH_CHECK(false, "Unsupported Hy4 W8 group size");
  }
}

at::Tensor projection_cond_meta(
    const at::Tensor& x, const at::Tensor&, int64_t n, int64_t, int64_t,
    const at::Tensor&, int64_t, double) {
  return at::empty({x.size(0), n}, x.options().dtype(at::kHalf));
}

// Consolidated Hy4-flash MoE entry: fused (latent_down W8 g128 + router FP16 GEMV) + (latent finish + parallel_top16).
// Eliminates 2 kernel launches per MoE layer (82 launches/step) and packs router + latent_down onto all 80 SMs.
template <int M>
__global__ void __launch_bounds__(128) hy4_moe_entry_gemm_kernel(
    const half* __restrict__ input,
    const uint8_t* __restrict__ latent_packed,
    const half* __restrict__ router_weight,
    float* __restrict__ latent_partial,
    float* __restrict__ router_partial,
    int latent_n, int k) {
  const int latent_tiles = (latent_n + 31) / 32;  // 48 for 1536
  const int split = blockIdx.y;                   // 0..7
  const int splits_y = gridDim.y;                 // 8
  if (blockIdx.x < latent_tiles) {
    // Exact w8_project<true, 128, half, false> for latent_down
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int quad = (lane >> 2) & 3;
    const int tile = blockIdx.x * 4 + quad;
    const int col_tiles = padded_n(latent_n) / 8;
    const int wsplit = split * 4 + warp;
    const int chunks = k / 16;
    const int total_splits = splits_y * 4;
    const int begin = chunks * wsplit / total_splits;
    const int end = chunks * (wsplit + 1) / total_splits;
    float acc[1][8] = {};
    warp_project<1, false, false, 128>(
        input, latent_packed, M, latent_n, k, min(tile, col_tiles - 1), begin, end, end - begin, acc);
    __shared__ float red[4][8][32];
    if (tile < col_tiles) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        red[warp][acc_row(i, lane)][quad * 8 + acc_col(i, lane)] = acc[0][i];
      }
    }
    __syncthreads();
    const int local_col = threadIdx.x & 31;
    const int col = blockIdx.x * 32 + local_col;
    if (col >= latent_n) return;
    for (int row = warp; row < M; row += 4) {
      const float sum = red[0][row][local_col] + red[1][row][local_col]
                      + red[2][row][local_col] + red[3][row][local_col];
      latent_partial[(split * M + row) * latent_n + col] = sum;
    }
    return;
  }

  // Router branch: 16 x 8 = 128 CTAs (512 warps = 1 full expert/warp, zero split-K).
  // Exact bit-for-bit match to hy4_boundary_router_sm70.cu with zero SMEM!
  struct alignas(8) Half4 { half2 lo; half2 hi; };
  constexpr int kRouterExperts = 512;
  const int rblock = (blockIdx.x - latent_tiles) * splits_y + split;  // 0..127
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int expert = rblock * 4 + warp;
  const auto* w4 = reinterpret_cast<const Half4*>(router_weight) +
                   static_cast<int64_t>(expert) * (k / 4);
  float sums[M];
#pragma unroll
  for (int row = 0; row < M; ++row) sums[row] = 0.0f;
  for (int i = lane; i < k / 4; i += 32) {
    const Half4 hw = w4[i];
    const float2 wlo = __half22float2(hw.lo);
    const float2 whi = __half22float2(hw.hi);
#pragma unroll
    for (int row = 0; row < M; ++row) {
      const auto* x2 = reinterpret_cast<const half2*>(input + row * k);
      const float2 xlo = __half22float2(x2[2 * i]);
      const float2 xhi = __half22float2(x2[2 * i + 1]);
      sums[row] = fmaf(wlo.x, xlo.x, sums[row]);
      sums[row] = fmaf(wlo.y, xlo.y, sums[row]);
      sums[row] = fmaf(whi.x, xhi.x, sums[row]);
      sums[row] = fmaf(whi.y, xhi.y, sums[row]);
    }
  }
#pragma unroll
  for (int row = 0; row < M; ++row) {
    float v = sums[row];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) {
      router_partial[row * kRouterExperts + expert] = v;
    }
  }
}

// Tensor-Core split-K fused latent_down (W8) + router (FP16) GEMM for m=2..24 (RB=1..3).
// All 64x8 = 512 CTAs run uniform 8-way split-K Tensor Core MMA (zero scalar fmaf tail).
template <int RB>
__global__ void __launch_bounds__(128, RB == 1 ? 8 : 4) hy4_moe_entry_gemm_tc_kernel(
    const half* __restrict__ input,
    const uint8_t* __restrict__ latent_packed,
    const half* __restrict__ router_weight,
    float* __restrict__ latent_partial,
    float* __restrict__ router_partial,
    int m, int latent_n, int k) {
  const int latent_tiles = (latent_n + 31) / 32;  // 48 for 1536
  const int split = blockIdx.y;                   // 0..7
  const int splits_y = gridDim.y;                 // 8
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int quad = (lane >> 2) & 3;
  const int wsplit = split * 4 + warp;
  const int chunks = k / 16;
  const int total_splits = splits_y * 4;
  const int begin = chunks * wsplit / total_splits;
  const int end = chunks * (wsplit + 1) / total_splits;
  __shared__ float red[4][RB * 8][32];

  if (blockIdx.x < latent_tiles) {
    const int tile = blockIdx.x * 4 + quad;
    const int col_tiles = padded_n(latent_n) / 8;
    float acc[RB][8] = {};
    warp_project<RB, false, false, 128>(
        input, latent_packed, m, latent_n, k, min(tile, col_tiles - 1), begin, end, end - begin, acc);
    if (tile < col_tiles) {
#pragma unroll
      for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          red[warp][rb * 8 + acc_row(i, lane)][quad * 8 + acc_col(i, lane)] = acc[rb][i];
        }
      }
    }
    __syncthreads();
    const int local_col = threadIdx.x & 31;
    const int col = blockIdx.x * 32 + local_col;
    if (col >= latent_n) return;
    for (int row = warp; row < m; row += 4) {
      const float sum = red[0][row][local_col] + red[1][row][local_col]
                      + red[2][row][local_col] + red[3][row][local_col];
      latent_partial[(split * m + row) * latent_n + col] = sum;
    }
    return;
  }

  // Router branch: 16 tiles of 32 experts x 8 K-splits (512 experts total).
  constexpr int kRouterExperts = 512;
  const int tile32 = blockIdx.x - latent_tiles;   // 0..15
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int expert = tile32 * 32 + quad * 8 + r;
  const half* w_row = router_weight + static_cast<int64_t>(expert) * k;
  float acc[RB][8] = {};
#pragma unroll 1
  for (int chunk = begin; chunk < end; ++chunk) {
    const auto* w4 = reinterpret_cast<const uint4*>(w_row + chunk * 16);
    const uint4 wlo = __ldcs(w4);
    const uint4 whi = __ldcs(w4 + 1);
    const uint2 bw[4] = {
        make_uint2(wlo.x, wlo.y),
        make_uint2(wlo.z, wlo.w),
        make_uint2(whi.x, whi.y),
        make_uint2(whi.z, whi.w),
    };
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) {
      const int row_idx = rb * 8 + r;
      uint4 alo = make_uint4(0, 0, 0, 0);
      uint4 ahi = make_uint4(0, 0, 0, 0);
      if (row_idx < m) {
        const auto* a4 = reinterpret_cast<const uint4*>(input + row_idx * k + chunk * 16);
        alo = __ldg(a4);
        ahi = __ldg(a4 + 1);
      }
      mma(acc[rb], alo.x, alo.y, bw[0].x, bw[0].y);
      mma(acc[rb], alo.z, alo.w, bw[1].x, bw[1].y);
      mma(acc[rb], ahi.x, ahi.y, bw[2].x, bw[2].y);
      mma(acc[rb], ahi.z, ahi.w, bw[3].x, bw[3].y);
    }
  }
#pragma unroll
  for (int rb = 0; rb < RB; ++rb) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      red[warp][rb * 8 + acc_row(i, lane)][quad * 8 + acc_col(i, lane)] = acc[rb][i];
    }
  }
  __syncthreads();
  const int local_col = threadIdx.x & 31;
  const int out_exp = tile32 * 32 + local_col;
  for (int row = warp; row < m; row += 4) {
    const float sum = red[0][row][local_col] + red[1][row][local_col]
                    + red[2][row][local_col] + red[3][row][local_col];
    router_partial[(split * m + row) * kRouterExperts + out_exp] = sum;
  }
}

__device__ __forceinline__ float hy4_sigmoid_f(float x) {
  return 0.5f * tanhf(0.5f * x) + 0.5f;
}

__device__ __forceinline__ uint64_t hy4_rank_key(float score, int expert) {
  if (!(score > -CUDART_INF_F)) return 0;
  const unsigned bits = score == 0.f ? 0 : __float_as_uint(score);
  const unsigned ordered = (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
  return (static_cast<uint64_t>(ordered) << 9) | (511 - expert);
}

__device__ __forceinline__ uint64_t hy4_select_partner(uint64_t key, int step, bool take_max) {
  const uint64_t other = __shfl_xor_sync(0xffffffffu, key, step);
  return take_max ? max(key, other) : min(key, other);
}

template <int RouterSplits>
__global__ void __launch_bounds__(512) hy4_moe_entry_epilogue_kernel(
    const float* __restrict__ latent_partial,
    const float* __restrict__ router_partial,
    const float* __restrict__ bias,
    half* __restrict__ latent_out,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int m, int latent_n, int splits, bool renorm, float scale) {
  if (blockIdx.x >= m) {
    // Finish latent_down split-K reduction in parallel on remaining SMs!
    const int fblock = blockIdx.x - m;
    const int idx = fblock * 512 + threadIdx.x;
    const int count = m * latent_n;
    if (idx >= count) return;
    float sum = latent_partial[idx];
    for (int s = 1; s < splits; ++s) {
      sum += latent_partial[s * count + idx];
    }
    latent_out[idx] = static_cast<half>(sum);
    return;
  }

  // Top-16 routing on router_partial[0..splits-1, row, 0..511]
  constexpr int kExperts = 512;
  constexpr int kTopK = 16;
  const int row = blockIdx.x;
  const int expert = threadIdx.x;
  const int lane = expert & 31;
  const int warp = expert >> 5;
  auto tile = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());

  float raw = router_partial[row * kExperts + expert];
  if constexpr (RouterSplits > 1) {
    const int rcount = m * kExperts;
#pragma unroll
    for (int rs = 1; rs < RouterSplits; ++rs) {
      raw += router_partial[rs * rcount + row * kExperts + expert];
    }
  }
  __shared__ float s_logits[kExperts];
  s_logits[expert] = raw;
  const float corrected = hy4_sigmoid_f(raw) + bias[expert];

  __shared__ uint64_t candidates[kExperts / 2];
  __shared__ bool group_valid;
  if (__syncthreads_or(!(corrected > -0x1.fffffep126f) || !isfinite(corrected))) {
    if (expert == 0) {
      float first = -CUDART_INF_F, second = -CUDART_INF_F;
      for (int i = 0; i < kExperts; ++i) {
        const float val = hy4_sigmoid_f(s_logits[i]) + bias[i];
        if (val > first) { second = first; first = val; }
        else if (val > second) { second = val; }
      }
      group_valid = first + second > -CUDART_INF_F;
    }
    __syncthreads();
    if (!group_valid) {
      if (expert < kTopK) {
        topk_weights[row * kTopK + expert] = 1.f / kTopK;
        topk_ids[row * kTopK + expert] = expert;
      }
      return;
    }
  }

  uint64_t key = isfinite(raw) ? hy4_rank_key(corrected, expert) : 0;
#pragma unroll
  for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
    for (int step = width / 2; step; step /= 2) {
      key = hy4_select_partner(key, step, ((lane & width) == 0) == ((lane & step) == 0));
    }
  }
  if (lane < kTopK) candidates[warp * kTopK + lane] = key;
  __syncthreads();

#pragma unroll
  for (int span = 1; span < kExperts / 32; span *= 2) {
    if (warp % (2 * span) == 0) {
      key = lane < kTopK ? candidates[warp * kTopK + lane]
                         : candidates[(warp + span) * kTopK + 31 - lane];
#pragma unroll
      for (int step = kTopK; step; step /= 2) {
        key = hy4_select_partner(key, step, (lane & step) == 0);
      }
      if (lane < kTopK && span < kExperts / 64) {
        candidates[warp * kTopK + lane] = key;
      }
    }
    if (span < kExperts / 64) __syncthreads();
  }

  if (warp == 0) {
    const int idx = key == 0 ? 0 : kExperts - 1 - (key & (kExperts - 1));
    const float unbiased = lane < kTopK ? hy4_sigmoid_f(s_logits[idx]) : 0.f;
    if (renorm) {
      scale /= 1e-20f + cooperative_groups::reduce(tile, unbiased, cooperative_groups::plus<float>());
    }
    if (lane < kTopK) {
      topk_ids[row * kTopK + lane] = idx;
      topk_weights[row * kTopK + lane] = unbiased * scale;
    }
  }
}



std::tuple<at::Tensor, at::Tensor, at::Tensor> hy4_moe_entry(
    const at::Tensor& x, const at::Tensor& latent_w8, const at::Tensor& router_w,
    const at::Tensor& bias, int64_t latent_n, bool renorm, double scale) {
  const int m = static_cast<int>(x.size(0));
  const int k = static_cast<int>(x.size(1));
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() &&
              x.dim() == 2 && m >= 1 && m <= 64 && k == 3072 &&
              router_w.scalar_type() == at::kHalf && router_w.is_contiguous() &&
              router_w.sizes() == at::IntArrayRef({512, 3072}) &&
              bias.scalar_type() == at::kFloat && bias.is_contiguous() &&
              bias.sizes() == at::IntArrayRef({512}) &&
              latent_w8.scalar_type() == at::kByte && latent_w8.is_contiguous() &&
              latent_w8.numel() == matrix_bytes(latent_n, k, 128),
              "hy4_moe_entry contract");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  constexpr int splits = 8;
  const int latent_tiles = (static_cast<int>(latent_n) + 31) / 32;
  auto latent_partial = at::empty({splits, m, latent_n}, x.options().dtype(at::kFloat));
  auto latent_out = at::empty({m, latent_n}, x.options().dtype(at::kHalf));
  auto topk_weights = at::empty({m, 16}, x.options().dtype(at::kFloat));
  auto topk_ids = at::empty({m, 16}, x.options().dtype(at::kInt));
  const auto* xptr = reinterpret_cast<const half*>(x.const_data_ptr<at::Half>());
  const auto* lwptr = latent_w8.const_data_ptr<uint8_t>();
  const auto* rwptr = reinterpret_cast<const half*>(router_w.const_data_ptr<at::Half>());
  auto* lp = latent_partial.mutable_data_ptr<float>();
  const dim3 grid1(latent_tiles + 16, splits, 1);
  const int finish_blocks = (m * static_cast<int>(latent_n) + 511) / 512;
  const char* tc_env = std::getenv("HY4_MOE_ENTRY_TC");
  const bool use_tc = (m > 8) || (m >= 2 && tc_env && tc_env[0] == '1');
  if (!use_tc) {
    auto router_partial = at::empty({m, 512}, x.options().dtype(at::kFloat));
    auto* rp = router_partial.mutable_data_ptr<float>();
    switch (m) {
      case 1: hy4_moe_entry_gemm_kernel<1><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
      case 2: hy4_moe_entry_gemm_kernel<2><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
      case 3: hy4_moe_entry_gemm_kernel<3><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
      case 4: hy4_moe_entry_gemm_kernel<4><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
      case 5: hy4_moe_entry_gemm_kernel<5><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
      case 6: hy4_moe_entry_gemm_kernel<6><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
      case 7: hy4_moe_entry_gemm_kernel<7><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
      case 8: hy4_moe_entry_gemm_kernel<8><<<grid1, 128, 0, stream>>>(xptr, lwptr, rwptr, lp, rp, static_cast<int>(latent_n), k); break;
    }
    hy4_moe_entry_epilogue_kernel<1><<<m + finish_blocks, 512, 0, stream>>>(
        lp, rp, bias.const_data_ptr<float>(),
        reinterpret_cast<half*>(latent_out.mutable_data_ptr<at::Half>()),
        topk_weights.mutable_data_ptr<float>(),
        topk_ids.mutable_data_ptr<int32_t>(),
        m, static_cast<int>(latent_n), splits, renorm, static_cast<float>(scale));
  } else {
    for (int r0 = 0; r0 < m; r0 += 24) {
      const int rm = std::min(24, m - r0);
      auto router_partial = at::empty({splits, rm, 512}, x.options().dtype(at::kFloat));
      auto* rp = router_partial.mutable_data_ptr<float>();
      const half* xr = xptr + static_cast<int64_t>(r0) * k;
      const int rm_finish = (rm * static_cast<int>(latent_n) + 511) / 512;
      if (rm <= 8) {
        hy4_moe_entry_gemm_tc_kernel<1><<<grid1, 128, 0, stream>>>(xr, lwptr, rwptr, lp, rp, rm, static_cast<int>(latent_n), k);
      } else if (rm <= 16) {
        hy4_moe_entry_gemm_tc_kernel<2><<<grid1, 128, 0, stream>>>(xr, lwptr, rwptr, lp, rp, rm, static_cast<int>(latent_n), k);
      } else {
        hy4_moe_entry_gemm_tc_kernel<3><<<grid1, 128, 0, stream>>>(xr, lwptr, rwptr, lp, rp, rm, static_cast<int>(latent_n), k);
      }
      hy4_moe_entry_epilogue_kernel<splits><<<rm + rm_finish, 512, 0, stream>>>(
          lp, rp, bias.const_data_ptr<float>(),
          reinterpret_cast<half*>(latent_out.mutable_data_ptr<at::Half>()) + static_cast<int64_t>(r0) * latent_n,
          topk_weights.mutable_data_ptr<float>() + static_cast<int64_t>(r0) * 16,
          topk_ids.mutable_data_ptr<int32_t>() + static_cast<int64_t>(r0) * 16,
          rm, static_cast<int>(latent_n), splits, renorm, static_cast<float>(scale));
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {latent_out, topk_weights, topk_ids};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> hy4_moe_entry_meta(
    const at::Tensor& x, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    int64_t latent_n, bool, double) {
  const int64_t m = x.size(0);
  return {
      at::empty({m, latent_n}, x.options().dtype(at::kHalf)),
      at::empty({m, 16}, x.options().dtype(at::kFloat)),
      at::empty({m, 16}, x.options().dtype(at::kInt)),
  };
}

at::Tensor projection_partial_128(
    const at::Tensor& x, const at::Tensor& w, int64_t n, int64_t override_splits) {
  TORCH_CHECK(x.dim() == 2);
  const int m = x.size(0);
  const int k = x.size(1);
  TORCH_CHECK(x.is_cuda() && x.device() == w.device() &&
              x.scalar_type() == at::kHalf && w.scalar_type() == at::kByte &&
              x.is_contiguous() && w.is_contiguous() &&
              x.storage_offset() % 8 == 0 && w.storage_offset() % 16 == 0 &&
              m >= 1 && m <= 24 && n > 0 && k > 0 && k % 16 == 0 &&
              w.numel() == matrix_bytes(n, k, 128),
              "Unsupported Hy4 W8 partial projection");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int tiles = (static_cast<int>(n) + 31) / 32;
  int splits = static_cast<int>(override_splits);
  if (splits == 0) {
    if (k >= 1536 || (k >= 1024 && tiles < 80)) splits = 8;
    else splits = k >= 512 ? 4 : 1;
  }
  TORCH_CHECK(splits > 1, "w8_projection_partial requires splits > 1");
  auto partial = at::empty({splits, m, n}, x.options().dtype(at::kFloat));
  if (m <= 8) {
    w8_project<true, 128, half, false, 1><<<dim3(tiles, splits, 1), 128, 0, stream>>>(
        reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
        w.const_data_ptr<uint8_t>(), nullptr, partial.mutable_data_ptr<float>(), nullptr,
        m, static_cast<int>(n), k);
  } else if (m <= 16) {
    w8_project<true, 128, half, false, 2><<<dim3(tiles, splits, 1), 128, 0, stream>>>(
        reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
        w.const_data_ptr<uint8_t>(), nullptr, partial.mutable_data_ptr<float>(), nullptr,
        m, static_cast<int>(n), k);
  } else {
    w8_project<true, 128, half, false, 3><<<dim3(tiles, splits, 1), 128, 0, stream>>>(
        reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
        w.const_data_ptr<uint8_t>(), nullptr, partial.mutable_data_ptr<float>(), nullptr,
        m, static_cast<int>(n), k);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return partial;
}

at::Tensor projection_partial_128_meta(
    const at::Tensor& x, const at::Tensor&, int64_t n, int64_t override_splits) {
  const int k = x.size(1);
  const int tiles = (static_cast<int>(n) + 31) / 32;
  int splits = static_cast<int>(override_splits);
  if (splits == 0) {
    if (k >= 1536 || (k >= 1024 && tiles < 80)) splits = 8;
    else splits = k >= 512 ? 4 : 1;
  }
  return at::empty({splits, x.size(0), n}, x.options().dtype(at::kFloat));
}

constexpr int kMaxDflyLayers = 16;
struct DflyStagePtrs {
  const int32_t* src_slots[kMaxDflyLayers];
  int32_t* dst_slots[kMaxDflyLayers];
  const int32_t* src_counts[kMaxDflyLayers];
  int32_t* dst_counts[kMaxDflyLayers];
};

template <typename TokenT>
__global__ void dfly_stage_c1_kernel(
    const TokenT* __restrict__ sampled_row,
    const half* __restrict__ target_hidden,
    int64_t* __restrict__ out_anchor,
    int64_t* __restrict__ out_position,
    half* __restrict__ out_hidden,
    DflyStagePtrs ptrs,
    int w, int vocab_size, int num_drafts,
    int64_t pos_base, int hidden_base, int snap_base,
    int hidden_size, int local_width) {
  __shared__ int s_accepted;
  if (threadIdx.x == 0) {
    int acc = 0;
    if (w > 1 && num_drafts > 0) {
      int cnt = 0;
      for (int i = 0; i < w; ++i) {
        const int64_t v = static_cast<int64_t>(sampled_row[i]);
        if (v != -1 && v < vocab_size) {
          ++cnt;
        }
      }
      acc = cnt - 1;
      if (acc < 0) acc = 0;
      if (acc > num_drafts) acc = num_drafts;
    }
    s_accepted = acc;
    if (blockIdx.x == 0) {
      out_anchor[0] = static_cast<int64_t>(sampled_row[acc]);
      out_position[0] = pos_base + acc;
    }
  }
  __syncthreads();
  const int acc = s_accepted;
  if (blockIdx.x == 0) {
    const half* src = target_hidden + static_cast<int64_t>(hidden_base + acc) * hidden_size;
    if ((hidden_size & 7) == 0) {
      const auto* s4 = reinterpret_cast<const uint4*>(src);
      auto* d4 = reinterpret_cast<uint4*>(out_hidden);
      const int n4 = hidden_size >> 3;
      for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = s4[i];
      }
    } else {
      for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        out_hidden[i] = src[i];
      }
    }
  } else {
    const int layer = blockIdx.x - 1;
    const int sidx = snap_base + acc;
    if (threadIdx.x == 0) {
      ptrs.dst_counts[layer][0] = ptrs.src_counts[layer][sidx];
    }
    const int32_t* src = ptrs.src_slots[layer] + static_cast<int64_t>(sidx) * local_width;
    int32_t* dst = ptrs.dst_slots[layer];
    if ((local_width & 3) == 0) {
      const auto* s4 = reinterpret_cast<const uint4*>(src);
      auto* d4 = reinterpret_cast<uint4*>(dst);
      const int n4 = local_width >> 2;
      for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = s4[i];
      }
    } else {
      for (int i = threadIdx.x; i < local_width; i += blockDim.x) {
        dst[i] = src[i];
      }
    }
  }
}

void dfly_stage_c1_inputs(
    const at::Tensor& sampled_row,
    const at::Tensor& target_hidden,
    const at::Tensor& out_anchor,
    const at::Tensor& out_position,
    const at::Tensor& out_hidden,
    const std::vector<at::Tensor>& src_slots,
    const std::vector<at::Tensor>& dst_slots,
    const std::vector<at::Tensor>& src_counts,
    const std::vector<at::Tensor>& dst_counts,
    int64_t vocab_size, int64_t num_drafts,
    int64_t pos_base, int64_t hidden_base, int64_t snap_base) {
  const int num_layers = static_cast<int>(src_slots.size());
  TORCH_CHECK(num_layers > 0 && num_layers <= kMaxDflyLayers &&
              dst_slots.size() == src_slots.size() &&
              src_counts.size() == src_slots.size() &&
              dst_counts.size() == src_slots.size());
  TORCH_CHECK(sampled_row.dim() == 1 && sampled_row.is_contiguous() &&
              target_hidden.dim() == 2 && target_hidden.is_contiguous() &&
              target_hidden.scalar_type() == at::kHalf &&
              out_hidden.dim() == 2 && out_hidden.is_contiguous() &&
              out_hidden.scalar_type() == at::kHalf &&
              out_anchor.scalar_type() == at::kLong &&
              out_position.scalar_type() == at::kLong);
  const int hidden_size = static_cast<int>(target_hidden.size(1));
  const int local_width = static_cast<int>(dst_slots[0].size(1));
  DflyStagePtrs ptrs{};
  for (int i = 0; i < num_layers; ++i) {
    TORCH_CHECK(src_slots[i].is_contiguous() && dst_slots[i].is_contiguous() &&
                src_slots[i].size(1) == local_width && dst_slots[i].size(1) == local_width &&
                src_slots[i].scalar_type() == at::kInt && dst_slots[i].scalar_type() == at::kInt &&
                src_counts[i].is_contiguous() && dst_counts[i].is_contiguous() &&
                src_counts[i].scalar_type() == at::kInt && dst_counts[i].scalar_type() == at::kInt);
    ptrs.src_slots[i] = src_slots[i].const_data_ptr<int32_t>();
    ptrs.dst_slots[i] = dst_slots[i].mutable_data_ptr<int32_t>();
    ptrs.src_counts[i] = src_counts[i].const_data_ptr<int32_t>();
    ptrs.dst_counts[i] = dst_counts[i].mutable_data_ptr<int32_t>();
  }
  const c10::cuda::CUDAGuard guard(target_hidden.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int w = static_cast<int>(sampled_row.size(0));
  const dim3 grid(1 + num_layers, 1, 1);
  if (sampled_row.scalar_type() == at::kInt) {
    dfly_stage_c1_kernel<int32_t><<<grid, 256, 0, stream>>>(
        sampled_row.const_data_ptr<int32_t>(),
        reinterpret_cast<const half*>(target_hidden.const_data_ptr<at::Half>()),
        out_anchor.mutable_data_ptr<int64_t>(),
        out_position.mutable_data_ptr<int64_t>(),
        reinterpret_cast<half*>(out_hidden.mutable_data_ptr<at::Half>()),
        ptrs, w, static_cast<int>(vocab_size), static_cast<int>(num_drafts),
        pos_base, static_cast<int>(hidden_base), static_cast<int>(snap_base),
        hidden_size, local_width);
  } else if (sampled_row.scalar_type() == at::kLong) {
    dfly_stage_c1_kernel<int64_t><<<grid, 256, 0, stream>>>(
        sampled_row.const_data_ptr<int64_t>(),
        reinterpret_cast<const half*>(target_hidden.const_data_ptr<at::Half>()),
        out_anchor.mutable_data_ptr<int64_t>(),
        out_position.mutable_data_ptr<int64_t>(),
        reinterpret_cast<half*>(out_hidden.mutable_data_ptr<at::Half>()),
        ptrs, w, static_cast<int>(vocab_size), static_cast<int>(num_drafts),
        pos_base, static_cast<int>(hidden_base), static_cast<int>(snap_base),
        hidden_size, local_width);
  } else {
    TORCH_CHECK(false, "Unsupported sampled_row dtype");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int kMaxDflyBatch = 8;
struct DflyBatchMeta {
  int32_t req_row[kMaxDflyBatch];
  int32_t num_drafts[kMaxDflyBatch];
  int64_t pos_base[kMaxDflyBatch];
  int32_t hidden_base[kMaxDflyBatch];
  int32_t snap_base[kMaxDflyBatch];
};

template <typename TokenT>
__global__ void dfly_stage_batch_kernel(
    const TokenT* __restrict__ sampled_tokens,
    int sampled_stride,
    const half* __restrict__ target_hidden,
    int64_t* __restrict__ out_anchor,
    int64_t* __restrict__ out_position,
    half* __restrict__ out_hidden,
    DflyStagePtrs ptrs,
    DflyBatchMeta meta,
    int w, int vocab_size,
    int hidden_size, int local_width) {
  const int b = blockIdx.y;
  const TokenT* sampled_row =
      sampled_tokens + static_cast<int64_t>(meta.req_row[b]) * sampled_stride;
  const int num_drafts = meta.num_drafts[b];
  __shared__ int s_accepted;
  if (threadIdx.x == 0) {
    int acc = 0;
    if (w > 1 && num_drafts > 0) {
      int cnt = 0;
      for (int i = 0; i < w; ++i) {
        const int64_t v = static_cast<int64_t>(sampled_row[i]);
        if (v != -1 && v < vocab_size) {
          ++cnt;
        }
      }
      acc = cnt - 1;
      if (acc < 0) acc = 0;
      if (acc > num_drafts) acc = num_drafts;
    }
    s_accepted = acc;
    if (blockIdx.x == 0) {
      out_anchor[b] = static_cast<int64_t>(sampled_row[acc]);
      out_position[b] = meta.pos_base[b] + acc;
    }
  }
  __syncthreads();
  const int acc = s_accepted;
  if (blockIdx.x == 0) {
    const half* src =
        target_hidden + static_cast<int64_t>(meta.hidden_base[b] + acc) * hidden_size;
    half* dst = out_hidden + static_cast<int64_t>(b) * hidden_size;
    if ((hidden_size & 7) == 0) {
      const auto* s4 = reinterpret_cast<const uint4*>(src);
      auto* d4 = reinterpret_cast<uint4*>(dst);
      const int n4 = hidden_size >> 3;
      for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = s4[i];
      }
    } else {
      for (int i = threadIdx.x; i < hidden_size; i += blockDim.x) {
        dst[i] = src[i];
      }
    }
  } else {
    const int layer = blockIdx.x - 1;
    const int sidx = meta.snap_base[b] + acc;
    if (threadIdx.x == 0) {
      ptrs.dst_counts[layer][b] = ptrs.src_counts[layer][sidx];
    }
    const int32_t* src =
        ptrs.src_slots[layer] + static_cast<int64_t>(sidx) * local_width;
    int32_t* dst =
        ptrs.dst_slots[layer] + static_cast<int64_t>(b) * local_width;
    if ((local_width & 3) == 0) {
      const auto* s4 = reinterpret_cast<const uint4*>(src);
      auto* d4 = reinterpret_cast<uint4*>(dst);
      const int n4 = local_width >> 2;
      for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = s4[i];
      }
    } else {
      for (int i = threadIdx.x; i < local_width; i += blockDim.x) {
        dst[i] = src[i];
      }
    }
  }
}

void dfly_stage_batch_inputs(
    const at::Tensor& sampled_tokens,
    const at::Tensor& target_hidden,
    const at::Tensor& out_anchor,
    const at::Tensor& out_position,
    const at::Tensor& out_hidden,
    const std::vector<at::Tensor>& src_slots,
    const std::vector<at::Tensor>& dst_slots,
    const std::vector<at::Tensor>& src_counts,
    const std::vector<at::Tensor>& dst_counts,
    int64_t vocab_size,
    const std::vector<int64_t>& req_rows,
    const std::vector<int64_t>& num_drafts,
    const std::vector<int64_t>& pos_bases,
    const std::vector<int64_t>& hidden_bases,
    const std::vector<int64_t>& snap_bases) {
  const int batch = static_cast<int>(req_rows.size());
  const int num_layers = static_cast<int>(src_slots.size());
  TORCH_CHECK(batch > 0 && batch <= kMaxDflyBatch &&
              num_drafts.size() == req_rows.size() &&
              pos_bases.size() == req_rows.size() &&
              hidden_bases.size() == req_rows.size() &&
              snap_bases.size() == req_rows.size());
  TORCH_CHECK(num_layers > 0 && num_layers <= kMaxDflyLayers &&
              dst_slots.size() == src_slots.size() &&
              src_counts.size() == src_slots.size() &&
              dst_counts.size() == src_slots.size());
  TORCH_CHECK(sampled_tokens.dim() == 2 && sampled_tokens.is_contiguous() &&
              target_hidden.dim() == 2 && target_hidden.is_contiguous() &&
              target_hidden.scalar_type() == at::kHalf &&
              out_hidden.dim() == 2 && out_hidden.is_contiguous() &&
              out_hidden.size(0) == batch &&
              out_hidden.scalar_type() == at::kHalf &&
              out_anchor.numel() == batch && out_anchor.scalar_type() == at::kLong &&
              out_position.numel() == batch && out_position.scalar_type() == at::kLong);
  const int hidden_size = static_cast<int>(target_hidden.size(1));
  const int local_width = static_cast<int>(dst_slots[0].size(1));
  DflyStagePtrs ptrs{};
  for (int i = 0; i < num_layers; ++i) {
    TORCH_CHECK(src_slots[i].is_contiguous() && dst_slots[i].is_contiguous() &&
                src_slots[i].size(1) == local_width && dst_slots[i].size(1) == local_width &&
                dst_slots[i].size(0) == batch &&
                src_slots[i].scalar_type() == at::kInt && dst_slots[i].scalar_type() == at::kInt &&
                src_counts[i].is_contiguous() && dst_counts[i].is_contiguous() &&
                dst_counts[i].numel() == batch &&
                src_counts[i].scalar_type() == at::kInt && dst_counts[i].scalar_type() == at::kInt);
    ptrs.src_slots[i] = src_slots[i].const_data_ptr<int32_t>();
    ptrs.dst_slots[i] = dst_slots[i].mutable_data_ptr<int32_t>();
    ptrs.src_counts[i] = src_counts[i].const_data_ptr<int32_t>();
    ptrs.dst_counts[i] = dst_counts[i].mutable_data_ptr<int32_t>();
  }
  DflyBatchMeta meta{};
  for (int b = 0; b < batch; ++b) {
    meta.req_row[b] = static_cast<int32_t>(req_rows[b]);
    meta.num_drafts[b] = static_cast<int32_t>(num_drafts[b]);
    meta.pos_base[b] = pos_bases[b];
    meta.hidden_base[b] = static_cast<int32_t>(hidden_bases[b]);
    meta.snap_base[b] = static_cast<int32_t>(snap_bases[b]);
  }
  const c10::cuda::CUDAGuard guard(target_hidden.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int w = static_cast<int>(sampled_tokens.size(1));
  const dim3 grid(1 + num_layers, batch, 1);
  if (sampled_tokens.scalar_type() == at::kInt) {
    dfly_stage_batch_kernel<int32_t><<<grid, 256, 0, stream>>>(
        sampled_tokens.const_data_ptr<int32_t>(), w,
        reinterpret_cast<const half*>(target_hidden.const_data_ptr<at::Half>()),
        out_anchor.mutable_data_ptr<int64_t>(),
        out_position.mutable_data_ptr<int64_t>(),
        reinterpret_cast<half*>(out_hidden.mutable_data_ptr<at::Half>()),
        ptrs, meta, w, static_cast<int>(vocab_size), hidden_size, local_width);
  } else if (sampled_tokens.scalar_type() == at::kLong) {
    dfly_stage_batch_kernel<int64_t><<<grid, 256, 0, stream>>>(
        sampled_tokens.const_data_ptr<int64_t>(), w,
        reinterpret_cast<const half*>(target_hidden.const_data_ptr<at::Half>()),
        out_anchor.mutable_data_ptr<int64_t>(),
        out_position.mutable_data_ptr<int64_t>(),
        reinterpret_cast<half*>(out_hidden.mutable_data_ptr<at::Half>()),
        ptrs, meta, w, static_cast<int>(vocab_size), hidden_size, local_width);
  } else {
    TORCH_CHECK(false, "Unsupported sampled_tokens dtype");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int kMaxTailLayers = 32;
struct TailReconcilePtrs {
  float* dst_tails[kMaxTailLayers];
  const int32_t* block_tables[kMaxTailLayers];
  int64_t bt_row_stride[kMaxTailLayers];
  int64_t dst_block_stride[kMaxTailLayers];
};

__global__ void hy4_reconcile_tails_kernel(
    TailReconcilePtrs ptrs,
    const float* __restrict__ src_packed,
    int req_idx, int src_offset, int dst_offset, int count,
    int src_rows, int tail_width) {
  const int layer = blockIdx.x;
  const int64_t ring = static_cast<int64_t>(
      ptrs.block_tables[layer][static_cast<int64_t>(req_idx) * ptrs.bt_row_stride[layer]]);
  float* dst = ptrs.dst_tails[layer] + ring * ptrs.dst_block_stride[layer] +
               static_cast<int64_t>(dst_offset) * tail_width;
  const float* src = src_packed +
                     (static_cast<int64_t>(layer) * src_rows + src_offset) * tail_width;
  const int total = count * tail_width;
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    dst[i] = src[i];
  }
}

void hy4_reconcile_tails(
    const std::vector<at::Tensor>& dst_tails,
    const std::vector<at::Tensor>& block_tables,
    const at::Tensor& src_packed,
    int64_t req_idx, int64_t src_offset, int64_t dst_offset, int64_t count) {
  const int num_layers = static_cast<int>(dst_tails.size());
  TORCH_CHECK(num_layers > 0 && num_layers <= kMaxTailLayers &&
              block_tables.size() == dst_tails.size());
  TORCH_CHECK(src_packed.dim() == 3 && src_packed.is_contiguous() &&
              src_packed.scalar_type() == at::kFloat &&
              src_packed.size(0) == num_layers && count > 0);
  const int src_rows = static_cast<int>(src_packed.size(1));
  const int tail_width = static_cast<int>(src_packed.size(2));
  TailReconcilePtrs ptrs{};
  for (int i = 0; i < num_layers; ++i) {
    TORCH_CHECK(dst_tails[i].dim() == 3 && dst_tails[i].scalar_type() == at::kFloat &&
                dst_tails[i].stride(1) == tail_width && dst_tails[i].stride(2) == 1 &&
                block_tables[i].dim() == 2 && block_tables[i].scalar_type() == at::kInt);
    ptrs.dst_tails[i] = dst_tails[i].mutable_data_ptr<float>();
    ptrs.dst_block_stride[i] = dst_tails[i].stride(0);
    ptrs.block_tables[i] = block_tables[i].const_data_ptr<int32_t>();
    ptrs.bt_row_stride[i] = block_tables[i].stride(0);
  }
  const c10::cuda::CUDAGuard guard(src_packed.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  hy4_reconcile_tails_kernel<<<dim3(num_layers, 1, 1), 128, 0, stream>>>(
      ptrs, src_packed.const_data_ptr<float>(),
      static_cast<int>(req_idx), static_cast<int>(src_offset),
      static_cast<int>(dst_offset), static_cast<int>(count),
      src_rows, tail_width);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


template <typename TopT, typename IdxT>
__global__ void hy4_verify_top_tokens_kernel(
    const TopT* __restrict__ top_tokens,
    const IdxT* __restrict__ target_indices,
    const IdxT* __restrict__ bonus_indices,
    const int32_t* __restrict__ drafts,
    const int32_t* __restrict__ cu_drafts,
    int32_t* __restrict__ output,
    int vocab_size, int stride) {
  const int req = blockIdx.x;
  const int pos = threadIdx.x;
  if (pos >= stride) return;
  const int start = (req == 0) ? 0 : cu_drafts[req - 1];
  const int end = cu_drafts[req];
  const int num_drafts = end - start;
  int first_rej = num_drafts;
  for (int i = 0; i < num_drafts; ++i) {
    const int64_t row = static_cast<int64_t>(target_indices[start + i]);
    const int32_t t = static_cast<int32_t>(top_tokens[row]);
    const bool valid_t = (t >= 0 && t < vocab_size);
    if (!valid_t || t != drafts[start + i]) {
      first_rej = i;
      break;
    }
  }
  int32_t tok;
  if (pos < num_drafts) {
    tok = static_cast<int32_t>(top_tokens[static_cast<int64_t>(target_indices[start + pos])]);
  } else {
    tok = static_cast<int32_t>(top_tokens[static_cast<int64_t>(bonus_indices[req])]);
  }
  if (tok < 0 || tok >= vocab_size || pos > first_rej) tok = -1;
  output[req * stride + pos] = tok;
}

at::Tensor hy4_verify_top_tokens(
    const at::Tensor& top_tokens,
    const at::Tensor& target_indices,
    const at::Tensor& bonus_indices,
    const at::Tensor& drafts,
    const at::Tensor& cu_drafts,
    int64_t num_reqs,
    int64_t stride,
    int64_t vocab_size) {
  const c10::cuda::CUDAGuard guard(top_tokens.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto out = at::empty({num_reqs, stride}, top_tokens.options().dtype(at::kInt));
  if (num_reqs == 0 || stride == 0) return out;
  const int threads = static_cast<int>((stride + 31) & ~31);
  auto t_top = top_tokens.contiguous();
  auto t_ti = target_indices.contiguous();
  auto t_bi = bonus_indices.contiguous();
  auto t_dr = drafts.to(at::kInt).contiguous();
  auto t_cu = cu_drafts.to(at::kInt).contiguous();
  if (t_top.scalar_type() == at::kLong && t_ti.scalar_type() == at::kInt) {
    hy4_verify_top_tokens_kernel<int64_t, int32_t><<<static_cast<int>(num_reqs), threads, 0, stream>>>(
        t_top.const_data_ptr<int64_t>(), t_ti.const_data_ptr<int32_t>(),
        t_bi.const_data_ptr<int32_t>(), t_dr.const_data_ptr<int32_t>(),
        t_cu.const_data_ptr<int32_t>(), out.mutable_data_ptr<int32_t>(),
        static_cast<int>(vocab_size), static_cast<int>(stride));
  } else if (t_top.scalar_type() == at::kLong && t_ti.scalar_type() == at::kLong) {
    hy4_verify_top_tokens_kernel<int64_t, int64_t><<<static_cast<int>(num_reqs), threads, 0, stream>>>(
        t_top.const_data_ptr<int64_t>(), t_ti.const_data_ptr<int64_t>(),
        t_bi.const_data_ptr<int64_t>(), t_dr.const_data_ptr<int32_t>(),
        t_cu.const_data_ptr<int32_t>(), out.mutable_data_ptr<int32_t>(),
        static_cast<int>(vocab_size), static_cast<int>(stride));
  } else {
    auto t_top32 = t_top.to(at::kInt);
    auto t_ti32 = t_ti.to(at::kInt);
    auto t_bi32 = t_bi.to(at::kInt);
    hy4_verify_top_tokens_kernel<int32_t, int32_t><<<static_cast<int>(num_reqs), threads, 0, stream>>>(
        t_top32.const_data_ptr<int32_t>(), t_ti32.const_data_ptr<int32_t>(),
        t_bi32.const_data_ptr<int32_t>(), t_dr.const_data_ptr<int32_t>(),
        t_cu.const_data_ptr<int32_t>(), out.mutable_data_ptr<int32_t>(),
        static_cast<int>(vocab_size), static_cast<int>(stride));
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hy4_sm70, m) {
  m.def("w8_head_projection(Tensor x, Tensor packed, int n, int group_size) -> Tensor");
  m.impl("w8_head_projection", c10::DispatchKey::CUDA, &head_projection);
  m.impl("w8_head_projection", c10::DispatchKey::Meta, &head_projection_meta);
  m.def("w8_head_top1_pair(Tensor x, Tensor packed, int n, int valid_n, int group_size, int vocab_start) -> Tensor");
  m.impl("w8_head_top1_pair", c10::DispatchKey::CUDA, &head_top1_pair);
  m.impl("w8_head_top1_pair", c10::DispatchKey::Meta, &head_top1_pair_meta);
  m.def("w8_head_top1_pair_cond(Tensor x, Tensor packed, int n, int valid_n, int group_size, int vocab_start, Tensor conf_logits, int slot_idx, float logit_thresh) -> Tensor");
  m.impl("w8_head_top1_pair_cond", c10::DispatchKey::CUDA, &head_top1_pair_cond);
  m.impl("w8_head_top1_pair_cond", c10::DispatchKey::Meta, &head_top1_pair_cond_meta);
  m.def("w8_pack_fp16(Tensor weight) -> Tensor");
  m.impl("w8_pack_fp16", c10::DispatchKey::CUDA, &pack_fp16_group<128>);
  m.def("w8_unpack_fp16(Tensor packed, int n, int k, int group_size=128) -> Tensor");
  m.impl("w8_unpack_fp16", c10::DispatchKey::CUDA, &unpack_fp16_grouped);
  m.impl("w8_unpack_fp16", c10::DispatchKey::Meta, &unpack_fp16_meta);
  m.def("w8_projection(Tensor x, Tensor packed, int n, int splits=0, bool fused_finish=False) -> Tensor");
  m.impl("w8_projection", c10::DispatchKey::CUDA, &projection_group<128>);
  m.impl("w8_projection", c10::DispatchKey::Meta, &projection_meta);
  m.def("w8_pack_fp16_grouped(Tensor weight, int group_size) -> Tensor");
  m.impl("w8_pack_fp16_grouped", c10::DispatchKey::CUDA, &pack_fp16_grouped);
  m.def("w8_projection_grouped(Tensor x, Tensor packed, int n, int group_size, int splits=0, bool fused_finish=False) -> Tensor");
  m.impl("w8_projection_grouped", c10::DispatchKey::CUDA, &projection_grouped);
  m.impl("w8_projection_grouped", c10::DispatchKey::Meta, &projection_meta_grouped);
  m.def("w8_projection_cond(Tensor x, Tensor packed, int n, int group_size, int splits, Tensor conf_logits, int slot_idx, float logit_thresh) -> Tensor");
  m.impl("w8_projection_cond", c10::DispatchKey::CUDA, &projection_cond);
  m.impl("w8_projection_cond", c10::DispatchKey::Meta, &projection_cond_meta);
  m.def("dfly_stage_c1_inputs(Tensor sampled_row, Tensor target_hidden, Tensor(a!) out_anchor, Tensor(b!) out_position, Tensor(c!) out_hidden, Tensor[] src_slots, Tensor(d!)[] dst_slots, Tensor[] src_counts, Tensor(e!)[] dst_counts, int vocab_size, int num_drafts, int pos_base, int hidden_base, int snap_base) -> ()");
  m.impl("dfly_stage_c1_inputs", c10::DispatchKey::CUDA, &dfly_stage_c1_inputs);
  m.def("dfly_stage_batch_inputs(Tensor sampled_tokens, Tensor target_hidden, Tensor(a!) out_anchor, Tensor(b!) out_position, Tensor(c!) out_hidden, Tensor[] src_slots, Tensor(d!)[] dst_slots, Tensor[] src_counts, Tensor(e!)[] dst_counts, int vocab_size, int[] req_rows, int[] num_drafts, int[] pos_bases, int[] hidden_bases, int[] snap_bases) -> ()");
  m.impl("dfly_stage_batch_inputs", c10::DispatchKey::CUDA, &dfly_stage_batch_inputs);
  m.def("hy4_reconcile_tails(Tensor(a!)[] dst_tails, Tensor[] block_tables, Tensor src_packed, int req_idx, int src_offset, int dst_offset, int count) -> ()");
  m.impl("hy4_reconcile_tails", c10::DispatchKey::CUDA, &hy4_reconcile_tails);
  m.def("moe_entry(Tensor x, Tensor latent_w8, Tensor router_w, Tensor bias, int latent_n, bool renorm, float scale) -> (Tensor, Tensor, Tensor)");
  m.impl("moe_entry", c10::DispatchKey::CUDA, &hy4_moe_entry);
  m.impl("moe_entry", c10::DispatchKey::Meta, &hy4_moe_entry_meta);
  m.def("w8_projection_partial(Tensor x, Tensor packed, int n, int splits=0) -> Tensor");
  m.impl("w8_projection_partial", c10::DispatchKey::CUDA, &projection_partial_128);
  m.impl("w8_projection_partial", c10::DispatchKey::Meta, &projection_partial_128_meta);
  m.def("hy4_verify_top_tokens(Tensor top_tokens, Tensor target_indices, Tensor bonus_indices, Tensor drafts, Tensor cu_drafts, int num_reqs, int stride, int vocab_size) -> Tensor");
  m.impl("hy4_verify_top_tokens", c10::DispatchKey::CUDA, &hy4_verify_top_tokens);
}
