// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "hy4_w8_sm70.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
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

template <bool SplitK, int GroupSize, typename Output, bool FusedFinish = false>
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
  float acc[1][8] = {};
  warp_project<1, false, false, GroupSize>(
      input + batch * m * k, packed + batch * matrix_bytes(n, k, GroupSize),
      m, n, k, min(tile, col_tiles - 1), begin, end, end - begin, acc);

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

// Fused W8 LM-head tile argmax + 1-CTA final reduction -> [m, 2] FP32 (val, global_idx).
template <int GroupSize>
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
              m >= 1 && m <= 8 && n > 0 && valid_n > 0 && valid_n <= n &&
              k > 0 && k % 16 == 0 && w.numel() == matrix_bytes(n, k, GroupSize),
              "Unsupported Hy4 W8 head top1 pair");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int tiles = (static_cast<int>(valid_n) + 31) / 32;
  auto tile_vals = at::empty({m, tiles}, x.options().dtype(at::kFloat));
  auto tile_cols = at::empty({m, tiles}, x.options().dtype(at::kInt));
  auto out_pair = at::empty({m, 2}, x.options().dtype(at::kFloat));
  w8_head_tile_max<GroupSize><<<dim3(tiles, 1, 1), 128, 0, stream>>>(
      reinterpret_cast<const half*>(x.const_data_ptr<at::Half>()),
      w.const_data_ptr<uint8_t>(),
      tile_vals.mutable_data_ptr<float>(),
      tile_cols.mutable_data_ptr<int32_t>(),
      m, static_cast<int>(n), static_cast<int>(valid_n), k);
  w8_head_reduce_top1<<<m, 256, 0, stream>>>(
      tile_vals.const_data_ptr<float>(),
      tile_cols.const_data_ptr<int32_t>(),
      out_pair.mutable_data_ptr<float>(),
      tiles, static_cast<int>(vocab_start));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_pair;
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
              m >= 1 && m <= 8 && n > 0 && k > 0 && k % 16 == 0 &&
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
  if (splits > 1) {
    if (fused_finish) {
      const int need_tiles = b * tiles;
      const int64_t need_floats = static_cast<int64_t>(need_tiles) * splits * m * 32;
      bool ready = false;
      FusedScratch& scratch = get_fused_scratch(
          x.device().index(), need_tiles, need_floats, stream, ready);
      if (ready) {
        w8_project<true, GroupSize, Output, true><<<dim3(tiles, splits, b), 128, 0, stream>>>(
            in, packed, result, scratch.partial, scratch.counters, m, n, k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
      }
    }
    const int count = b * m * n;
    auto scratch = at::empty({splits, count}, x.options().dtype(at::kFloat));
    auto* partial = scratch.mutable_data_ptr<float>();
    w8_project<true, GroupSize, Output, false><<<dim3(tiles, splits, b), 128, 0, stream>>>(
        in, packed, result, partial, nullptr, m, n, k);
    finish<Output><<<(count + 127) / 128, 128, 0, stream>>>(partial, result, count, splits);
  } else {
    w8_project<false, GroupSize, Output, false><<<dim3(tiles, 1, b), 128, 0, stream>>>(
        in, packed, result, nullptr, nullptr, m, n, k);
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

}  // namespace

TORCH_LIBRARY_FRAGMENT(hy4_sm70, m) {
  m.def("w8_head_projection(Tensor x, Tensor packed, int n, int group_size) -> Tensor");
  m.impl("w8_head_projection", c10::DispatchKey::CUDA, &head_projection);
  m.impl("w8_head_projection", c10::DispatchKey::Meta, &head_projection_meta);
  m.def("w8_head_top1_pair(Tensor x, Tensor packed, int n, int valid_n, int group_size, int vocab_start) -> Tensor");
  m.impl("w8_head_top1_pair", c10::DispatchKey::CUDA, &head_top1_pair);
  m.impl("w8_head_top1_pair", c10::DispatchKey::Meta, &head_top1_pair_meta);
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
}
