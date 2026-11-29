// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/library.h>

namespace {

template <typename T>
__device__ float as_float(T value) {
  return static_cast<float>(value);
}
template <>
__device__ float as_float(half value) {
  return __half2float(value);
}

// One output channel per warp. All input rows reuse the same vector loads.
template <int M, typename T, int WarpsPerChannel>
__global__ void skinny(const T* x, const half* w, T* y, int n, int k) {
  constexpr int kThreadsPerChannel = 32 * WarpsPerChannel;
  constexpr int kChannels = 128 / kThreadsPerChannel;
  const int channel = blockIdx.x * kChannels + threadIdx.x / kThreadsPerChannel;
  if (channel >= n) return;
  const int lane = threadIdx.x % kThreadsPerChannel;
  float sums[M][2] = {};
  const auto* weight = reinterpret_cast<const uint4*>(w + int64_t(channel) * k);
  for (int chunk = lane; chunk < k / 8; chunk += kThreadsPerChannel) {
    const uint4 packed = __ldg(weight + chunk);
    const auto* values = reinterpret_cast<const half*>(&packed);
#pragma unroll
    for (int row = 0; row < M; ++row) {
      const T* input = x + row * k + chunk * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sums[row][i % 2] = fmaf(as_float(input[i]), as_float(values[i]),
                                sums[row][i % 2]);
      }
    }
  }
  __shared__ float partials[M][4];
#pragma unroll
  for (int row = 0; row < M; ++row) {
    float sum = sums[row][0] + sums[row][1];
#pragma unroll
    for (int shift = 16; shift > 0; shift /= 2) {
      sum += __shfl_down_sync(0xffffffffu, sum, shift);
    }
    if constexpr (WarpsPerChannel > 1) {
      if (lane % 32 == 0) partials[row][threadIdx.x / 32] = sum;
    } else {
      if (lane == 0) y[row * n + channel] = static_cast<T>(sum);
    }
  }
  if constexpr (WarpsPerChannel > 1) {
    __syncthreads();
    if (lane < M) {
      float sum = partials[lane][0];
#pragma unroll
      for (int i = 1; i < WarpsPerChannel; ++i) sum += partials[lane][i];
      y[lane * n + channel] = static_cast<T>(sum);
    }
  }
}

template <typename T, int WarpsPerChannel>
void launch(const T* x, const half* w, T* out, int m, int n, int k,
            cudaStream_t stream) {
  const int blocks = (n * WarpsPerChannel + 3) / 4;
#define LAUNCH_ROWS(rows)                                                        \
  case rows:                                                                     \
    skinny<rows, T, WarpsPerChannel><<<blocks, 128, 0, stream>>>(x, w, out, n, k); \
    break
  switch (m) {
    LAUNCH_ROWS(1);
    LAUNCH_ROWS(2);
    LAUNCH_ROWS(3);
    LAUNCH_ROWS(4);
  }
#undef LAUNCH_ROWS
}

at::Tensor dense_gemv(const at::Tensor& x, const at::Tensor& weight) {
  TORCH_CHECK(x.is_cuda() && x.device() == weight.device(),
              "Hy4 dense GEMV requires tensors on the same CUDA device.");
  TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() &&
              x.dim() == 2 && weight.dim() == 2 &&
              x.size(0) >= 1 && x.size(0) <= 4 &&
              x.size(1) > 0 && x.size(1) == weight.size(1) && x.size(1) % 8 == 0 &&
              weight.size(0) > 0 && weight.storage_offset() % 8 == 0 &&
              weight.scalar_type() == at::kHalf &&
              x.scalar_type() == at::kFloat,
              "Unsupported Hy4 dense GEMV shape, layout or dtype.");
  const c10::cuda::CUDAGuard guard(x.device());
  auto out = at::empty({x.size(0), weight.size(0)}, x.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* w = reinterpret_cast<const half*>(weight.const_data_ptr<at::Half>());
  launch<float, 4>(x.const_data_ptr<float>(), w, out.data_ptr<float>(),
                   x.size(0), weight.size(0), x.size(1), stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}


// =========================================================================
// Native SM70 CUDA Engram kernels (eliminates ALL Engram Triton cold JIT!)
// =========================================================================

template <int N>
struct HalfPtrs {
  const half* p[N];
};

template <int N>
__device__ __forceinline__ const half* select_half_ptr(const HalfPtrs<N>& arr, int idx) {
  const half* r = arr.p[0];
#pragma unroll
  for (int i = 1; i < N; ++i) {
    if (idx == i) r = arr.p[i];
  }
  return r;
}

__device__ __forceinline__ float engram_e4m3fn_to_fp32(uint8_t b) {
  const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  if (exp == 0u) {
    if (man == 0u) return __uint_as_float(sign);
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return (b & 0x80u) ? -v : v;
  }
  if (exp == 15u && man == 7u) return __uint_as_float(sign | 0x7FC00000u);
  const uint32_t f_exp = (exp + 120u) << 23;
  const uint32_t f_man = man << 20;
  return __uint_as_float(sign | f_exp | f_man);
}

__device__ __forceinline__ float engram_bf16_to_fp32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float engram_round_bf16_to_fp32(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7F800000u) == 0x7F800000u) return x;  // NaN / Inf
  const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return __uint_as_float(r & 0xFFFF0000u);
}

__device__ __forceinline__ float engram_block_sum_256(float val, volatile float* smem) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, off));
  }
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  if (tid == 0) {
    float s = smem[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) s = __fadd_rn(s, smem[w]);
    smem[8] = s;
  }
  __syncthreads();
  return smem[8];
}

template <typename IdT, typename MapT>
__global__ void __launch_bounds__(128, 4) engram_hash_ids_kernel(
    const IdT* __restrict__ input_ids,
    const int32_t* __restrict__ query_start_loc,
    const IdT* __restrict__ lookback,
    const MapT* __restrict__ token_maps,
    const int64_t* __restrict__ map_sizes,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ primes,
    const int64_t* __restrict__ offsets,
    int32_t* __restrict__ output,
    int num_tokens,
    int num_actual_tokens,
    int num_queries,
    int64_t pad_token_id,
    int64_t map_stride,
    int num_heads,
    int max_ngram) {
  const int token = blockIdx.x * blockDim.x + threadIdx.x;
  const int layer = blockIdx.y;
  if (token >= num_tokens) return;

  const int total_limit = min(num_actual_tokens, query_start_loc[num_queries]);
  const bool live_token = (token < total_limit);
  const int total_heads = (max_ngram - 1) * num_heads;
  int32_t* dst = output + (static_cast<int64_t>(layer) * num_tokens + token) * total_heads;

  if (!live_token) {
    for (int c = 0; c < total_heads; ++c) dst[c] = -1;
    return;
  }

  const int64_t current = static_cast<int64_t>(input_ids[token]);
  if (current == pad_token_id) {
    for (int c = 0; c < total_heads; ++c) dst[c] = -1;
    return;
  }

  int lo = 0, hi = num_queries;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (token >= query_start_loc[mid + 1]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const int req = min(lo, num_queries - 1);
  const int start = query_start_loc[req];
  const MapT* layer_map = token_maps + static_cast<int64_t>(layer) * map_stride;
  const int64_t pad = static_cast<int64_t>(layer_map[pad_token_id]);
  const int64_t size = static_cast<int64_t>(map_sizes[layer]);
  const int64_t* layer_mult = multipliers + static_cast<int64_t>(layer) * max_ngram;
  const int64_t* layer_primes = primes + static_cast<int64_t>(layer) * total_heads;
  const int64_t* layer_offsets = offsets + static_cast<int64_t>(layer) * total_heads;

  int64_t rolling = 0;
  for (int shift = 0; shift < max_ngram; ++shift) {
    int64_t original = pad_token_id;
    if (token - shift >= start) {
      original = static_cast<int64_t>(input_ids[token - shift]);
    } else {
      const int col = (max_ngram - 1) + token - start - shift;
      if (col >= 0 && col < max_ngram - 1) {
        original = static_cast<int64_t>(lookback[static_cast<int64_t>(req) * (max_ngram - 1) + col]);
      }
    }
    const int64_t source =
        (original >= 0 && original < size) ? static_cast<int64_t>(layer_map[original]) : pad;
    rolling ^= source * layer_mult[shift];
    if (shift > 0) {
      const int col_base = (shift - 1) * num_heads;
      for (int h = 0; h < num_heads; ++h) {
        const int col = col_base + h;
        const int64_t pr = layer_primes[col];
        int64_t rem = rolling % pr;
        if (rem < 0) rem += pr;
        dst[col] = static_cast<int32_t>(rem + layer_offsets[col]);
      }
    }
  }
}

void engram_hash_ids_sm70(
    const at::Tensor& input_ids,
    const at::Tensor& query_start_loc,
    const at::Tensor& lookback,
    const at::Tensor& token_maps,
    const at::Tensor& map_sizes,
    const at::Tensor& multipliers,
    const at::Tensor& primes,
    const at::Tensor& offsets,
    at::Tensor& output,
    int64_t num_actual_tokens,
    int64_t pad_token_id) {
  const int num_tokens = static_cast<int>(input_ids.numel());
  const int num_layers = static_cast<int>(multipliers.size(0));
  const int max_ngram = static_cast<int>(multipliers.size(1));
  const int total_heads = static_cast<int>(primes.size(1));
  const int num_heads = total_heads / (max_ngram - 1);
  const int num_queries = static_cast<int>(query_start_loc.numel()) - 1;
  if (num_tokens == 0) return;

  const c10::cuda::CUDAGuard guard(input_ids.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((num_tokens + 127) / 128, num_layers);
  const bool id64 = input_ids.scalar_type() == at::kLong;
  const bool map64 = token_maps.scalar_type() == at::kLong;
  auto qsl_c = query_start_loc.scalar_type() == at::kInt
                   ? query_start_loc.contiguous()
                   : query_start_loc.to(at::kInt).contiguous();
  auto ms_c = map_sizes.scalar_type() == at::kLong
                  ? map_sizes.contiguous()
                  : map_sizes.to(at::kLong).contiguous();
  auto lb_c = (lookback.scalar_type() == input_ids.scalar_type())
                  ? lookback.contiguous()
                  : lookback.to(input_ids.scalar_type()).contiguous();
  if (id64 && map64) {
    engram_hash_ids_kernel<int64_t, int64_t><<<grid, 128, 0, stream>>>(
        input_ids.const_data_ptr<int64_t>(), qsl_c.const_data_ptr<int32_t>(),
        lb_c.const_data_ptr<int64_t>(), token_maps.const_data_ptr<int64_t>(),
        ms_c.const_data_ptr<int64_t>(), multipliers.const_data_ptr<int64_t>(),
        primes.const_data_ptr<int64_t>(), offsets.const_data_ptr<int64_t>(),
        output.mutable_data_ptr<int32_t>(), num_tokens, static_cast<int>(num_actual_tokens),
        num_queries, pad_token_id, token_maps.size(1), num_heads, max_ngram);
  } else if (id64 && !map64) {
    engram_hash_ids_kernel<int64_t, int32_t><<<grid, 128, 0, stream>>>(
        input_ids.const_data_ptr<int64_t>(), qsl_c.const_data_ptr<int32_t>(),
        lb_c.const_data_ptr<int64_t>(), token_maps.const_data_ptr<int32_t>(),
        ms_c.const_data_ptr<int64_t>(), multipliers.const_data_ptr<int64_t>(),
        primes.const_data_ptr<int64_t>(), offsets.const_data_ptr<int64_t>(),
        output.mutable_data_ptr<int32_t>(), num_tokens, static_cast<int>(num_actual_tokens),
        num_queries, pad_token_id, token_maps.size(1), num_heads, max_ngram);
  } else if (!id64 && map64) {
    engram_hash_ids_kernel<int32_t, int64_t><<<grid, 128, 0, stream>>>(
        input_ids.const_data_ptr<int32_t>(), qsl_c.const_data_ptr<int32_t>(),
        lb_c.const_data_ptr<int32_t>(), token_maps.const_data_ptr<int64_t>(),
        ms_c.const_data_ptr<int64_t>(), multipliers.const_data_ptr<int64_t>(),
        primes.const_data_ptr<int64_t>(), offsets.const_data_ptr<int64_t>(),
        output.mutable_data_ptr<int32_t>(), num_tokens, static_cast<int>(num_actual_tokens),
        num_queries, pad_token_id, token_maps.size(1), num_heads, max_ngram);
  } else {
    engram_hash_ids_kernel<int32_t, int32_t><<<grid, 128, 0, stream>>>(
        input_ids.const_data_ptr<int32_t>(), qsl_c.const_data_ptr<int32_t>(),
        lb_c.const_data_ptr<int32_t>(), token_maps.const_data_ptr<int32_t>(),
        ms_c.const_data_ptr<int64_t>(), multipliers.const_data_ptr<int64_t>(),
        primes.const_data_ptr<int64_t>(), offsets.const_data_ptr<int64_t>(),
        output.mutable_data_ptr<int32_t>(), num_tokens, static_cast<int>(num_actual_tokens),
        num_queries, pad_token_id, token_maps.size(1), num_heads, max_ngram);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engram_hash_ids_sm70_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    at::Tensor&, int64_t, int64_t) {}

// One warp (32 threads) per (token, head) for DIM <= 128 (or 64/32): exact E4M3FN -> BF16 -> RMSNorm.
__global__ void __launch_bounds__(32, 8) engram_gather_kernel(
    const uint8_t* __restrict__ storage,
    const int32_t* __restrict__ ids,
    half* __restrict__ output,
    HalfPtrs<32> norm_ptrs,
    int has_norm,
    int64_t vocab_start,
    int64_t local_rows,
    int64_t ids_stride_t,
    int64_t ids_stride_h,
    int head_start,
    int local_heads,
    int dim,
    float eps) {
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t index =
      static_cast<int64_t>(ids[token * ids_stride_t + (head_start + head) * ids_stride_h]) -
      vocab_start;
  const bool owned = (index >= 0 && index < local_rows);
  const uint16_t* scales = reinterpret_cast<const uint16_t*>(storage + local_rows * dim);
  const float scale = owned ? engram_bf16_to_fp32(scales[index]) : 0.0f;

  float vals[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    float v = 0.0f;
    if (d < dim) {
      const uint8_t raw = owned ? storage[index * dim + d] : 0u;
      v = __fmul_rn(engram_e4m3fn_to_fp32(raw), scale);
      if (has_norm) v = engram_round_bf16_to_fp32(v);
      sq = __fadd_rn(sq, __fmul_rn(v, v));
    }
    vals[i] = v;
  }
  float rrms = 1.0f;
  if (has_norm) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
    }
    rrms = rsqrtf(__fadd_rn(__fdiv_rn(sq, static_cast<float>(dim)), eps));
  }
  half* dst = output + (token * local_heads + head) * dim;
  const half* gamma = has_norm ? select_half_ptr(norm_ptrs, head) : nullptr;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    if (d < dim) {
      float v = vals[i];
      if (has_norm) {
        v = __fmul_rn(__fmul_rn(v, rrms), __half2float(__ldg(gamma + d)));
      }
      dst[d] = __float2half_rn(v);
    }
  }
}

void engram_gather_sm70(
    int64_t uva_ptr,
    const at::Tensor& hashes,
    at::Tensor& output,
    const std::vector<at::Tensor>& norm_weights,
    int64_t vocab_start,
    int64_t local_rows,
    int64_t head_start,
    int64_t local_heads,
    int64_t dim) {
  const int num_tokens = static_cast<int>(hashes.size(0));
  if (num_tokens == 0 || local_heads == 0) return;
  TORCH_CHECK(dim <= 256 && local_heads <= 32 && output.scalar_type() == at::kHalf);
  HalfPtrs<32> nptrs{};
  const int has_norm = norm_weights.empty() ? 0 : 1;
  if (has_norm) {
    TORCH_CHECK(static_cast<int>(norm_weights.size()) == local_heads);
    for (int i = 0; i < local_heads; ++i) {
      nptrs.p[i] = reinterpret_cast<const half*>(norm_weights[i].const_data_ptr<at::Half>());
    }
  }
  const c10::cuda::CUDAGuard guard(output.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(local_heads));
  engram_gather_kernel<<<grid, 32, 0, stream>>>(
      reinterpret_cast<const uint8_t*>(uva_ptr),
      hashes.const_data_ptr<int32_t>(),
      reinterpret_cast<half*>(output.mutable_data_ptr<at::Half>()),
      nptrs, has_norm, vocab_start, local_rows, hashes.stride(0), hashes.stride(1),
      static_cast<int>(head_start), static_cast<int>(local_heads), static_cast<int>(dim),
      1.1920928955078125e-7f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engram_gather_sm70_meta(
    int64_t, const at::Tensor&, at::Tensor&, const std::vector<at::Tensor>&,
    int64_t, int64_t, int64_t, int64_t, int64_t) {}

__global__ void __launch_bounds__(32, 8) engram_dequant_norm_kernel(
    const uint8_t* __restrict__ raw_ptr,
    const uint16_t* __restrict__ scale_ptr,
    const uint8_t* __restrict__ owned_ptr,
    half* __restrict__ output,
    HalfPtrs<32> norm_ptrs,
    int has_norm,
    int local_heads,
    int dim,
    float eps) {
  const int64_t token = blockIdx.x;
  const int head = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t row_id = token * local_heads + head;
  const bool owned = (owned_ptr[row_id] != 0);
  const float scale = owned ? engram_bf16_to_fp32(scale_ptr[row_id]) : 0.0f;

  float vals[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    float v = 0.0f;
    if (d < dim) {
      const uint8_t raw = owned ? raw_ptr[row_id * dim + d] : 0u;
      v = __fmul_rn(engram_e4m3fn_to_fp32(raw), scale);
      if (has_norm) v = engram_round_bf16_to_fp32(v);
      sq = __fadd_rn(sq, __fmul_rn(v, v));
    }
    vals[i] = v;
  }
  float rrms = 1.0f;
  if (has_norm) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
    }
    rrms = rsqrtf(__fadd_rn(__fdiv_rn(sq, static_cast<float>(dim)), eps));
  }
  half* dst = output + row_id * dim;
  const half* gamma = has_norm ? select_half_ptr(norm_ptrs, head) : nullptr;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane + i * 32;
    if (d < dim) {
      float v = vals[i];
      if (has_norm) {
        v = __fmul_rn(__fmul_rn(v, rrms), __half2float(__ldg(gamma + d)));
      }
      dst[d] = __float2half_rn(v);
    }
  }
}

void engram_dequant_norm_sm70(
    const at::Tensor& raw,
    const at::Tensor& scale,
    const at::Tensor& owned,
    at::Tensor& output,
    const std::vector<at::Tensor>& norm_weights,
    int64_t local_heads,
    int64_t dim) {
  const int num_tokens = static_cast<int>(raw.size(0) / local_heads);
  if (num_tokens == 0 || local_heads == 0) return;
  TORCH_CHECK(dim <= 256 && local_heads <= 32 && output.scalar_type() == at::kHalf);
  HalfPtrs<32> nptrs{};
  const int has_norm = norm_weights.empty() ? 0 : 1;
  if (has_norm) {
    TORCH_CHECK(static_cast<int>(norm_weights.size()) == local_heads);
    for (int i = 0; i < local_heads; ++i) {
      nptrs.p[i] = reinterpret_cast<const half*>(norm_weights[i].const_data_ptr<at::Half>());
    }
  }
  const c10::cuda::CUDAGuard guard(output.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(local_heads));
  engram_dequant_norm_kernel<<<grid, 32, 0, stream>>>(
      raw.const_data_ptr<uint8_t>(),
      reinterpret_cast<const uint16_t*>(scale.const_data_ptr<at::BFloat16>()),
      owned.const_data_ptr<uint8_t>(),
      reinterpret_cast<half*>(output.mutable_data_ptr<at::Half>()),
      nptrs, has_norm, static_cast<int>(local_heads), static_cast<int>(dim),
      1.1920928955078125e-7f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void engram_dequant_norm_sm70_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&,
    const std::vector<at::Tensor>&, int64_t, int64_t) {}

// Fused Engram gate + value residual kernel (always fused, 256 threads per (token, channel)).
__global__ void __launch_bounds__(256, 4) engram_apply_kernel(
    const half* __restrict__ hidden,
    const int32_t* __restrict__ hashes,
    HalfPtrs<8> key_ptrs,
    const half* __restrict__ value_ptr,
    HalfPtrs<8> key_gamma_ptrs,
    HalfPtrs<8> query_gamma_ptrs,
    const half* __restrict__ gamma_ptr,
    HalfPtrs<8> scale_ptrs,
    half* __restrict__ output,
    int64_t stride_t,
    int64_t stride_c,
    int64_t stride_d,
    int64_t ids_stride_t,
    int64_t ids_stride_h,
    int64_t key_stride_t,
    int64_t val_stride_t,
    int dim,
    int hc,
    int hash_cols,
    float eps,
    float dot_scale) {
  __shared__ volatile float smem[9];
  __shared__ int s_valid;
  const int64_t token = blockIdx.x;
  const int ch = blockIdx.y;
  const int tid = threadIdx.x;

  if (tid == 0) {
    int ok = 0;
    const int32_t* hrow = hashes + token * ids_stride_t;
    for (int c = 0; c < hash_cols; ++c) {
      if (hrow[c * ids_stride_h] >= 0) {
        ok = 1;
        break;
      }
    }
    s_valid = ok;
  }

  const half* q_src = hidden + token * stride_t + ch * stride_c;
  const half* k_src = select_half_ptr(key_ptrs, ch) + token * key_stride_t;
  const half* v_src = value_ptr + token * val_stride_t;
  const half* kg = select_half_ptr(key_gamma_ptrs, ch);
  const half* qg = select_half_ptr(query_gamma_ptrs, ch);
  const half* sc = select_half_ptr(scale_ptrs, ch);

  float k_sq = 0.0f, q_sq = 0.0f, v_sq = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    const float kv = __half2float(__ldg(k_src + d));
    const float qv = __half2float(__ldg(q_src + d * stride_d));
    const float vv = __half2float(__ldg(v_src + d));
    k_sq = __fadd_rn(k_sq, __fmul_rn(kv, kv));
    q_sq = __fadd_rn(q_sq, __fmul_rn(qv, qv));
    v_sq = __fadd_rn(v_sq, __fmul_rn(vv, vv));
  }
  const float inv_dim = 1.0f / static_cast<float>(dim);
  const float k_rrms = rsqrtf(__fadd_rn(__fmul_rn(engram_block_sum_256(k_sq, smem), inv_dim), eps));
  const float q_rrms = rsqrtf(__fadd_rn(__fmul_rn(engram_block_sum_256(q_sq, smem), inv_dim), eps));
  const float v_rrms = rsqrtf(__fadd_rn(__fmul_rn(engram_block_sum_256(v_sq, smem), inv_dim), eps));

  float dot_part = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    const float kv = __fmul_rn(__fmul_rn(__half2float(__ldg(k_src + d)), k_rrms),
                               __half2float(__ldg(kg + d)));
    const float qv = __fmul_rn(__fmul_rn(__half2float(__ldg(q_src + d * stride_d)), q_rrms),
                               __half2float(__ldg(qg + d)));
    dot_part = __fadd_rn(dot_part, __fmul_rn(kv, qv));
  }
  const float dot = __fmul_rn(engram_block_sum_256(dot_part, smem), dot_scale);
  const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
  const float signed_m = (dot > 0.0f) ? mag : ((dot < 0.0f) ? -mag : 0.0f);
  const float gate = 1.0f / (1.0f + expf(-signed_m));
  const bool valid = (s_valid != 0);

  half* dst = output + (token * hc + ch) * dim;
  for (int d = tid; d < dim; d += 256) {
    const float res = __half2float(__ldg(q_src + d * stride_d));
    if (!valid) {
      dst[d] = __float2half_rn(res);
    } else {
      const float vv = __half2float(__ldg(v_src + d));
      const float sig = __fmul_rn(__fmul_rn(__half2float(__ldg(gamma_ptr + d)), vv), v_rrms);
      const float s = __half2float(__ldg(sc + d));
      const float delta = __half2float(__float2half_rn(__fmul_rn(__fadd_rn(gate, s), sig)));
      dst[d] = __float2half_rn(__fadd_rn(res, delta));
    }
  }
}

at::Tensor engram_apply_sm70(
    const at::Tensor& hidden,
    const at::Tensor& hashes,
    const std::vector<at::Tensor>& keys,
    const at::Tensor& value,
    const std::vector<at::Tensor>& key_weights,
    const std::vector<at::Tensor>& query_weights,
    const at::Tensor& gamma,
    const std::vector<at::Tensor>& scales) {
  const int num_tokens = static_cast<int>(hidden.size(0));
  const int hc = static_cast<int>(hidden.size(1));
  const int dim = static_cast<int>(hidden.size(2));
  TORCH_CHECK(hidden.is_cuda() && hidden.scalar_type() == at::kHalf &&
              value.scalar_type() == at::kHalf && gamma.scalar_type() == at::kHalf &&
              hc >= 1 && hc <= 8 &&
              static_cast<int>(keys.size()) == hc &&
              static_cast<int>(key_weights.size()) == hc &&
              static_cast<int>(query_weights.size()) == hc &&
              static_cast<int>(scales.size()) == hc);
  const c10::cuda::CUDAGuard guard(hidden.device());
  auto output = at::empty({num_tokens, hc, dim}, hidden.options());
  if (num_tokens == 0) return output;
  HalfPtrs<8> kp{}, kgp{}, qgp{}, scp{};
  for (int c = 0; c < hc; ++c) {
    kp.p[c] = reinterpret_cast<const half*>(keys[c].const_data_ptr<at::Half>());
    kgp.p[c] = reinterpret_cast<const half*>(key_weights[c].const_data_ptr<at::Half>());
    qgp.p[c] = reinterpret_cast<const half*>(query_weights[c].const_data_ptr<at::Half>());
    scp.p[c] = reinterpret_cast<const half*>(scales[c].const_data_ptr<at::Half>());
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(num_tokens), static_cast<unsigned>(hc));
  engram_apply_kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<const half*>(hidden.const_data_ptr<at::Half>()),
      hashes.const_data_ptr<int32_t>(),
      kp,
      reinterpret_cast<const half*>(value.const_data_ptr<at::Half>()),
      kgp, qgp,
      reinterpret_cast<const half*>(gamma.const_data_ptr<at::Half>()),
      scp,
      reinterpret_cast<half*>(output.mutable_data_ptr<at::Half>()),
      hidden.stride(0), hidden.stride(1), hidden.stride(2),
      hashes.stride(0), hashes.stride(1),
      keys[0].stride(0), value.stride(0),
      dim, hc, static_cast<int>(hashes.size(1)),
      1.1920928955078125e-7f, 1.0f / sqrtf(static_cast<float>(dim)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

at::Tensor engram_apply_sm70_meta(
    const at::Tensor& hidden, const at::Tensor&, const std::vector<at::Tensor>&,
    const at::Tensor&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
    const at::Tensor&, const std::vector<at::Tensor>&) {
  return at::empty(hidden.sizes(), hidden.options());
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hy4_sm70, m) {
  m.def("dense_gemv(Tensor x, Tensor weight) -> Tensor");
  m.impl("dense_gemv", c10::DispatchKey::CUDA, &dense_gemv);
  m.def("engram_hash_ids_sm70(Tensor input_ids, Tensor query_start_loc, Tensor lookback, "
        "Tensor token_maps, Tensor map_sizes, Tensor multipliers, Tensor primes, "
        "Tensor offsets, Tensor(a!) output, int num_actual_tokens, int pad_token_id) -> ()");
  m.impl("engram_hash_ids_sm70", c10::DispatchKey::CUDA, &engram_hash_ids_sm70);
  m.impl("engram_hash_ids_sm70", c10::DispatchKey::Meta, &engram_hash_ids_sm70_meta);
  m.def("engram_gather_sm70(int uva_ptr, Tensor hashes, Tensor(a!) output, "
        "Tensor[] norm_weights, int vocab_start, int local_rows, int head_start, "
        "int local_heads, int dim) -> ()");
  m.impl("engram_gather_sm70", c10::DispatchKey::CUDA, &engram_gather_sm70);
  m.impl("engram_gather_sm70", c10::DispatchKey::Meta, &engram_gather_sm70_meta);
  m.def("engram_dequant_norm_sm70(Tensor raw, Tensor scale, Tensor owned, "
        "Tensor(a!) output, Tensor[] norm_weights, int local_heads, int dim) -> ()");
  m.impl("engram_dequant_norm_sm70", c10::DispatchKey::CUDA, &engram_dequant_norm_sm70);
  m.impl("engram_dequant_norm_sm70", c10::DispatchKey::Meta, &engram_dequant_norm_sm70_meta);
  m.def("engram_apply_sm70(Tensor hidden, Tensor hashes, Tensor[] keys, Tensor value, "
        "Tensor[] key_weights, Tensor[] query_weights, Tensor gamma, Tensor[] scales) -> Tensor");
  m.impl("engram_apply_sm70", c10::DispatchKey::CUDA, &engram_apply_sm70);
  m.impl("engram_apply_sm70", c10::DispatchKey::Meta, &engram_apply_sm70_meta);
}
