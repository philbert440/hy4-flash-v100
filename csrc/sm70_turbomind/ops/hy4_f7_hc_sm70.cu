// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include <cstring>
#include <torch/library.h>

namespace {
constexpr int kHidden = 3072;
constexpr int kChannels = 4;
constexpr int kWidth = kHidden * kChannels;
constexpr int kGates = 2 * kChannels;
constexpr int kThreads = 128;
constexpr int kChunks = kWidth / kThreads;
constexpr int kFields = kGates + 1;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset; offset >>= 1) {
    value += __shfl_down_sync(0xffffffff, value, offset);
  }
  return value;
}

__device__ __forceinline__ float load_half_cg(const half* addr) {
  return __half2float(__ushort_as_half(
      __ldcg(reinterpret_cast<const unsigned short*>(addr))));
}

__device__ __forceinline__ float gate(float value, float rms, float scale,
                                      float bias) {
  const float logit = __fadd_rn(__fmul_rn(__fmul_rn(value, rms), scale), bias);
  return __fdividef(1.f, 1.f + __expf(-logit));
}

struct Bridge {
  const half* residual;
  const half* previous;
  const float* previous_post;
  const float* weight;
  const float* scale;
  const float* base;
  half* updated;
  half* reduced;
  float* post;
  float* partial;
  int rows;
  float norm_eps;
  float hc_eps;
  float magnitude;
  const half* rms_weight;
  float rms_eps;
};

struct alignas(16) Half8 {
  half data[8];
};

template <int Threads = kThreads>
__device__ __forceinline__ void mix_and_rms(Bridge p, int row,
                                             volatile float scratch[kFields][4]) {
  // Keep the 384 logical vectors and stock variance grouping. Map
  // one or three vectors to each physical thread, depending on CTA size.
  constexpr int kWarps = Threads / 32;
  constexpr int kVectors = kHidden / 8;
  constexpr int kParts = kVectors / Threads;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  __shared__ float warp_variance[kParts * kWarps];
  __shared__ float inverse_rms;
  Half8 values[kParts];
#pragma unroll
  for (int part = 0; part < kParts; ++part) {
    const int vector = tid + part * Threads;
    float mix[8]{};
#pragma unroll
    for (int channel = 0; channel < kChannels; ++channel) {
      const auto* source = reinterpret_cast<const uint4*>(p.updated) +
                           (row * kChannels + channel) * kVectors + vector;
      const uint4 packed = __ldcg(source);
      const auto* activation = reinterpret_cast<const half*>(&packed);
      const float g = scratch[channel + 1][1];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        mix[i] = __fadd_rn(mix[i], __fmul_rn(__half2float(activation[i]), g));
    }
    float variance = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      values[part].data[i] = __float2half_rn(mix[i]);
      const float x = __half2float(values[part].data[i]);
      variance = fmaf(x, x, variance);
    }
    if constexpr (Threads != kThreads) __syncwarp();
    // CUB BlockReduce uses ascending shuffle offsets and adds warp
    // aggregates in warp-index order for the stock C1/C4 norm.
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2)
      variance += __shfl_down_sync(0xffffffff, variance, offset);
    if (lane == 0) warp_variance[part * kWarps + warp] = variance;
  }
  __syncthreads();
  if (tid == 0) {
    float sum = warp_variance[0];
#pragma unroll
    for (int i = 1; i < kParts * kWarps; ++i) sum += warp_variance[i];
    inverse_rms = rsqrtf(sum / kHidden + p.rms_eps);
  }
  __syncthreads();
  const auto* gamma = reinterpret_cast<const Half8*>(p.rms_weight);
  auto* output = reinterpret_cast<Half8*>(p.reduced) + row * kVectors;
#pragma unroll
  for (int part = 0; part < kParts; ++part) {
    const int vector = tid + part * Threads;
    const Half8 weight = gamma[vector];
    Half8 normalized;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      normalized.data[i] = __float2half_rn(
          __half2float(values[part].data[i]) * inverse_rms *
          __half2float(weight.data[i]));
    output[vector] = normalized;
  }
}

template <bool HasPrevious, bool Normalize>
__global__ void hy4_f7_hc_bridge(Bridge p) {
  const auto grid = cooperative_groups::this_grid();
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  __shared__ volatile float scratch[kFields][kThreads / 32];

  // One coalesced 128-column slice computes contributions to all eight
  // gates and the norm. Materialize the original post gate's FP16 cast.
  for (int tile = blockIdx.x; tile < p.rows * kChunks; tile += gridDim.x) {
    const int row = tile / kChunks;
    const int col = (tile % kChunks) * kThreads + tid;
    const int idx = row * kWidth + col;
    float x = __half2float(p.residual[idx]);
    if constexpr (HasPrevious) {
      const float y = __half2float(p.previous[row * kHidden + col % kHidden]);
      const float g = p.previous_post[row * kChannels + col / kHidden];
      const half rounded = __float2half_rn(__fadd_rn(x, __fmul_rn(g, y)));
      x = __half2float(rounded);
    }
    p.updated[idx] = __float2half_rn(x);
    float sq = warp_sum(__fmul_rn(x, x));
    if (lane == 0) scratch[0][warp] = sq;
#pragma unroll
    for (int field = 1; field < kFields; ++field) {
      float dot = warp_sum(__fmul_rn(x, p.weight[(field - 1) * kWidth + col]));
      if (lane == 0) scratch[field][warp] = dot;
    }
    __syncthreads();
    if (tid < kFields) {
      float total = scratch[tid][0];
#pragma unroll
      for (int w = 1; w < kThreads / 32; ++w) total += scratch[tid][w];
      p.partial[tid * (p.rows * kChunks) + tile] = total;
    }
    __syncthreads();
  }

  grid.sync();

  // Repeat the inexpensive final gate reduction for each 128-column
  // output tile. All cross-phase reads use L2-coherent loads on Volta.
  constexpr int kTiles = Normalize ? 1 : kHidden / kThreads;
  for (int tile = blockIdx.x; tile < p.rows * kTiles; tile += gridDim.x) {
    const int row = tile / kTiles;
    const int col = (tile % kTiles) * kThreads + tid;
    for (int field = warp; field < kFields; field += kThreads / 32) {
      const float* values = p.partial + (field * p.rows + row) * kChunks;
      float total = 0.f;
#pragma unroll
      for (int part = 0; part < kChunks; part += 32)
        total += __ldcg(values + part + lane);
      total = warp_sum(total);
      if (lane == 0) scratch[field][0] = total;
    }
    __syncthreads();
    const float rms = rsqrtf(scratch[0][0] / kWidth + p.norm_eps);
    if (tile % kTiles == 0 && tid < kChannels) {
      const float g = gate(scratch[1 + kChannels + tid][0], rms, p.scale[1],
                           p.base[kChannels + tid]);
      p.post[row * kChannels + tid] =
          __fadd_rn(__fmul_rn(p.magnitude, g), p.hc_eps);
    }
    if (tid < kChannels) {
      scratch[tid + 1][1] =
          gate(scratch[tid + 1][0], rms, p.scale[0], p.base[tid]) + p.hc_eps;
    }
    __syncthreads();
    if constexpr (Normalize) {
      mix_and_rms(p, row, scratch);
    } else {
      const half* mixed = p.updated;
      float result = 0.f;
  #pragma unroll
      for (int c = 0; c < kChannels; ++c) {
        const float x = load_half_cg(mixed + row * kWidth + c * kHidden + col);
        result = __fadd_rn(result, __fmul_rn(x, scratch[c + 1][1]));
      }
      p.reduced[row * kHidden + col] = __float2half_rn(result);
    }
    __syncthreads();
  }
}

template <bool HasPrevious>
__global__ void hy4_bridge_slice(Bridge p) {
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int tile = blockIdx.x;
  __shared__ volatile float scratch[kFields][kThreads / 32];

  const int row = tile / kChunks;
  const int col = (tile % kChunks) * kThreads + tid;
  const int idx = row * kWidth + col;
  float x = __half2float(p.residual[idx]);
  if constexpr (HasPrevious) {
    const float y = __half2float(p.previous[row * kHidden + col % kHidden]);
    const float g = p.previous_post[row * kChannels + col / kHidden];
    const half rounded = __float2half_rn(__fadd_rn(x, __fmul_rn(g, y)));
    x = __half2float(rounded);
  }
  p.updated[idx] = __float2half_rn(x);
  float products[kFields];
  products[0] = __fmul_rn(x, x);
#pragma unroll
  for (int field = 1; field < kFields; ++field)
    products[field] = __fmul_rn(x, p.weight[(field - 1) * kWidth + col]);
  __syncwarp();
#pragma unroll
  for (int field = 0; field < kFields; ++field)
    products[field] = warp_sum(products[field]);
  if (lane == 0) {
#pragma unroll
    for (int field = 0; field < kFields; ++field)
      scratch[field][warp] = products[field];
  }
  __syncthreads();
  if (tid < kFields) {
    float total = scratch[tid][0];
#pragma unroll
    for (int w = 1; w < kThreads / 32; ++w) total += scratch[tid][w];
    p.partial[tid * (p.rows * kChunks) + tile] = total;
  }
}

template <bool Normalize, int Threads = kThreads>
__global__ void hy4_bridge_mix(Bridge p) {
  constexpr int kTiles = Normalize ? 1 : kHidden / kThreads;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int tile = blockIdx.x;
  __shared__ volatile float scratch[kFields][kThreads / 32];

  const int row = tile / kTiles;
  const int col = (tile % kTiles) * kThreads + tid;
  for (int field = warp; field < kFields; field += Threads / 32) {
    const float* values = p.partial + (field * p.rows + row) * kChunks;
    float total = 0.f;
#pragma unroll
    for (int part = 0; part < kChunks; part += 32)
      total += __ldcg(values + part + lane);
    __syncwarp();
    total = warp_sum(total);
    if (lane == 0) scratch[field][0] = total;
  }
  __syncthreads();
  const float rms = rsqrtf(scratch[0][0] / kWidth + p.norm_eps);
  if (tile % kTiles == 0 && tid < kChannels) {
    const float g = gate(scratch[1 + kChannels + tid][0], rms, p.scale[1],
                         p.base[kChannels + tid]);
    p.post[row * kChannels + tid] =
        __fadd_rn(__fmul_rn(p.magnitude, g), p.hc_eps);
  }
  if (tid < kChannels) {
    scratch[tid + 1][1] =
        gate(scratch[tid + 1][0], rms, p.scale[0], p.base[tid]) + p.hc_eps;
  }
  __syncthreads();
  if constexpr (Normalize) {
    mix_and_rms<Threads>(p, row, scratch);
  } else {
    const half* mixed = p.updated;
    float result = 0.f;
#pragma unroll
    for (int c = 0; c < kChannels; ++c) {
      const float x = load_half_cg(mixed + row * kWidth + c * kHidden + col);
      result = __fadd_rn(result, __fmul_rn(x, scratch[c + 1][1]));
    }
    p.reduced[row * kHidden + col] = __float2half_rn(result);
  }
}

bool matches(const at::Tensor& t, const at::Tensor& ref, at::ScalarType dtype,
             at::IntArrayRef shape) {
  return t.device() == ref.device() && t.is_contiguous() &&
         t.scalar_type() == dtype && t.sizes() == shape;
}

using Result = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

Result alloc_bridge(const at::Tensor& residual,
                    const std::optional<at::Tensor>&,
                    const std::optional<at::Tensor>&, const at::Tensor&,
                    const at::Tensor&, const at::Tensor&, double, double, double) {
  const auto rows = residual.size(0);
  return {at::empty({rows, kHidden}, residual.options()),
          at::empty({rows, kChannels}, residual.options().dtype(at::kFloat)),
          at::empty(residual.sizes(), residual.options())};
}


static unsigned int* get_hc_arrived_buf(int dev, cudaStream_t stream, bool& ready) {
  static unsigned int* bufs[16] = {nullptr};
  const int idx = dev & 15;
  if (bufs[idx] == nullptr) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (stream != nullptr &&
        cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
      ready = false;
      return nullptr;
    }
    unsigned int* ptr = nullptr;
    C10_CUDA_CHECK(cudaMalloc(&ptr, 32 * sizeof(unsigned int)));
    C10_CUDA_CHECK(cudaMemset(ptr, 0, 32 * sizeof(unsigned int)));
    bufs[idx] = ptr;
  }
  ready = true;
  return bufs[idx];
}

// Zero-spin fused slice + mix + rms for rows <= 8: 32 CTAs x 384 threads per row
// (1 CTA per 3 chunks = 384 cols), 1 atomicAdd arrival, last CTA runs mix_and_rms<384>.
// Bit-exact match to hy4_bridge_slice + hy4_bridge_mix<true, 384>.
template <bool HasPrevious>
__global__ void __launch_bounds__(384, 3)
hy4_bridge_fused_rms_32(Bridge p, unsigned int* __restrict__ arrived) {
  constexpr int kGridX = 32;
  constexpr int kChunksPerBlock = kChunks / kGridX;  // 3
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;  // 0..11
  const int row = blockIdx.y;
  const int local_chunk = tid >> 7;   // 0..2
  const int local_tid = tid & 127;    // 0..127
  const int chunk = blockIdx.x * kChunksPerBlock + local_chunk;
  const int col = chunk * 128 + local_tid;
  const int idx = row * kWidth + col;

  __shared__ volatile float scratch[kFields][12];
  float x = __half2float(p.residual[idx]);
  if constexpr (HasPrevious) {
    const float y = __half2float(p.previous[row * kHidden + (col % kHidden)]);
    const float g = p.previous_post[row * kChannels + col / kHidden];
    const half rounded = __float2half_rn(__fadd_rn(x, __fmul_rn(g, y)));
    x = __half2float(rounded);
  }
  p.updated[idx] = __float2half_rn(x);
  float products[kFields];
  products[0] = __fmul_rn(x, x);
#pragma unroll
  for (int field = 1; field < kFields; ++field) {
    products[field] = __fmul_rn(x, __ldg(p.weight + (field - 1) * kWidth + col));
  }
  __syncwarp();
#pragma unroll
  for (int field = 0; field < kFields; ++field) {
    products[field] = warp_sum(products[field]);
  }
  if (lane == 0) {
#pragma unroll
    for (int field = 0; field < kFields; ++field) {
      scratch[field][warp] = products[field];
    }
  }
  __syncthreads();
  if (tid < kFields * kChunksPerBlock) {
    const int field = tid / kChunksPerBlock;
    const int lc = tid % kChunksPerBlock;
    const int w0 = lc * 4;
    const float total = scratch[field][w0] + scratch[field][w0 + 1]
                      + scratch[field][w0 + 2] + scratch[field][w0 + 3];
    p.partial[(field * p.rows + row) * kChunks + blockIdx.x * kChunksPerBlock + lc] = total;
  }

  __threadfence();
  __syncthreads();
  __shared__ bool is_last;
  if (tid == 0) {
    is_last = ((atomicAdd(arrived + row, 1u) & (kGridX - 1u)) == (kGridX - 1u));
  }
  __syncthreads();
  if (!is_last) return;

  for (int field = warp; field < kFields; field += 12) {
    const float* values = p.partial + (field * p.rows + row) * kChunks;
    float total = 0.f;
#pragma unroll
    for (int part = 0; part < kChunks; part += 32) {
      total += __ldcg(values + part + lane);
    }
    __syncwarp();
    total = warp_sum(total);
    if (lane == 0) scratch[field][0] = total;
  }
  __syncthreads();
  __shared__ volatile float mix_scratch[kFields][4];
  const float rms = rsqrtf(scratch[0][0] / kWidth + p.norm_eps);
  if (tid < kChannels) {
    const float g = gate(scratch[1 + kChannels + tid][0], rms, p.scale[1],
                         p.base[kChannels + tid]);
    p.post[row * kChannels + tid] =
        __fadd_rn(__fmul_rn(p.magnitude, g), p.hc_eps);
    mix_scratch[tid + 1][1] =
        gate(scratch[tid + 1][0], rms, p.scale[0], p.base[tid]) + p.hc_eps;
  }
  __syncthreads();
  mix_and_rms<384>(p, row, mix_scratch);
}

template <bool HasPrevious, bool Normalize>
void launch(Bridge p, int sms, bool split_big_mix) {
  if constexpr (Normalize) {
    const char* disable_fused = std::getenv("HY4_NO_BRIDGE_FUSED");
    if ((!disable_fused || disable_fused[0] == '0') && p.rows <= 24) {
      int dev = 0;
      C10_CUDA_CHECK(cudaGetDevice(&dev));
      const auto stream = at::cuda::getCurrentCUDAStream();
      bool ready = false;
      unsigned int* arrived = get_hc_arrived_buf(dev, stream, ready);
      if (ready && arrived != nullptr) {
        hy4_bridge_fused_rms_32<HasPrevious><<<dim3(32, p.rows), 384, 0, stream>>>(p, arrived);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
      }
    }
  }
  if (split_big_mix) {
    constexpr int kMixThreads = Normalize ? kHidden / 8 : kThreads;
    constexpr int kTiles = Normalize ? 1 : kHidden / kThreads;
    const auto stream = at::cuda::getCurrentCUDAStream();
    hy4_bridge_slice<HasPrevious><<<p.rows * kChunks, kThreads, 0, stream>>>(p);
    hy4_bridge_mix<Normalize, kMixThreads>
        <<<p.rows * kTiles, kMixThreads, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  auto kernel = hy4_f7_hc_bridge<HasPrevious, Normalize>;
  int active = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active, kernel, kThreads, 0));
  TORCH_CHECK(active > 0, "F7 iHC bridge could not establish cooperative residency");
  void* args[] = {&p};
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(
      reinterpret_cast<void*>(kernel), std::min(sms * active, p.rows * kChunks),
      kThreads, args, 0, at::cuda::getCurrentCUDAStream()));
}

template <bool Normalize>
Result run_bridge(const at::Tensor& residual,
                 const std::optional<at::Tensor>& previous,
                 const std::optional<at::Tensor>& previous_post,
                 const at::Tensor& weight, const at::Tensor& scale,
                 const at::Tensor& base, double magnitude, double hc_eps,
                 double norm_eps, const at::Tensor& rms_weight, double rms_eps,
                 std::optional<bool> split_big_mix) {
  const int rows = residual.size(0);
  TORCH_CHECK(residual.is_cuda() && rows > 0 && rows <= 24 &&
              matches(residual, residual, at::kHalf, {rows, kChannels, kHidden}) &&
              matches(weight, residual, at::kFloat, {kGates, kWidth}) &&
              matches(scale, residual, at::kFloat, {2}) &&
              matches(base, residual, at::kFloat, {kGates}) &&
              previous.has_value() == previous_post.has_value() &&
              (!previous ||
               (matches(*previous, residual, at::kHalf, {rows, kHidden}) &&
                matches(*previous_post, residual, at::kFloat, {rows, kChannels}))),
              "F7 iHC bridge tensor contract");
  if constexpr (Normalize) {
    TORCH_CHECK(rows <= 24 && matches(rms_weight, residual, at::kHalf, {kHidden}) &&
                    rms_weight.storage_offset() % 8 == 0,
                "Hy4 fused bridge RMSNorm tensor contract");
  }
  const c10::cuda::CUDAGuard guard(residual.device());
  const auto* props = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major == 7 && props->minor == 0 && props->cooperativeLaunch,
              "F7 iHC bridge requires SM70 cooperative launch");
  auto [reduced, post, updated] =
      alloc_bridge(residual, previous, previous_post, weight, scale, base,
                   magnitude, hc_eps, norm_eps);
  auto partial = at::empty({kFields, rows, kChunks}, weight.options());
  Bridge params{
      reinterpret_cast<const half*>(residual.const_data_ptr<at::Half>()),
      previous ? reinterpret_cast<const half*>(previous->const_data_ptr<at::Half>())
               : nullptr,
      previous_post ? previous_post->const_data_ptr<float>() : nullptr,
      weight.const_data_ptr<float>(), scale.const_data_ptr<float>(),
      base.const_data_ptr<float>(),
      reinterpret_cast<half*>(updated.mutable_data_ptr<at::Half>()),
      reinterpret_cast<half*>(reduced.mutable_data_ptr<at::Half>()),
      post.mutable_data_ptr<float>(), partial.mutable_data_ptr<float>(), rows,
      static_cast<float>(norm_eps), static_cast<float>(hc_eps),
      static_cast<float>(magnitude),
      Normalize ? reinterpret_cast<const half*>(rms_weight.const_data_ptr<at::Half>())
                : nullptr,
      static_cast<float>(rms_eps)};
  const char* split = std::getenv("HY4_BRIDGE_SPLIT_BIG_MIX");
  const bool use_split =
      split_big_mix.value_or(split != nullptr && std::strcmp(split, "1") == 0);
  if (previous) launch<true, Normalize>(params, props->multiProcessorCount, use_split);
  else launch<false, Normalize>(params, props->multiProcessorCount, use_split);
  return {reduced, post, updated};
}

Result hc_bridge(const at::Tensor& residual,
                 const std::optional<at::Tensor>& previous,
                 const std::optional<at::Tensor>& previous_post,
                 const at::Tensor& weight, const at::Tensor& scale,
                 const at::Tensor& base, double magnitude, double hc_eps,
                 double norm_eps, std::optional<bool> split_big_mix) {
  return run_bridge<false>(residual, previous, previous_post, weight, scale, base,
                           magnitude, hc_eps, norm_eps, {}, 0., split_big_mix);
}

Result alloc_bridge_rms(const at::Tensor& residual,
                        const std::optional<at::Tensor>& previous,
                        const std::optional<at::Tensor>& previous_post,
                        const at::Tensor& weight, const at::Tensor& scale,
                        const at::Tensor& base, double magnitude, double hc_eps,
                        double norm_eps, const at::Tensor&, double,
                        std::optional<bool>) {
  return alloc_bridge(residual, previous, previous_post, weight, scale, base,
                      magnitude, hc_eps, norm_eps);
}

Result alloc_bridge_optional_split(
    const at::Tensor& residual, const std::optional<at::Tensor>& previous,
    const std::optional<at::Tensor>& previous_post, const at::Tensor& weight,
    const at::Tensor& scale, const at::Tensor& base, double magnitude,
    double hc_eps, double norm_eps, std::optional<bool>) {
  return alloc_bridge(residual, previous, previous_post, weight, scale, base,
                      magnitude, hc_eps, norm_eps);
}


// =============================================================================
// Prefill-Climb K3: High-throughput SM70 Prefill Hyper-Connections Bridge
// Zero-atomic, uint4-vectorized, SMEM-weight-reused Stage 1 + fused mix+RMSNorm Stage 2.
// Replaces Triton _ihc_post + _ihc_pre_stage1 + _ihc_pre_stage2 + rms_norm for M > 24.
// =============================================================================

constexpr int kPfSplitsSmall = 24;  // 6 chunks per channel * 4 channels = 24 (512 elems/chunk)

template <bool HasPrev>
__global__ void __launch_bounds__(128, 6)
hc_prefill_stage1_small_kernel(
    const half* __restrict__ residual,       // [M, 4, 3072]
    half* __restrict__ updated,              // [M, 4, 3072] (may alias residual)
    const half* __restrict__ previous,       // [M, 3072] (if HasPrev)
    const float* __restrict__ previous_post, // [M, 4] (if HasPrev)
    const float* __restrict__ weight,        // [8, 12288]
    float* __restrict__ partial,             // [M, kPfSplitsSmall, 9]
    int rows) {
  constexpr int kBM = 64;  // 4 warps * 16 tokens/warp -> 64x weight reuse!
  const int row_base = blockIdx.x * kBM;
  const int split = blockIdx.y;  // 0..23
  const int c = split / 6;       // 0..3
  const int d_split = (split - c * 6) * 512;
  const int k_split = c * kHidden + d_split;

  const int tid = threadIdx.x;   // 0..127
  const int warp = tid >> 5;     // 0..3 (each warp handles distinct tokens!)
  const int lane = tid & 31;     // 0..31 (each lane handles 8 elems = uint4!)

  // 8 gates * 512 floats = 16 KB SMEM -> 100% resident, loaded ONCE for 64 tokens!
  __shared__ float w_smem[kGates][512];
#pragma unroll
  for (int g = 0; g < kGates; ++g) {
    const float4 wf = *reinterpret_cast<const float4*>(weight + g * kWidth + k_split + tid * 4);
    *reinterpret_cast<float4*>(&w_smem[g][tid * 4]) = wf;
  }
  __syncthreads();

  const int row_end = min(row_base + kBM, rows);
  for (int r = row_base + warp; r < row_end; r += 4) {
    float gp = 0.f;
    if constexpr (HasPrev) {
      gp = previous_post[static_cast<int64_t>(r) * kChannels + c];
    }
    float acc[kFields] = {};
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int sub_off = sub * 256 + lane * 8;
      const int64_t res_u4_idx = (static_cast<int64_t>(r) * kWidth + k_split + sub_off) >> 3;
      const uint4 ru = reinterpret_cast<const uint4*>(residual)[res_u4_idx];
      const half* rh = reinterpret_cast<const half*>(&ru);
      float vf[8];
      if constexpr (HasPrev) {
        const int64_t prev_u4_idx = (static_cast<int64_t>(r) * kHidden + d_split + sub_off) >> 3;
        const uint4 pu = reinterpret_cast<const uint4*>(previous)[prev_u4_idx];
        const half* ph = reinterpret_cast<const half*>(&pu);
        Half8 out_h;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          // Match Triton enable_fp_fusion=False bit-exactly
          const float v = __fadd_rn(__fmul_rn(gp, __half2float(ph[i])), __half2float(rh[i]));
          const half vh = __float2half_rn(v);
          out_h.data[i] = vh;
          vf[i] = __half2float(vh);
        }
        reinterpret_cast<uint4*>(updated)[res_u4_idx] = *reinterpret_cast<const uint4*>(&out_h);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          vf[i] = __half2float(rh[i]);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[0] += vf[i] * vf[i];
      }
#pragma unroll
      for (int g = 0; g < kGates; ++g) {
        const float4 w0 = *reinterpret_cast<const float4*>(&w_smem[g][sub_off]);
        const float4 w1 = *reinterpret_cast<const float4*>(&w_smem[g][sub_off + 4]);
        acc[g + 1] += vf[0] * w0.x + vf[1] * w0.y + vf[2] * w0.z + vf[3] * w0.w +
                      vf[4] * w1.x + vf[5] * w1.y + vf[6] * w1.z + vf[7] * w1.w;
      }
    }

    // Warp reduction only (ZERO __syncthreads(), ZERO atomics!)
    float* dst = partial + (static_cast<int64_t>(r) * kPfSplitsSmall + split) * kFields;
#pragma unroll
    for (int f = 0; f < kFields; ++f) {
      const float s = warp_sum(acc[f]);
      if (lane == 0) dst[f] = s;
    }
  }
}


constexpr int kPfSplits = 12;  // 12 chunks of 256 elems along D; each CTA covers all 4 channels (1x previous read!)

template <bool HasPrev>
__global__ void __launch_bounds__(128, 4)
hc_prefill_stage1_kernel(
    const half* __restrict__ residual,       // [M, 4, 3072]
    half* __restrict__ updated,              // [M, 4, 3072] (may alias residual)
    const half* __restrict__ previous,       // [M, 3072] (if HasPrev)
    const float* __restrict__ previous_post, // [M, 4] (if HasPrev)
    const float* __restrict__ weight,        // [8, 12288]
    float* __restrict__ partial,             // [M, kPfSplits, 9]
    int rows) {
  constexpr int kBM = 32;  // 4 warps * 8 tokens/warp -> 16 KB SMEM for s_prev, 32x weight reuse!
  const int row_base = blockIdx.x * kBM;
  const int split = blockIdx.y;  // 0..11
  const int d_split = split * 256;

  const int tid = threadIdx.x;   // 0..127
  const int warp = tid >> 5;     // 0..3
  const int lane = tid & 31;     // 0..31 (each lane owns 8 contiguous elems = uint4!)

  const int row_end = min(row_base + kBM, rows);
  const int n_rows = row_end - row_base;
  constexpr int kWidthU4 = kWidth >> 3;
  constexpr int kHiddenU4 = kHidden >> 3;
  const int d_col_u4 = (d_split + lane * 8) >> 3;

  // Cache previous[row_base..row_end, d_split..+255] ONCE in SMEM (16 KB) -> eliminates 3x HBM2 reads!
  __shared__ uint4 s_prev[kBM][32];
  __shared__ float s_part[kBM][kFields];

  if constexpr (HasPrev) {
    for (int ri = warp; ri < n_rows; ri += 4) {
      const int64_t prev_idx = static_cast<int64_t>(row_base + ri) * kHiddenU4 + d_col_u4;
      s_prev[ri][lane] = __ldg(reinterpret_cast<const uint4*>(previous) + prev_idx);
    }
  }
  for (int i = tid; i < kBM * kFields; i += 128) {
    reinterpret_cast<float*>(s_part)[i] = 0.f;
  }
  __syncthreads();

#pragma unroll
  for (int c = 0; c < kChannels; ++c) {
    // Load 8 gates * 8 floats for this lane into registers (ZERO SMEM, ZERO bank conflicts!)
    const int k_split = c * kHidden + d_split;
    const int w_col = k_split + lane * 8;
    float4 w0[kGates];
    float4 w1[kGates];
#pragma unroll
    for (int g = 0; g < kGates; ++g) {
      const float* wp = weight + g * kWidth + w_col;
      w0[g] = __ldg(reinterpret_cast<const float4*>(wp));
      w1[g] = __ldg(reinterpret_cast<const float4*>(wp + 4));
    }
    const int res_col_u4 = (k_split + lane * 8) >> 3;

    for (int ri = warp; ri < n_rows; ri += 4) {
      const int r = row_base + ri;
      const int64_t res_u4_idx = static_cast<int64_t>(r) * kWidthU4 + res_col_u4;
      const uint4 ru = reinterpret_cast<const uint4*>(residual)[res_u4_idx];
      const half* rh = reinterpret_cast<const half*>(&ru);
      float vf[8];
      if constexpr (HasPrev) {
        const float gp = __ldg(previous_post + static_cast<int64_t>(r) * kChannels + c);
        const uint4 pu = s_prev[ri][lane];
        const half* ph = reinterpret_cast<const half*>(&pu);
        Half8 out_h;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float v = __fadd_rn(__fmul_rn(gp, __half2float(ph[i])), __half2float(rh[i]));
          const half vh = __float2half_rn(v);
          out_h.data[i] = vh;
          vf[i] = __half2float(vh);
        }
        reinterpret_cast<uint4*>(updated)[res_u4_idx] = *reinterpret_cast<const uint4*>(&out_h);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          vf[i] = __half2float(rh[i]);
        }
      }

      float acc[kFields];
      acc[0] = vf[0] * vf[0] + vf[1] * vf[1] + vf[2] * vf[2] + vf[3] * vf[3] +
               vf[4] * vf[4] + vf[5] * vf[5] + vf[6] * vf[6] + vf[7] * vf[7];
#pragma unroll
      for (int g = 0; g < kGates; ++g) {
        acc[g + 1] = vf[0] * w0[g].x + vf[1] * w0[g].y + vf[2] * w0[g].z + vf[3] * w0[g].w +
                     vf[4] * w1[g].x + vf[5] * w1[g].y + vf[6] * w1[g].z + vf[7] * w1[g].w;
      }
#pragma unroll
      for (int f = 0; f < kFields; ++f) {
        const float ws = warp_sum(acc[f]);
        if (lane == 0) s_part[ri][f] += ws;
      }
    }
  }
  __syncthreads();

  // Single coalesced write of partial[row_base..row_end, split, 0..8]
  for (int idx = tid; idx < n_rows * kFields; idx += 128) {
    const int ri = idx / kFields;
    const int f = idx - ri * kFields;
    partial[(static_cast<int64_t>(row_base + ri) * kPfSplits + split) * kFields + f] =
        s_part[ri][f];
  }
}

template <bool Normalize, int Splits>
__global__ void __launch_bounds__(128, 8)
hc_prefill_stage2_kernel(
    const half* __restrict__ updated,        // [M, 4, 3072]
    const float* __restrict__ partial,       // [M, Splits, 9]
    const float* __restrict__ scale,         // [2]
    const float* __restrict__ base,          // [8]
    half* __restrict__ reduced,              // [M, 3072]
    float* __restrict__ post_out,            // [M, 4]
    const half* __restrict__ rms_weight,     // [3072] (if Normalize)
    float magnitude,
    float hc_eps,
    float norm_eps,
    float rms_eps) {
  constexpr int kVectors = kHidden / 8;  // 384 uint4 vectors
  constexpr int kParts = kVectors / 128; // 3 parts/thread
  const int row = blockIdx.x;
  const int tid = threadIdx.x;           // 0..127
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ float st_tot[kFields];
  __shared__ float pre_g[kChannels];
  __shared__ float warp_var[4];
  __shared__ float inv_rms_s;

  // Reduce 24 splits for all 9 fields using threads 0..8 (each thread sums 24 floats)
  if (tid < kFields) {
    const float* prow = partial + static_cast<int64_t>(row) * Splits * kFields + tid;
    float s = 0.f;
#pragma unroll
    for (int sp = 0; sp < Splits; ++sp) {
      s += prow[sp * kFields];
    }
    st_tot[tid] = s;
  }
  __syncthreads();

  if (tid < kGates) {
    const float rrms = rsqrtf(st_tot[0] / static_cast<float>(kWidth) + norm_eps);
    const bool is_post = tid >= kChannels;
    const float g = gate(st_tot[tid + 1], rrms, scale[is_post ? 1 : 0], base[tid]);
    if (!is_post) {
      pre_g[tid] = g + hc_eps;
    } else {
      post_out[static_cast<int64_t>(row) * kChannels + (tid - kChannels)] =
          magnitude * g + hc_eps;
    }
  }
  __syncthreads();

  const float g0 = pre_g[0], g1 = pre_g[1], g2 = pre_g[2], g3 = pre_g[3];
  float mix[kParts][8];
  float local_var = 0.f;
  const auto* base_u4 = reinterpret_cast<const uint4*>(updated) +
                        static_cast<int64_t>(row) * kChannels * kVectors;

#pragma unroll
  for (int part = 0; part < kParts; ++part) {
    const int vec = tid + part * 128;
    const uint4 u0 = base_u4[0 * kVectors + vec];
    const uint4 u1 = base_u4[1 * kVectors + vec];
    const uint4 u2 = base_u4[2 * kVectors + vec];
    const uint4 u3 = base_u4[3 * kVectors + vec];
    const half* h0 = reinterpret_cast<const half*>(&u0);
    const half* h1 = reinterpret_cast<const half*>(&u1);
    const half* h2 = reinterpret_cast<const half*>(&u2);
    const half* h3 = reinterpret_cast<const half*>(&u3);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = g0 * __half2float(h0[i]) + g1 * __half2float(h1[i]) +
                g2 * __half2float(h2[i]) + g3 * __half2float(h3[i]);
      if constexpr (Normalize) {
        const half vh = __float2half_rn(v);
        const float vf = __half2float(vh);
        mix[part][i] = vf;
        local_var += vf * vf;
      } else {
        mix[part][i] = v;
      }
    }
  }

  if constexpr (Normalize) {
    const float wv = warp_sum(local_var);
    if (lane == 0) warp_var[warp] = wv;
    __syncthreads();
    if (tid == 0) {
      const float tot = (warp_var[0] + warp_var[1]) + (warp_var[2] + warp_var[3]);
      inv_rms_s = rsqrtf(tot / static_cast<float>(kHidden) + rms_eps);
    }
    __syncthreads();
  }

  const float irms = Normalize ? inv_rms_s : 1.f;
  auto* dst_u4 = reinterpret_cast<uint4*>(reduced) +
                 static_cast<int64_t>(row) * kVectors;
  const auto* rw_u4 = Normalize ? reinterpret_cast<const uint4*>(rms_weight) : nullptr;

#pragma unroll
  for (int part = 0; part < kParts; ++part) {
    const int vec = tid + part * 128;
    Half8 out_h;
    if constexpr (Normalize) {
      const uint4 wu = rw_u4[vec];
      const half* wh = reinterpret_cast<const half*>(&wu);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_h.data[i] = __float2half_rn(mix[part][i] * irms * __half2float(wh[i]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_h.data[i] = __float2half_rn(mix[part][i]);
      }
    }
    dst_u4[vec] = *reinterpret_cast<const uint4*>(&out_h);
  }
}

Result prefill_hc_bridge(
    const at::Tensor& residual,
    const std::optional<at::Tensor>& previous,
    const std::optional<at::Tensor>& previous_post,
    const at::Tensor& weight,
    const at::Tensor& scale,
    const at::Tensor& base,
    double magnitude,
    double hc_eps,
    double norm_eps,
    const std::optional<at::Tensor>& rms_weight,
    double rms_eps,
    bool inplace) {
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kHalf && residual.is_contiguous());
  TORCH_CHECK(residual.dim() == 3 && residual.size(1) == kChannels && residual.size(2) == kHidden);
  const int rows = static_cast<int>(residual.size(0));
  const at::cuda::CUDAGuard device_guard(residual.device());
  const auto stream = at::cuda::getCurrentCUDAStream();

  const bool has_prev = previous.has_value() && previous->defined();
  at::Tensor updated = has_prev
      ? (inplace ? residual : at::empty(residual.sizes(), residual.options()))
      : residual;
  auto reduced = at::empty({rows, kHidden}, residual.options());
  auto post_out = at::empty({rows, kChannels}, residual.options().dtype(at::kFloat));
  if (rows == 0) return {reduced, post_out, updated};

  const bool use_large = (rows >= 512);
  const bool do_norm = rms_weight.has_value() && rms_weight->defined();
  if (use_large) {
    auto partial = at::empty({rows, kPfSplits, kFields}, residual.options().dtype(at::kFloat));
    const dim3 grid1((rows + 31) / 32, kPfSplits);
    if (has_prev) {
      hc_prefill_stage1_kernel<true><<<grid1, 128, 0, stream>>>(
          reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
          reinterpret_cast<half*>(updated.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(previous->data_ptr<at::Half>()),
          previous_post->data_ptr<float>(),
          weight.data_ptr<float>(),
          partial.data_ptr<float>(),
          rows);
    } else {
      hc_prefill_stage1_kernel<false><<<grid1, 128, 0, stream>>>(
          reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
          reinterpret_cast<half*>(updated.data_ptr<at::Half>()),
          nullptr, nullptr,
          weight.data_ptr<float>(),
          partial.data_ptr<float>(),
          rows);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (do_norm) {
      hc_prefill_stage2_kernel<true, kPfSplits><<<rows, 128, 0, stream>>>(
          reinterpret_cast<const half*>(updated.data_ptr<at::Half>()),
          partial.data_ptr<float>(),
          scale.data_ptr<float>(),
          base.data_ptr<float>(),
          reinterpret_cast<half*>(reduced.data_ptr<at::Half>()),
          post_out.data_ptr<float>(),
          reinterpret_cast<const half*>(rms_weight->data_ptr<at::Half>()),
          static_cast<float>(magnitude),
          static_cast<float>(hc_eps),
          static_cast<float>(norm_eps),
          static_cast<float>(rms_eps));
    } else {
      hc_prefill_stage2_kernel<false, kPfSplits><<<rows, 128, 0, stream>>>(
          reinterpret_cast<const half*>(updated.data_ptr<at::Half>()),
          partial.data_ptr<float>(),
          scale.data_ptr<float>(),
          base.data_ptr<float>(),
          reinterpret_cast<half*>(reduced.data_ptr<at::Half>()),
          post_out.data_ptr<float>(),
          nullptr,
          static_cast<float>(magnitude),
          static_cast<float>(hc_eps),
          static_cast<float>(norm_eps),
          0.f);
    }
  } else {
    auto partial = at::empty({rows, kPfSplitsSmall, kFields}, residual.options().dtype(at::kFloat));
    const dim3 grid1((rows + 63) / 64, kPfSplitsSmall);
    if (has_prev) {
      hc_prefill_stage1_small_kernel<true><<<grid1, 128, 0, stream>>>(
          reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
          reinterpret_cast<half*>(updated.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(previous->data_ptr<at::Half>()),
          previous_post->data_ptr<float>(),
          weight.data_ptr<float>(),
          partial.data_ptr<float>(),
          rows);
    } else {
      hc_prefill_stage1_small_kernel<false><<<grid1, 128, 0, stream>>>(
          reinterpret_cast<const half*>(residual.data_ptr<at::Half>()),
          reinterpret_cast<half*>(updated.data_ptr<at::Half>()),
          nullptr, nullptr,
          weight.data_ptr<float>(),
          partial.data_ptr<float>(),
          rows);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (do_norm) {
      hc_prefill_stage2_kernel<true, kPfSplitsSmall><<<rows, 128, 0, stream>>>(
          reinterpret_cast<const half*>(updated.data_ptr<at::Half>()),
          partial.data_ptr<float>(),
          scale.data_ptr<float>(),
          base.data_ptr<float>(),
          reinterpret_cast<half*>(reduced.data_ptr<at::Half>()),
          post_out.data_ptr<float>(),
          reinterpret_cast<const half*>(rms_weight->data_ptr<at::Half>()),
          static_cast<float>(magnitude),
          static_cast<float>(hc_eps),
          static_cast<float>(norm_eps),
          static_cast<float>(rms_eps));
    } else {
      hc_prefill_stage2_kernel<false, kPfSplitsSmall><<<rows, 128, 0, stream>>>(
          reinterpret_cast<const half*>(updated.data_ptr<at::Half>()),
          partial.data_ptr<float>(),
          scale.data_ptr<float>(),
          base.data_ptr<float>(),
          reinterpret_cast<half*>(reduced.data_ptr<at::Half>()),
          post_out.data_ptr<float>(),
          nullptr,
          static_cast<float>(magnitude),
          static_cast<float>(hc_eps),
          static_cast<float>(norm_eps),
          0.f);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {reduced, post_out, updated};
}

Result prefill_hc_bridge_meta(
    const at::Tensor& residual,
    const std::optional<at::Tensor>& previous,
    const std::optional<at::Tensor>& previous_post,
    const at::Tensor& weight,
    const at::Tensor& scale,
    const at::Tensor& base,
    double magnitude,
    double hc_eps,
    double norm_eps,
    const std::optional<at::Tensor>& rms_weight,
    double rms_eps,
    bool inplace) {
  const int64_t rows = residual.size(0);
  auto reduced = at::empty({rows, kHidden}, residual.options());
  auto post_out = at::empty({rows, kChannels}, residual.options().dtype(at::kFloat));
  auto updated = at::empty(residual.sizes(), residual.options());
  return {reduced, post_out, updated};
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(hy4_sm70, m) {
  m.def("nodes_hc_rms(Tensor residual, Tensor? previous, Tensor? previous_post,"
        " Tensor weight, Tensor scale, Tensor base, float magnitude, float hc_eps,"
        " float norm_eps, Tensor rms_weight, float rms_eps, bool? split_big_mix=None) -> (Tensor, Tensor, Tensor)");
  m.def("f7_hc_bridge(Tensor residual, Tensor? previous, Tensor? previous_post,"
        " Tensor weight, Tensor scale, Tensor base, float magnitude, float hc_eps,"
        " float norm_eps, bool? split_big_mix=None) -> (Tensor, Tensor, Tensor)");
  m.def("prefill_hc_bridge(Tensor residual, Tensor? previous, Tensor? previous_post,"
        " Tensor weight, Tensor scale, Tensor base, float magnitude, float hc_eps,"
        " float norm_eps, Tensor? rms_weight=None, float rms_eps=1e-5, bool inplace=False) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(hy4_sm70, CUDA, m) {
  m.impl("nodes_hc_rms", &run_bridge<true>);
  m.impl("f7_hc_bridge", &hc_bridge);
  m.impl("prefill_hc_bridge", &prefill_hc_bridge);
}

TORCH_LIBRARY_IMPL(hy4_sm70, Meta, m) {
  m.impl("nodes_hc_rms", &alloc_bridge_rms);
  m.impl("f7_hc_bridge", &alloc_bridge_optional_split);
  m.impl("prefill_hc_bridge", &prefill_hc_bridge_meta);
}
