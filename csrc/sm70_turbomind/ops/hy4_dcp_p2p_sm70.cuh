// SPDX-License-Identifier: Apache-2.0
// Direct 2-GPU NVLink P2P IPC buffer layout and lock-free synchronization for
// Hy4-flash SM70 DCP=2 decode and DFly2 (zero NCCL overhead, CUDA-Graph safe).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hy4_dcp_p2p {

constexpr size_t kBufBytes = 2 * 1024 * 1024;  // 2 MiB per rank
constexpr int kMaxRows = 32;
constexpr int kNumChannels = 4;

constexpr size_t kCtrlBytes    = 4096;
constexpr size_t kCh0SlotBytes = 307200;  // >= 32 * 8 * 576 * 2 (294,912 B), 16B aligned
constexpr size_t kCh1SlotBytes = 131072;  // == 32 * 512 * 2 * 4 (131,072 B), 16B aligned
constexpr size_t kCh2SlotBytes = 270336;  // >= 32 * 8 * 520 * 2 (266,240 B), 16B aligned

constexpr size_t kCh0Offset    = kCtrlBytes;
constexpr size_t kCh1Offset    = kCh0Offset + 2 * kCh0SlotBytes;
constexpr size_t kCh2Offset    = kCh1Offset + 2 * kCh1SlotBytes;
constexpr size_t kCh2OwnOffset = kCh2Offset + 2 * kCh2SlotBytes;
static_assert(kCh2OwnOffset + kCh2SlotBytes <= kBufBytes, "DCP P2P buffer overflow");

struct CtrlBlock {
  uint32_t send_epoch[kNumChannels];       // monotonic gen per channel (starts at 0)
  uint32_t cta_done_send[kNumChannels][2]; // local CTA barrier for send phase
  uint32_t cta_done_end[kNumChannels][2];  // local CTA barrier for single-kernel epoch bump
  uint32_t ready_epoch[kNumChannels][2];   // written remotely by peer after payload + fence
};

static_assert(sizeof(CtrlBlock) <= kCtrlBytes, "CtrlBlock exceeds kCtrlBytes");

__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void st_rel_sys_u32(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ CtrlBlock* ctrl_of(void* base) {
  return reinterpret_cast<CtrlBlock*>(base);
}

__device__ __forceinline__ uint4* ch0_slot(void* base, uint32_t slot) {
  return reinterpret_cast<uint4*>(static_cast<char*>(base) + kCh0Offset + slot * kCh0SlotBytes);
}

__device__ __forceinline__ float* ch1_slot(void* base, uint32_t slot) {
  return reinterpret_cast<float*>(static_cast<char*>(base) + kCh1Offset + slot * kCh1SlotBytes);
}

__device__ __forceinline__ half* ch2_slot(void* base, uint32_t slot) {
  return reinterpret_cast<half*>(static_cast<char*>(base) + kCh2Offset + slot * kCh2SlotBytes);
}

__device__ __forceinline__ half* ch2_own(void* base) {
  return reinterpret_cast<half*>(static_cast<char*>(base) + kCh2OwnOffset);
}

}  // namespace hy4_dcp_p2p
