#pragma once

#include <hip/hip_runtime.h>

#include "core/packet_copies.hpp"

namespace compqsim::backend::hip {

// RCCL arena offsets may be unaligned. Preserve the byte tail and never
// read across packet boundaries, including for a partial wave.
template <std::size_t Capacity>
__global__ void copy_packets(PacketCopies<Capacity> copies) {
  const auto item = copies.items[blockIdx.y];
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto stride = gridDim.x * blockDim.x;
  if ((reinterpret_cast<std::uintptr_t>(item.src) | reinterpret_cast<std::uintptr_t>(item.dst)) & 15u) {
    for (auto i = tid; i < item.bytes; i += stride) item.dst[i] = item.src[i];
    return;
  }
  const auto* src = static_cast<const unsigned char*>(__builtin_assume_aligned(item.src, 16));
  auto* dst = static_cast<unsigned char*>(__builtin_assume_aligned(item.dst, 16));
  for (auto i = tid; i < item.bytes / 16; i += stride)
    __builtin_memcpy(dst + 16 * i, src + 16 * i, 16);
  if (tid < item.bytes % 16) {
    const auto i = item.bytes - 1 - tid;
    dst[i] = src[i];
  }
}

template <std::size_t Capacity>
hipError_t enqueue_packet_copies(const PacketCopies<Capacity>& batch, std::size_t count,
                                 hipStream_t stream) {
  if (!count) return hipSuccess;
  if (count > Capacity) return hipErrorInvalidValue;
  if (count == 1) {
    const auto& c = batch.items[0];
    return hipMemcpyAsync(c.dst, c.src, c.bytes, hipMemcpyDeviceToDevice, stream);
  }
  hipLaunchKernelGGL((copy_packets<Capacity>), dim3(8, count), dim3(256), 0, stream, batch);
  return hipGetLastError();
}

}  // namespace compqsim::backend::hip
