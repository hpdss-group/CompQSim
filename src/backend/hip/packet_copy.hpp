#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

#include "core/packet_copies.hpp"

namespace compqsim::backend::hip {

// RCCL arena offsets may be unaligned. Preserve the byte tail and never
// read across packet boundaries, including for a partial wave.
template <std::size_t Capacity>
__global__ void copy_packets(PacketCopies<Capacity> copies) {
  const auto item = copies.items[blockIdx.y];
  const std::size_t bytes = item.bytes;
  if (!bytes) return;
  const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const auto* src = item.src;
  auto* dst = item.dst;

  if (bytes < 64u) {
    for (std::size_t i = tid; i < bytes; i += stride) dst[i] = src[i];
    return;
  }

  // Align dst to 16 bytes. Ensure head >= 4 when src is not 4B-aligned so
  // aligned 32-bit loads from (s_mid - s_rem4) never underflow [src, src+bytes).
  const std::uintptr_t dst_addr = reinterpret_cast<std::uintptr_t>(dst);
  std::size_t head = (16u - (dst_addr & 15u)) & 15u;
  const unsigned s_rem4 = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(src + head) & 3u);
  if (s_rem4 != 0u && head < 4u) head += 16u;
  if (tid < head) dst[tid] = src[tid];

  const std::size_t rem = bytes - head;
  // Reserve at least 4 trailing bytes when s_rem4 != 0 so reading w4 never overflows.
  const std::size_t safe_rem = (s_rem4 != 0u && rem > 4u) ? (rem - 4u) : rem;
  const std::size_t vec_count = safe_rem >> 4;
  const auto* s_mid = src + head;
  auto* d16 = reinterpret_cast<uint4*>(__builtin_assume_aligned(dst + head, 16));
  const std::uintptr_t s_align = reinterpret_cast<std::uintptr_t>(s_mid) & 15u;

  if (s_align == 0u) {
    const auto* s16 = reinterpret_cast<const uint4*>(__builtin_assume_aligned(s_mid, 16));
    for (std::size_t i = tid; i < vec_count; i += stride) d16[i] = s16[i];
  } else if (s_rem4 == 0u) {
    const auto* s4 = reinterpret_cast<const std::uint32_t*>(__builtin_assume_aligned(s_mid, 4));
    for (std::size_t i = tid; i < vec_count; i += stride) {
      const std::size_t k = i << 2;
      d16[i] = make_uint4(s4[k], s4[k + 1], s4[k + 2], s4[k + 3]);
    }
  } else {
    // Byte-unaligned src: 5 aligned 32-bit loads + shift -> 1 aligned 16B store.
    // All accessed bytes lie strictly within [src, src + bytes).
    const auto* s4 = reinterpret_cast<const std::uint32_t*>(
        __builtin_assume_aligned(s_mid - s_rem4, 4));
    const unsigned sh_r = s_rem4 << 3;
    const unsigned sh_l = 32u - sh_r;
    for (std::size_t i = tid; i < vec_count; i += stride) {
      const std::size_t k = i << 2;
      const std::uint32_t w0 = s4[k];
      const std::uint32_t w1 = s4[k + 1];
      const std::uint32_t w2 = s4[k + 2];
      const std::uint32_t w3 = s4[k + 3];
      const std::uint32_t w4 = s4[k + 4];
      d16[i] = make_uint4((w0 >> sh_r) | (w1 << sh_l),
                          (w1 >> sh_r) | (w2 << sh_l),
                          (w2 >> sh_r) | (w3 << sh_l),
                          (w3 >> sh_r) | (w4 << sh_l));
    }
  }

  const std::size_t tail_off = head + (vec_count << 4);
  const std::size_t tail = bytes - tail_off;
  if (tid < tail) dst[tail_off + tid] = src[tail_off + tid];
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
