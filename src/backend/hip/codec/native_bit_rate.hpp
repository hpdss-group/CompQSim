#pragma once

#include "backend/hip/codec/engine/batch_backend.hpp"
#include "backend/hip/codec/engine/raw_primitives.hpp"

namespace compqsim::backend::hip::native_bit_rate {
constexpr unsigned kQuoteScratchWords = native_codec::detail::TPB * 9 / 8 + 9u;

// Reuse the general BIT/RZE quote. Count bitmap transitions in registers
// without transposing the input or building separate lower bitmap levels.
__device__ __forceinline__ unsigned quote_label_bytes(const unsigned* symbols, unsigned* scratch) {
  using namespace native_codec::detail;
  static_assert(TPB == 512 && CS == 16384);
  const unsigned tid = threadIdx.x;
  auto* waves = scratch + TPB * 9 / 8;
  unsigned merged = 0;
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) merged |= symbols[8 * tid + i];
  scratch[tid] = merged;
  __syncthreads();
  stock_changes(scratch, waves, merged);
  __syncthreads();
  if (tid < 64) {
    const unsigned bytes = finish_stock(scratch, waves);
    if (!tid) waves[8] = bytes;
  }
  __syncthreads();
  return waves[8];
}
}  // namespace compqsim::backend::hip::native_bit_rate
