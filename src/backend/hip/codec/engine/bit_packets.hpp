#pragma once

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "raw_primitives.hpp"

namespace compqsim::backend::hip::native_codec::bit_packets {
using detail::byte;
using detail::CS;
using detail::TPB;
using detail::d_BIT_4;
using detail::d_RZE_1;

constexpr unsigned kChunkScalars = CS / sizeof(float);
constexpr unsigned kBlockScalars = 2u << 16u;
constexpr unsigned kBlockBytes = kBlockScalars * sizeof(float);
constexpr unsigned kChunksPerBlock = kBlockScalars / kChunkScalars;
constexpr unsigned kNativeHeaderBytes = 16u + 2u * kChunksPerBlock;
constexpr unsigned kParameterBytes = 8u;
constexpr unsigned kEnvelopeBytes = 21u;
constexpr unsigned kEscape = 1u << 23u;
static_assert(CS == 16384 && TPB == 512 && kNativeHeaderBytes + kParameterBytes + kEnvelopeBytes == 109u);

enum Kind : unsigned { native_block, raw_block, zero_block };

struct Chunk {
  unsigned length, offset;
};

struct Block {
  unsigned stored;
  Kind kind;
};

inline void check(hipError_t error) {
  if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

template <class T> struct Device {
  T* data = nullptr;
  explicit Device(std::size_t count) {
    if (count) check(hipMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
  }
  ~Device() { if (data) (void)hipFree(data); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
};

inline void validate_bound(float bound) {
  if (!(bound >= FLT_MIN && bound <= FLT_MAX / 2.f))
    throw std::invalid_argument("native quantization requires a positive normal half-step");
}

__device__ inline float decode_label(std::uint32_t label, float bound) {
  if (label >= kEscape) return __uint_as_float(label);
  const int value = int(label >> 1) ^ -int(label & 1u);
  return value * (2.f * bound);
}

// Dense blocks omit the exact-zero tag. Escapes keep their original FP32 bits.
__device__ inline unsigned stored_label(unsigned word, bool dense) {
  return word - unsigned(dense && word < kEscape);
}

// Encode straight into the quoted range. A Raw chunk invalidates the
// entire Real candidate and never needs a copy of the original plane.
__device__ __forceinline__ bool pack_chunk_body(const unsigned* symbols, bool dense,
    byte* packet, unsigned length, unsigned long long* work) {
  auto* in = reinterpret_cast<byte*>(work);
  auto* out = in + CS;
  auto* temp = out + CS;
  auto* staged = reinterpret_cast<unsigned*>(in);
  for (unsigned i = threadIdx.x; i < kChunkScalars; i += TPB)
    staged[i] = stored_label(symbols[i], dense);
  __syncthreads();
  int bytes = CS;
  d_BIT_4(bytes, in, out);
  __syncthreads();
  const bool packed = d_RZE_1(bytes, out, in, temp);
  __syncthreads();
  if (!packed || unsigned(bytes) != length) return false;
  for (unsigned i = threadIdx.x; i < length; i += TPB) packet[i] = in[i];
  return true;
}

}  // namespace compqsim::backend::hip::native_codec::bit_packets
