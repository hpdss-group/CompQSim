#pragma once

#include <hip/hip_runtime.h>

#include <cfloat>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

// Use the same pinned quantizer and BIT/RZE as the native PFPLRaw backend.
#pragma push_macro("NDEBUG")
#pragma push_macro("WS")
#define HIPPFPL_LIBRARY_CODEC 1
#include "f32_abs_comp_gpu.hip"
#undef HIPPFPL_LIBRARY_CODEC
#pragma pop_macro("WS")
#pragma pop_macro("NDEBUG")

namespace pfpl_relax_native {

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
  unsigned length, nonzero, offset;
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
    throw std::invalid_argument("PFPLRaw requires a positive, normal ABS pitch parameter");
}

__device__ inline float decode_label(std::uint32_t label, float bound) {
  if (label >= kEscape) return __uint_as_float(label);
  const int value = int(label >> 1) ^ -int(label & 1u);
  return value * (2.f * bound);
}

__global__ __launch_bounds__(TPB) void generate_chunks(
    const float* x, float bound, std::uint32_t* symbols) {
  __shared__ unsigned long long staging[2 * (CS / sizeof(unsigned long long))];
  auto* source = reinterpret_cast<float*>(staging);
  auto* result = reinterpret_cast<std::uint32_t*>(source + kChunkScalars);
  const auto offset = std::size_t{blockIdx.x} * kChunkScalars;
  for (unsigned lane = threadIdx.x; lane < kChunkScalars; lane += TPB) source[lane] = x[offset + lane];
  __syncthreads();
  int bytes = CS;
  d_QABS_4(bytes, reinterpret_cast<byte*>(source), reinterpret_cast<byte*>(result), bound,
           std::numeric_limits<float>::infinity());
  __syncthreads();
  for (unsigned lane = threadIdx.x; lane < kChunkScalars; lane += TPB)
    symbols[offset + lane] = result[lane];
}

inline void generate_labels(const float* x, std::size_t count, float bound, std::uint32_t* symbols,
                            hipStream_t stream = nullptr) {
  validate_bound(bound);
  if (!x || !symbols || !count || count % kChunkScalars || count / kChunkScalars > UINT_MAX)
    throw std::invalid_argument("PFPLRaw quantization requires complete 16 KiB source chunks");
  hipLaunchKernelGGL(generate_chunks, dim3(count / kChunkScalars), dim3(TPB), 0, stream, x, bound, symbols);
  check(hipGetLastError());
}

__device__ __forceinline__ void pack_chunk_body(const float* x,const std::uint32_t* symbols,
    byte* scratch,Chunk* chunks,unsigned long long* work) {
  auto* in = reinterpret_cast<byte*>(work);
  auto* out = in + CS;
  auto* temp = out + CS;
  const auto offset = std::size_t{blockIdx.x} * kChunkScalars;
  auto* staged = reinterpret_cast<std::uint32_t*>(in);
  unsigned nonzero = 0;
  for (unsigned i = threadIdx.x; i < kChunkScalars; i += TPB) {
    staged[i] = symbols[offset + i];
    nonzero |= __float_as_uint(x[offset + i]) & 0x7fffffffu;
  }
  const bool has_nonzero = __syncthreads_or(nonzero != 0);
  int bytes = CS;
  d_BIT_4(bytes, in, out, temp);
  __syncthreads();
  const bool packed = d_RZE_1(bytes, out, in, temp) && bytes < CS;
  __syncthreads();
  const byte* data = packed ? in : reinterpret_cast<const byte*>(x + offset);
  if (!packed) bytes = CS;
  for (unsigned i = threadIdx.x; i < unsigned(bytes); i += TPB)
    scratch[std::size_t{blockIdx.x} * CS + i] = data[i];
  if (!threadIdx.x) chunks[blockIdx.x] = {unsigned(bytes), unsigned(has_nonzero), 0u};
}

__global__ __launch_bounds__(TPB) void pack_chunks(
    const float* x,const std::uint32_t* symbols,byte* scratch,Chunk* chunks) {
  __shared__ unsigned long long work[3*(CS/sizeof(unsigned long long))];
  pack_chunk_body(x,symbols,scratch,chunks,work);
}

}  // namespace pfpl_relax_native
