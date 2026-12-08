#pragma once

#include <hip/hip_runtime.h>

#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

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
constexpr unsigned kStride = (kBlockBytes + kNativeHeaderBytes + 7u) & ~7u;
constexpr unsigned kEscape = 1u << 23u;
static_assert(CS == 16384 && TPB == 512 && kNativeHeaderBytes + kParameterBytes + kEnvelopeBytes == 109u);

enum Kind : unsigned { native_block, raw_block, zero_block };

struct Moments {
  double n, q, m_re, m_im, e, max_abs;
  unsigned long long over_abs;
};

struct Pack {
  std::uint64_t bytes = 0, payload_bytes = 0, raw_chunks = 0, raw_blocks = 0, zero_blocks = 0;
  std::uint64_t pack_calls = 1, mismatches = 0;
  Moments moments{};
};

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

__global__ void make_headers(Chunk* chunks, Block* blocks, byte* packets, float bound) {
  const auto* views = chunks + blockIdx.x * kChunksPerBlock;
  auto* packet = packets + std::size_t{blockIdx.x} * kStride;
  unsigned end = kNativeHeaderBytes, nonzero = 0;
  for (unsigned i = 0; i < kChunksPerBlock; ++i) {
    nonzero |= views[i].nonzero;
    chunks[blockIdx.x * kChunksPerBlock + i].offset = end;
    end += views[i].length;
  }
  if (!nonzero) {
    blocks[blockIdx.x] = {0u, zero_block};
  } else if (end + kParameterBytes >= kBlockBytes) {
    blocks[blockIdx.x] = {kBlockBytes, raw_block};
  } else {
    blocks[blockIdx.x] = {end, native_block};
    auto* header = reinterpret_cast<unsigned long long*>(packet);
    header[0] = kBlockBytes;
    header[1] = __float_as_uint(bound);
    auto* directory = reinterpret_cast<unsigned short*>(packet + 16u);
    for (unsigned i = 0; i < kChunksPerBlock; ++i) directory[i] = views[i].length;
  }
}

__global__ void compact_chunks(const float* x, const byte* scratch, const Chunk* chunks,
                               const Block* blocks, byte* packets) {
  const auto index = blockIdx.x / kChunksPerBlock;
  const auto in_block = blockIdx.x % kChunksPerBlock;
  auto* packet = packets + std::size_t{index} * kStride;
  if (blocks[index].kind == zero_block) return;
  if (blocks[index].kind == raw_block) {
    for (unsigned i = threadIdx.x; i < CS; i += blockDim.x)
      packet[in_block * CS + i] = reinterpret_cast<const byte*>(x)[std::size_t{blockIdx.x} * CS + i];
    return;
  }
  const auto chunk = chunks[blockIdx.x];
  for (unsigned i = threadIdx.x; i < chunk.length; i += blockDim.x)
    packet[chunk.offset + i] = scratch[std::size_t{blockIdx.x} * CS + i];
}

__global__ __launch_bounds__(TPB) void decode_chunks(
    const float* x, const std::uint32_t* selected, const Block* blocks, const byte* packets, float bound,
    float* restored, unsigned* failures) {
  __shared__ unsigned long long work[3 * (CS / sizeof(unsigned long long))];
  auto* in = reinterpret_cast<byte*>(work);
  auto* out = in + CS;
  auto* temp = out + CS;
  const auto index = blockIdx.x / kChunksPerBlock;
  const auto local = blockIdx.x % kChunksPerBlock;
  const auto block = blocks[index];
  const auto* packet = packets + std::size_t{index} * kStride;
  const auto scalar = std::size_t{blockIdx.x} * kChunkScalars;
  bool valid = true;
  unsigned offset = 0, size = 0;
  if (block.kind == native_block) {
    const auto* header = reinterpret_cast<const unsigned long long*>(packet);
    const auto* directory = reinterpret_cast<const unsigned short*>(packet + 16u);
    unsigned end = kNativeHeaderBytes;
    valid = header[0] == kBlockBytes && header[1] == __float_as_uint(bound);
    for (unsigned i = 0; i < kChunksPerBlock; ++i) {
      const auto length = directory[i];
      if (i == local) {
        offset = end;
        size = length;
      }
      valid &= length > 0 && length <= CS;
      end += length;
    }
    valid &= end == block.stored;
  } else if (block.kind == raw_block) {
    offset = local * CS;
    size = CS;
    valid = block.stored == kBlockBytes;
  } else {
    valid = block.kind == zero_block && block.stored == 0;
  }
  if (!valid) {
    if (!threadIdx.x) atomicAdd(failures, 1u);
    return;
  }
  const bool coded = size && size < CS;
  if (coded) {
    if (size < 2 || (unsigned(packet[offset + size - 1u]) << 8u |
                    unsigned(packet[offset + size - 2u])) != CS) {
      if (!threadIdx.x) atomicAdd(failures, 1u);
      return;
    }
    for (unsigned i = threadIdx.x; i < size; i += TPB) in[i] = packet[offset + i];
    __syncthreads();
    int extent = size;
    d_iRZE_1(extent, in, out, temp);
    __syncthreads();
    if (extent == CS) d_iBIT_4(extent, out, in, temp);
    __syncthreads();
    if (extent != CS) {
      if (!threadIdx.x) atomicAdd(failures, 1u);
      return;
    }
  }
  const auto* labels = reinterpret_cast<const std::uint32_t*>(in);
  unsigned mismatch = 0;
  for (unsigned i = threadIdx.x; i < kChunkScalars; i += TPB) {
    float q = 0.f;
    if (coded) {
      q = decode_label(labels[i], bound);
      mismatch += labels[i] != selected[scalar + i];
    } else if (size) {
      const auto* raw = packet + offset + sizeof(float)*i;
      const auto bits = unsigned(raw[0]) | (unsigned(raw[1]) << 8u) |
                        (unsigned(raw[2]) << 16u) | (unsigned(raw[3]) << 24u);
      q = __uint_as_float(bits);
      mismatch += __float_as_uint(q) != __float_as_uint(x[scalar + i]);
    } else {
      mismatch += x[scalar + i] != 0.f;
    }
    restored[scalar + i] = q;
  }
  if (mismatch) atomicAdd(failures, mismatch);
}

__host__ __device__ inline void add(Moments& a, const Moments& b) {
  a.n += b.n;
  a.q += b.q;
  a.m_re += b.m_re;
  a.m_im += b.m_im;
  a.e += b.e;
  a.max_abs = a.max_abs < b.max_abs ? b.max_abs : a.max_abs;
  a.over_abs += b.over_abs;
}

__global__ void accumulate(const float* x, const float* q, float bound, Moments* partial) {
  constexpr unsigned lanes = 128;
  __shared__ Moments sums[lanes];
  Moments sum{};
  for (unsigned i = 2u * threadIdx.x; i < kChunkScalars; i += 2u * lanes) {
    const auto base = std::size_t{blockIdx.x} * kChunkScalars + i;
    const double xr = x[base], xi = x[base+1], qr = q[base], qi = q[base+1];
    const double dr = xr - qr, di = xi - qi;
    sum.n += xr*xr + xi*xi;
    sum.q += qr*qr + qi*qi;
    sum.m_re += xr*qr + xi*qi;
    sum.m_im += xr*qi - xi*qr;
    sum.e += dr*dr + di*di;
    sum.max_abs = fmax(sum.max_abs, fmax(fabs(dr), fabs(di)));
    // Match the exact single-precision boundary tested by d_QABS_4.
    sum.over_abs += unsigned(fabsf(float(xr) - float(qr)) > bound) +
                    unsigned(fabsf(float(xi) - float(qi)) > bound);
  }
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned stride = lanes / 2u; stride; stride /= 2u) {
    if (threadIdx.x < stride) add(sums[threadIdx.x], sums[threadIdx.x + stride]);
    __syncthreads();
  }
  if (!threadIdx.x) partial[blockIdx.x] = sums[0];
}

inline Pack pack(const float* x, std::size_t count, float bound, const std::uint32_t* labels,
                 float* reloaded = nullptr) {
  validate_bound(bound);
  if (!x || !labels || !count || count % kBlockScalars || count / kChunkScalars > UINT_MAX)
    throw std::invalid_argument("PFPLRaw packing requires complete 16-qubit blocks");
  const unsigned blocks = count / kBlockScalars;
  const unsigned chunks = count / kChunkScalars;
  Device<byte> scratch(count * sizeof(float)), packets(std::size_t{blocks} * kStride);
  Device<Chunk> parts(chunks);
  Device<Block> summary(blocks);
  Device<unsigned> failures(1);
  Device<float> reload_storage(reloaded ? 0 : count);
  Device<Moments> partial(chunks);
  auto* output = reloaded ? reloaded : reload_storage.data;
  check(hipMemset(failures.data, 0, sizeof(unsigned)));
  hipLaunchKernelGGL(pack_chunks, dim3(chunks), dim3(TPB), 0, nullptr, x, labels, scratch.data, parts.data);
  hipLaunchKernelGGL(make_headers, dim3(blocks), dim3(1), 0, nullptr, parts.data, summary.data, packets.data, bound);
  hipLaunchKernelGGL(compact_chunks, dim3(chunks), dim3(256), 0, nullptr, x, scratch.data, parts.data, summary.data,
                     packets.data);
  hipLaunchKernelGGL(decode_chunks, dim3(chunks), dim3(TPB), 0, nullptr, x, labels, summary.data, packets.data, bound,
                     output, failures.data);
  check(hipGetLastError());
  unsigned errors = 0;
  check(hipMemcpy(&errors, failures.data, sizeof(errors), hipMemcpyDeviceToHost));
  if (errors) throw std::runtime_error("selected labels failed independent PFPLRaw packet decode");
  hipLaunchKernelGGL(accumulate, dim3(chunks), dim3(128), 0, nullptr, x, output, bound, partial.data);
  check(hipGetLastError());

  std::vector<Chunk> host_chunks(chunks);
  std::vector<Block> host_blocks(blocks);
  std::vector<Moments> host_moments(chunks);
  check(hipMemcpy(host_chunks.data(), parts.data, chunks * sizeof(Chunk), hipMemcpyDeviceToHost));
  check(hipMemcpy(host_blocks.data(), summary.data, blocks * sizeof(Block), hipMemcpyDeviceToHost));
  check(hipMemcpy(host_moments.data(), partial.data, chunks * sizeof(Moments), hipMemcpyDeviceToHost));
  Pack result;
  for (unsigned i = 0; i < blocks; ++i) {
    const auto block = host_blocks[i];
    result.bytes += kEnvelopeBytes + block.stored;
    if (block.kind == raw_block) {
      ++result.raw_blocks;
      result.raw_chunks += kChunksPerBlock;
      result.payload_bytes += kBlockBytes;
    } else if (block.kind == zero_block) {
      ++result.zero_blocks;
    } else {
      result.bytes += kParameterBytes;
      result.payload_bytes += block.stored - kNativeHeaderBytes;
      for (unsigned j = 0; j < kChunksPerBlock; ++j)
        result.raw_chunks += host_chunks[i*kChunksPerBlock+j].length == CS;
    }
  }
  for (const auto& m : host_moments) add(result.moments, m);
  if (!(std::isfinite(result.moments.e) && std::isfinite(result.moments.q) && std::isfinite(result.moments.n)))
    throw std::runtime_error("PFPLRaw packet reconstruction has nonfinite moments");
  return result;
}
}  // namespace pfpl_relax_native
