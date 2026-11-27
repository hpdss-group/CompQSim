#pragma once

#include "pfpl_relax_native.hpp"

namespace native_pair_pfpl {
namespace pinned = pfpl_relax_native;

using pinned::Block;
using pinned::Chunk;
using pinned::Kind;
using pinned::native_block;
using pinned::raw_block;
using pinned::zero_block;

constexpr unsigned kChunkScalars = pinned::kChunkScalars;
constexpr unsigned kBlockScalars = 2u << 15u;
constexpr unsigned kBlockBytes = kBlockScalars * sizeof(float);
constexpr unsigned kChunksPerBlock = kBlockScalars / kChunkScalars;
constexpr unsigned kNativeHeaderBytes = 16u + 2u * kChunksPerBlock;
constexpr unsigned kStride = (kBlockBytes + kNativeHeaderBytes + 7u) & ~7u;
static_assert(kBlockBytes == 262144 && kChunksPerBlock == 16 && kNativeHeaderBytes == 48);

struct DecodeItem {
  const byte* payload;
  float* output;
  Block block;
  float bound;
};

__global__ void make_headers(Chunk* chunks, Block* blocks, byte* packets, float bound) {
  auto* own = chunks + std::size_t(blockIdx.x) * kChunksPerBlock;
  auto* packet = packets + std::size_t(blockIdx.x) * kStride;
  unsigned end = kNativeHeaderBytes, nonzero = 0;
  for (unsigned i = 0; i < kChunksPerBlock; ++i) {
    own[i].offset = end;
    end += own[i].length;
    nonzero |= own[i].nonzero;
  }
  if (!nonzero) {
    blocks[blockIdx.x] = {0u, zero_block};
  } else if (end + pinned::kParameterBytes >= kBlockBytes) {
    blocks[blockIdx.x] = {kBlockBytes, raw_block};
  } else {
    blocks[blockIdx.x] = {end, native_block};
    auto* header = reinterpret_cast<unsigned long long*>(packet);
    header[0] = kBlockBytes;
    header[1] = __float_as_uint(bound);
    auto* directory = reinterpret_cast<unsigned short*>(packet + 16u);
    for (unsigned i = 0; i < kChunksPerBlock; ++i) directory[i] = own[i].length;
  }
}

__global__ void compact(const float* original, const byte* scratch, const Chunk* chunks,
                        const Block* blocks, byte* packets) {
  const auto parent = blockIdx.x / kChunksPerBlock;
  const auto local = blockIdx.x % kChunksPerBlock;
  const auto block = blocks[parent];
  if (block.kind == zero_block) return;
  const auto chunk = chunks[blockIdx.x];
  const auto offset = std::size_t(blockIdx.x) * CS;
  auto* packet = packets + std::size_t(parent) * kStride;
  const bool raw = block.kind == raw_block;
  const auto* source = raw ? reinterpret_cast<const byte*>(original) : scratch;
  auto* dest = packet + (raw ? local * CS : chunk.offset);
  const auto length = raw ? unsigned(CS) : chunk.length;
  for (unsigned i = threadIdx.x; i < length; i += blockDim.x) dest[i] = source[offset + i];
}

// Device buffers reserve one 262144-byte scratch slice and one kStride
// packet slot per parent block, 16 Chunk records and one Block summary.
inline void pack_labels(const float* input, const std::uint32_t* symbols, unsigned blocks,
                        float bound, byte* scratch, Chunk* chunks, Block* results, byte* packets,
                        hipStream_t stream) {
  pinned::validate_bound(bound);
  if (!input || !symbols || !blocks || blocks > UINT_MAX / kChunksPerBlock ||
      !scratch || !chunks || !results || !packets)
    throw std::invalid_argument("paired PFPL needs complete b15 representative blocks and scratch");
  const auto count = blocks * kChunksPerBlock;
  hipLaunchKernelGGL(pinned::pack_chunks, dim3(count), dim3(TPB), 0, stream,
                     input, symbols, scratch, chunks);
  hipLaunchKernelGGL(native_pair_pfpl::make_headers, dim3(blocks), dim3(1), 0, stream,
                     chunks, results, packets, bound);
  hipLaunchKernelGGL(native_pair_pfpl::compact, dim3(count), dim3(256), 0, stream,
                     input, scratch, chunks, results, packets);
  pinned::check(hipGetLastError());
}

// Use the effective coefficient of each scalar when computing encode-time
// moments on the original pair. A raw piece retains the exact representative.
__device__ inline float accepted_scalar(const float* original, const std::uint32_t* symbols,
                                        const Chunk* chunks, const Block* blocks,
                                        std::size_t scalar, float bound) {
  const auto kind = blocks[scalar / kBlockScalars].kind;
  if (kind == zero_block) return 0.f;
  if (kind == raw_block || chunks[scalar / kChunkScalars].length == CS) return original[scalar];
  return pinned::decode_label(symbols[scalar], bound);
}

__device__ inline unsigned long long read_word(const byte* p, unsigned width) {
  unsigned long long word = 0;
  for (unsigned i = 0; i < width; ++i) word |= static_cast<unsigned long long>(p[i]) << (8u * i);
  return word;
}

__global__ __launch_bounds__(TPB) void decode_chunks(const DecodeItem* items, unsigned* failures) {
  __shared__ unsigned long long work[3 * (CS / sizeof(unsigned long long))];
  auto* in = reinterpret_cast<byte*>(work);
  auto* out = in + CS;
  auto* temp = out + CS;
  const auto local = blockIdx.x % kChunksPerBlock;
  const auto item = items[blockIdx.x / kChunksPerBlock];
  const auto* packet = item.payload;
  const auto block = item.block;
  unsigned start = 0, size = 0;
  bool valid = item.output != nullptr;
  if (block.kind == native_block) {
    valid &= packet && block.stored > kNativeHeaderBytes && block.stored < kBlockBytes &&
        item.bound >= FLT_MIN && item.bound <= FLT_MAX / 2.f;
    if (valid) {
      valid = read_word(packet, 8) == kBlockBytes &&
          read_word(packet + 8u, 8) == __float_as_uint(item.bound);
      unsigned end = kNativeHeaderBytes;
      for (unsigned i = 0; i < kChunksPerBlock; ++i) {
        const auto length = static_cast<unsigned>(read_word(packet + 16u + 2u * i, 2));
        valid &= length >= 2u && length <= CS;
        if (i == local) {
          start = end;
          size = length;
        }
        end += length;
      }
      valid &= end == block.stored;
    }
  } else if (block.kind == raw_block) {
    valid &= packet && block.stored == kBlockBytes;
    start = local * CS;
    size = CS;
  } else {
    valid &= block.kind == zero_block && block.stored == 0u;
  }
  if (!valid) {
    if (!threadIdx.x) atomicAdd(failures, 1u);
    return;
  }

  const bool coded = size && size < CS;
  if (coded) {
    if ((unsigned(packet[start + size - 1u]) << 8u |
         unsigned(packet[start + size - 2u])) != CS) {
      if (!threadIdx.x) atomicAdd(failures, 1u);
      return;
    }
    for (unsigned i = threadIdx.x; i < size; i += TPB) in[i] = packet[start + i];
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
  const auto* symbols = reinterpret_cast<const std::uint32_t*>(in);
  auto* destination = item.output + local * kChunkScalars;
  for (unsigned i = threadIdx.x; i < kChunkScalars; i += TPB) {
    if (coded) destination[i] = pinned::decode_label(symbols[i], item.bound);
    else if (size) destination[i] = __uint_as_float(
        static_cast<unsigned>(read_word(packet + start + sizeof(float) * i, sizeof(float))));
    else destination[i] = 0.f;
  }
}

// Items and failure counter are device addresses; the caller resets and
// checks the counter on the active stream. Payloads can have distinct roots.
inline void decode(const DecodeItem* items, unsigned count, unsigned* failures, hipStream_t stream) {
  if (!count) return;
  if (!items || !failures || count > UINT_MAX / kChunksPerBlock)
    throw std::invalid_argument("paired PFPL needs device decode items and a failure counter");
  hipLaunchKernelGGL(native_pair_pfpl::decode_chunks, dim3(count * kChunksPerBlock), dim3(TPB), 0, stream,
                     items, failures);
  pinned::check(hipGetLastError());
}

}  // namespace native_pair_pfpl
