#pragma once
#include "full_chunk.hpp"

namespace compqsim::backend::hip::native_codec::detail::full_chunk {
struct SoaRealDest {
  float* re = nullptr;
  float* im = nullptr;
};
static __device__ inline void store_at(float* dst, int idx, float value) { dst[idx] = value; }
static __device__ inline void store_at(float2* dst, int idx, float value) {
  dst[idx] = make_float2(value, 0.f);
}
static __device__ inline void store_at(SoaRealDest dst, int idx, float value) {
  dst.re[idx] = value;
  dst.im[idx] = 0.f;
}

// Packet starts need not be aligned. Copy raw bytes, including any FP32 tail.
static __device__ inline void copy_chunk(byte* dst, const byte* src, int size) {
  for (int i = threadIdx.x; i < size / 8; i += TPB)
    __builtin_memcpy(dst + 8 * i, src + 8 * i, 8);
  if (int(threadIdx.x) < (size & 7)) {
    const int i = size - 1 - threadIdx.x;
    dst[i] = src[i];
  }
}
}  // namespace compqsim::backend::hip::native_codec::detail::full_chunk

#if COMPQSIM_NATIVE_WAVE64
namespace compqsim::backend::hip::native_codec::detail::full_chunk {

/*
This file is part of the LC framework for synthesizing high-speed parallel lossless and error-bounded lossy data compression and decompression algorithms for CPUs and GPUs.

BSD 3-Clause License

Copyright (c) 2021-2024, Noushin Azami, Alex Fallin, Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, and Martin Burtscher
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

URL: The latest version of this code is available at https://github.com/burtscher/LC-framework.

Sponsor: This code is based upon work supported by the U.S. Department of Energy, Office of Science, Office of Advanced Scientific Research (ASCR), under contract DE-SC0022223.
*/

// Swizzle full inverse-BIT planes across LDS banks without moving words
// within their aligned 16-byte group. Each plane occupies 128 uint32 words.
static __device__ __forceinline__ unsigned int ze_full_byte_bit_word_index(unsigned int word)
{
  return word ^ (((word >> 7) & 7u) << 2);
}

static __device__ __forceinline__ unsigned long long ze_expand_packed_word(
    unsigned long long packed, unsigned int bm)
{
  // One presence bit per nibble. Summing earlier nibbles gives the
  // absolute packed byte index (0..7) for every present output byte.
  unsigned int present = (bm | (bm << 12)) & 0x000f000fu;
  present = (present | (present << 6)) & 0x03030303u;
  present = (present | (present << 3)) & 0x11111111u;
  const unsigned int ranks = present * 0x11111110u;
  const unsigned int valid = present * 15u;
  // Selector 12 writes zero instead of reading either packed operand.
  const unsigned int selectors = (ranks & valid) | (0xccccccccu & ~valid);
  // v_perm uses one byte per selector. Interleave even and odd nibbles
  // into the low and high four-byte control words.
  const unsigned int even = selectors & 0x0f0f0f0fu;
  const unsigned int odd = (selectors >> 4) & 0x0f0f0f0fu;
  const unsigned int low_control = __builtin_amdgcn_perm(odd, even, 0x05010400u);
  const unsigned int high_control = __builtin_amdgcn_perm(odd, even, 0x07030602u);
  const unsigned int packed_lo = static_cast<unsigned int>(packed);
  const unsigned int packed_hi = static_cast<unsigned int>(packed >> 32);
  const unsigned int lo = __builtin_amdgcn_perm(packed_hi, packed_lo, low_control);
  const unsigned int hi = __builtin_amdgcn_perm(packed_hi, packed_lo, high_control);
  return static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32);
}

// Compute packed addresses by rank and expand four consecutive 8-byte output words per thread.
template<bool Swizzle>
static __device__ inline bool d_ZEdecode_full_byte_permute(const byte* datain, int payload_bytes,
    const byte* bitmap, byte* out, int* temp_w)
{
  constexpr int words_per_thread = 4;
  const int tid = threadIdx.x;
  const auto* bitmap_words = reinterpret_cast<const unsigned int*>(bitmap);
  const unsigned int marks = bitmap_words[tid];
  const unsigned int count = __popc(marks);
  const unsigned int end = exclusive_offset(count, temp_w) + count;
  if (payload_bytes < 0 || end > static_cast<unsigned int>(payload_bytes) ||
      (tid == TPB - 1 && end != static_cast<unsigned int>(payload_bytes))) {
    return false;
  }
  const int base = static_cast<int>(end - count);
  auto* output_words = reinterpret_cast<unsigned long long*>(out);
  #pragma unroll
  for (int next = 0; next < words_per_thread; ++next) {
    const unsigned int bm = (marks >> (8 * next)) & 255u;
    unsigned long long expanded = 0;
    if (bm != 0) {
      const unsigned int previous = marks & ((1u << (8 * next)) - 1u);
      const int pos = base + static_cast<int>(__popc(previous));
      unsigned long long packed = 0;
      if (payload_bytes >= 8) {
        // An end group can reuse the last complete window. Validation of
        // this lane's span guarantees a shift in [0, 56] and enough bytes.
        const int start = min(pos, payload_bytes - 8);
        __builtin_memcpy(&packed, datain + start, sizeof(packed));
        packed >>= 8 * (pos - start);
      } else {
        const int valid = static_cast<int>(__popc(bm));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (i < valid) packed |= static_cast<unsigned long long>(datain[pos + i]) << (8 * i);
        }
      }
      expanded = ze_expand_packed_word(packed, bm);
    }
    const unsigned int word = tid * words_per_thread + next;
    output_words[Swizzle ? ze_full_byte_bit_word_index(2 * word) / 2 : word] = expanded;
  }
  return true;
}

static __device__ inline int d_iRZE_upper_byte(int cursor, const byte* in, byte* bitmap, int* temp_w)
{
  constexpr int width = 32;
  constexpr int layer256_offset = 2048;
  constexpr int layer32_offset = layer256_offset + 256;
  constexpr int top_offset = layer32_offset + 32;
  auto* const layer256_start = reinterpret_cast<int*>(bitmap + top_offset);
  const int tid = threadIdx.x;

  if (tid < width) {
    unsigned int top_bits = 0;
    if (tid == 0) {
      // The last four encoded bytes need not be naturally aligned.
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        top_bits |= static_cast<unsigned int>(in[cursor - 4 + i]) << (8 * i);
      }
    }
    top_bits = __shfl_sync(pfpl_warp32_mask(~0u), top_bits, 0, width);
    const int layer32_start = cursor - 4 - __popc(top_bits);
    const int through = __popc(top_bits & ((1u << tid) - 1u)) +
                        static_cast<int>((top_bits >> tid) & 1u);
    const unsigned int mask = (layer32_start < 0 || through == 0) ? 0 : in[layer32_start + through - 1];
    bitmap[layer32_offset + tid] = static_cast<byte>(mask);

    const int changes = __popc(mask);
    int total = changes;
    int exclusive = 0;
    prefix_step<1>(tid, total, exclusive);
    prefix_step<2>(tid, total, exclusive);
    prefix_step<4>(tid, total, exclusive);
    prefix_step<8>(tid, total, exclusive);
    prefix_step<16>(tid, total, exclusive);
    temp_w[tid] = exclusive;
    if (tid == width - 1) *layer256_start = layer32_start - total;
  }
  __syncthreads();  // Publish the 32 masks, offsets and common cursor.

  const int start = *layer256_start;
  if (start < 0) return -1;
  if (tid < 256) {
    const int byte_index = tid / 8;
    const int bit = tid % 8;
    const unsigned int mask = bitmap[layer32_offset + byte_index];
    const int through = temp_w[byte_index] + __popc(mask & ((1u << bit) - 1u)) +
                        static_cast<int>((mask >> bit) & 1u);
    bitmap[layer256_offset + tid] = (through == 0) ? 0 : in[start + through - 1];
  }
  __syncthreads();  // Publish the reconstructed 256-byte level to the wide decode.
  return start;
}

// One rank group uses at most four consecutive change-stream bytes.
// When all four positions change, the preceding group's value is irrelevant.
static __device__ inline unsigned int reconstruct_ranked_bitmap_word(
    const byte* packed, int packed_total, int preceding, unsigned int marks)
{
  if (packed_total >= 4) {
    unsigned int word;
    if (marks == 15u) {
      __builtin_memcpy(&word, packed + preceding, sizeof(word));
      return word;
    }

    const int front = preceding > 0 ? preceding - 1 : 0;
    const int start = min(front, packed_total - 4);
    __builtin_memcpy(&word, packed + start, sizeof(word));

    // Place one mark in the low bit of each byte, then accumulate the
    // inclusive local rank. A lane at rank zero needs an initial zero.
    unsigned int presence = (marks | (marks << 14)) & 0x00030003u;
    presence = (presence | (presence << 7)) & 0x01010101u;
    const unsigned int ranks = presence * 0x01010101u;
    if (preceding == 0) word <<= 8;
    const unsigned int selectors = ranks + static_cast<unsigned int>(front - start) * 0x01010101u;
    return __builtin_amdgcn_perm(0u, word, selectors);
  }

  unsigned int word = 0;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rank = preceding + __popc(marks & ((2u << i) - 1u));
    const unsigned int value = rank == 0 ? 0u : packed[rank - 1];
    word |= value << (8 * i);
  }
  return word;
}

// Recover the first 2048-byte bitmap from the 256-byte change mask. A
// single scan supplies both the packed length and each lane's initial rank.
static __device__ inline int d_iRZE_ranked_bitmap_2048(
    int packed_end, const byte* in, byte* bitmap, int* scratch)
{
  constexpr int bitmap_bytes = 2048;
  constexpr int total_offset = bitmap_bytes + 256 + 32;
  const int tid = threadIdx.x;
  const unsigned int marks = (bitmap[bitmap_bytes + tid / 2] >> (4 * (tid & 1))) & 15u;
  const int count = __popc(marks);
  const int preceding = exclusive_offset(count, scratch);
  // The upper-level cursor is already in registers, so its LDS slot can
  // publish the packed byte count for this level.
  auto* const total = reinterpret_cast<int*>(bitmap + total_offset);
  if (tid == TPB - 1) *total = preceding + count;
  __syncthreads();

  const int packed_begin = packed_end - *total;
  if (packed_begin < 0) return -1;

  const unsigned int word = reconstruct_ranked_bitmap_word(in + packed_begin, *total, preceding, marks);
  reinterpret_cast<unsigned int*>(bitmap)[tid] = word;
  return packed_begin;
}

template<bool Swizzle>
static __device__ inline bool expand_bitmap(const byte* source, int stored,
    byte* expanded, int* scratch)
{
  static_assert(CS == 16384 && TPB == 512);
  const int payload_end = stored - 2;
  if (payload_end == 0) {
    auto* words = reinterpret_cast<unsigned long long*>(expanded);
    for (int word = threadIdx.x; word < static_cast<int>(CS / sizeof(*words)); word += TPB)
      words[word] = 0;
    return true;
  }

  auto* bitmap = reinterpret_cast<byte*>(scratch + 32);
  const int layer256_start = d_iRZE_upper_byte(payload_end, source, bitmap, scratch);
  if (layer256_start < 0) return false;  // CTA-uniform published cursor.
  const int ze_end = d_iRZE_ranked_bitmap_2048(layer256_start, source, bitmap, scratch);
  if (ze_end < 0) return false;  // CTA-uniform published rank total.
  __syncthreads();
  return d_ZEdecode_full_byte_permute<Swizzle>(source, ze_end, bitmap, expanded, scratch);
}

template<class Output>
static __device__ inline void restore_full_chunk(const byte* expanded, Output result, float eb2, DGrid dg, unsigned base)
{
  constexpr int width = 32;
  constexpr int words = CS / sizeof(float);
  static_assert(words % TPB == 0 && TPB % width == 0);

  const auto* storage = reinterpret_cast<const unsigned int*>(expanded);
  const int tid = threadIdx.x;
  const int lane = tid % width;
  const unsigned int p16 = (lane & 16) ? 0x05040100u : 0x03020706u;
  const unsigned int p8 = (lane & 8) ? 0x06020400u : 0x03070105u;

  // Coordinates are relative to this packet. Even all-zero BIT labels can
  // carry nonzero dither reconstruction when the zero sentinel is disabled.
  #pragma unroll
  for (int row = 0; row < words / TPB; ++row) {
    const int word = tid + row * TPB;
    const int source = word / width + lane * (words / width);
    unsigned int packed = storage[ze_full_byte_bit_word_index(source)];
    packed = transpose(packed, lane, p16, p8);
    store_at(result, word, dgrid_value(packed, eb2, dg, base + word));
  }
}

}  // namespace compqsim::backend::hip::native_codec::detail::full_chunk
#endif

namespace compqsim::backend::hip::native_codec::detail::full_chunk {
// The directory already bounds the extent. A uniform failure leaves
// the output untouched. Only full BIT planes use the wave64 swizzle.
template<bool Whole, class Output>
static __device__ inline bool unpack(const byte* source, int stored, int raw_size,
                                     byte* slab, Output result, float step, DGrid dg, unsigned base) {
  if ((stored != 2 && stored < 6) ||
      (int(source[stored - 2]) | (int(source[stored - 1]) << 8)) != raw_size) return false;
  auto* labels = slab + CS;
#if COMPQSIM_NATIVE_WAVE64
  const bool ok = expand_bitmap<Whole>(source, stored, slab, reinterpret_cast<int*>(labels));
  if (__syncthreads_or(!ok)) return false;
  if constexpr (Whole) {
    restore_full_chunk(slab, result, step, dg, base);
    return true;
  }
#else
  copy_chunk(labels, source, stored);
  __syncthreads();
  d_iRZE_1(stored, labels, slab, labels + CS);
  if (__syncthreads_or(stored != raw_size)) return false;
#endif
  d_iBIT_4(raw_size, slab, labels);
  __syncthreads();
  const auto* words = reinterpret_cast<const unsigned*>(labels);
  for (unsigned j = threadIdx.x; j < raw_size / sizeof(float); j += TPB)
    store_at(result, static_cast<int>(j), dgrid_value(words[j], step, dg, base + j));
  return true;
}
}  // namespace compqsim::backend::hip::native_codec::detail::full_chunk
