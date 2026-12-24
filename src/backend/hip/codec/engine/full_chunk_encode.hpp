#pragma once
#include "full_chunk.hpp"

#if COMPQSIM_NATIVE_WAVE64
namespace compqsim::backend::hip::native_codec::detail::full_chunk {
/*
This file is part of the LC framework for synthesizing high-speed parallel lossless and error-bounded lossy data compression and decompression algorithms for CPUs and GPUs.

BSD 3-Clause License

Copyright (c) 2021-2025, Noushin Azami, Alex Fallin, Brandon Burtchell, Andrew Rodriguez, Benila Jerald, Yiqian Liu, and Martin Burtscher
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

// Gather the high bit of each nonzero byte into one four-bit bitmap.
static __device__ __forceinline__ unsigned int nonzero_byte_mask(unsigned int word)
{
  constexpr unsigned int low = 0x7f7f7f7fu;
  constexpr unsigned int high = 0x80808080u;
  const unsigned int nonzero = (((word & low) + low) | word) & high;
  return (nonzero * 0x00204081u) >> 28;
}

static __device__ __forceinline__ unsigned int upper_predecessor(unsigned int value, int lane)
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && defined(__gfx936__) && (__AMDGCN_WAVEFRONT_SIZE == 64)
#if __has_builtin(__builtin_amdgcn_mov_dpp) && __has_builtin(__builtin_amdgcn_ds_swizzle)
  const unsigned int inside = __builtin_amdgcn_mov_dpp(value, 0x111, 0xf, 0xf, false);
  const unsigned int boundary = __builtin_amdgcn_ds_swizzle(value, 31 | (31 << 10));
  return lane == 16 ? boundary : inside;
#endif
#endif
  (void)lane;
  return pfpl_shfl_up_sync(~0u, value, 1, 32);
}

// Finish both upper byte bitmap layers in a logical warp. Each lane owns
// eight input bytes and keeps their one-byte change mask in registers.
static __device__ inline bool encode_upper(const byte* in, byte* out,
                                                   int& capacity, int* result, int raw_bytes)
{
  constexpr int width = 32;
  const int lane = threadIdx.x;
  if (lane < width) {
    const auto* words = reinterpret_cast<const unsigned int*>(in);
    const unsigned int lo = words[2 * lane];
    const unsigned int hi = words[2 * lane + 1];
    const unsigned int prior_word = upper_predecessor(hi, lane);
    const unsigned int prior_byte = (lane == 0) ? 0u : (prior_word >> 24);
    const unsigned int low_changes = nonzero_byte_mask(lo ^ ((lo << 8) | prior_byte));
    const unsigned int high_changes = nonzero_byte_mask(hi ^ ((hi << 8) | (lo >> 24)));
    const unsigned int changes = low_changes | (high_changes << 4);
    const unsigned int prior_changes = upper_predecessor(changes, lane);
    const unsigned int top = pfpl_ballot_sync(~0u, changes != ((lane == 0) ? 0u : prior_changes));

    const int count = __popc(changes);
    int next_start = count;
    int exclusive = 0;
    prefix_step<1>(lane, next_start, exclusive);
    prefix_step<2>(lane, next_start, exclusive);
    prefix_step<4>(lane, next_start, exclusive);
    prefix_step<8>(lane, next_start, exclusive);
    prefix_step<16>(lane, next_start, exclusive);
    const int top_start = next_start + __popc(top);
    const int length = top_start + sizeof(unsigned int);
    if (length < capacity) {
      int position = exclusive;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        if ((low_changes >> i) & 1u) out[position++] = lo >> (8 * i);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        if ((high_changes >> i) & 1u) out[position++] = hi >> (8 * i);
      }
      if ((top >> lane) & 1u) {
        const int rank = __popc(top & ((1u << lane) - 1u));
        out[next_start + rank] = changes;
      }
      if (lane < 4) out[top_start + lane] = top >> (8 * lane);
    }
    if (lane == 0) {
      if (length < capacity) {
        out[length] = raw_bytes;
        out[length + 1] = raw_bytes >> 8;
      }
      *result = (length < capacity) ? length : 0;
    }
  }
  __syncthreads();
  const int length = *result;
  if (length == 0) return false;
  capacity = length;
  return true;
}

// Consume the transformed words in codec bit-plane order. After the read
// fence, the same slab can hold the contiguous encoded bytes.
static __device__ inline bool finish_remapped(int& csize, byte* slab, int* scratch)
{
  static_assert(CS == 16384 && TPB == 512);
  constexpr int word_bytes = sizeof(unsigned int);
  constexpr int rows_per_warp = CS / word_bytes / TPB;
  constexpr int warps = TPB / 32;
  const int tid = threadIdx.x;
  const int consumer = tid ^ (tid / warps);
  const auto* words = reinterpret_cast<const unsigned int*>(slab);
  auto* bitmap = reinterpret_cast<unsigned int*>(scratch + 32 + 1);

  // In scan order, each lane owns 32 ZE bytes and four first-layer RE bytes.
  constexpr int ze_bits = 15;
  constexpr int ze_mask = (1 << ze_bits) - 1;
  constexpr int bitmap_bytes = CS / 8;
  constexpr int avail = CS - 2;
  static_assert(CS <= ze_mask && (static_cast<long long>(bitmap_bytes) << ze_bits) + CS <= INT_MAX);

  auto* bitmap_bytes_ptr = reinterpret_cast<byte*>(bitmap);
  const unsigned int bitmap_word = bitmap[tid];
  const unsigned int previous = (tid == 0) ? 0u : bitmap_bytes_ptr[tid * word_bytes - 1];
  const unsigned int changed = nonzero_byte_mask(bitmap_word ^ ((bitmap_word << 8) | previous));
  const int pair = __popc(bitmap_word) | (__popc(changed) << ze_bits);
  const int prefix = exclusive_offset(pair, scratch);
  if (tid == TPB - 1) scratch[32] = prefix + pair;
  __syncthreads();  // Publish the packed total.

  const int total = scratch[32];
  const int ze_length = total & ze_mask;
  const int wpos = ze_length + (total >> ze_bits);
  if (wpos >= avail) return false;

  if (ze_length != 0) {
    unsigned int scatter_words[rows_per_warp];
    if (bitmap_word != 0) {
      #pragma unroll
      for (int row = 0; row < rows_per_warp; ++row) {
        scatter_words[row] = words[row * TPB + consumer];
      }
    }
    __syncthreads();  // Finish all exchange reads before any payload overwrites the slab.

    const unsigned int other = pfpl_shfl_xor_sync(~0, changed, 1, 32);
    if ((tid & 1) == 0) bitmap_bytes_ptr[bitmap_bytes + tid / 2] = changed | (other << 4);
    int re_pos = ze_length + (prefix >> ze_bits);
    #pragma unroll
    for (int i = 0; i < word_bytes; ++i) {
      if ((changed >> i) & 1u) slab[re_pos++] = bitmap_word >> (8 * i);
    }

    if (bitmap_word != 0) {
      int pos = prefix & ze_mask;
      #pragma unroll
      for (int i = 0; i < rows_per_warp * word_bytes; ++i) {
        if ((bitmap_word >> i) & 1u) {
          slab[pos++] = scatter_words[i / word_bytes] >> ((i % word_bytes) * 8);
        }
      }
    }
  }
  if (wpos == 0) {
    if (tid == 0) {
      slab[0] = static_cast<byte>(CS);
      slab[1] = static_cast<byte>(CS >> 8);
    }
    csize = 2;
    return true;
  }
  __syncthreads();  // Publish the first RE mask before the upper levels read it.
  int capacity = avail - wpos;
  if (!encode_upper(bitmap_bytes_ptr + bitmap_bytes, slab + wpos,
                                capacity, &scratch[32], CS)) return false;
  csize = wpos + capacity + 2;
  return true;
}

template<bool Direct>
static __device__ inline bool encode(byte* slab, int* scratch, int& stored,
                                     const float* input, float bound) {
  const auto* labels = reinterpret_cast<const unsigned int*>(slab);
  constexpr int width = 32;
  constexpr int warps = TPB / width;
  constexpr int rows = CS / sizeof(unsigned int) / TPB;
  static_assert(rows == 8 && warps == 16);
  const int tid = threadIdx.x;
  const int lane = tid % width;
  const int warp = tid / width;
  // For input i the native BIT destination is i/32 + lane*128.
  // Each group below owns 8 consecutive such words in native order.
  const int group = lane * warps + warp;
  const int producer = group ^ (group / warps);
  auto* bit_words = reinterpret_cast<unsigned int*>(slab);
  auto* bitmap = reinterpret_cast<unsigned int*>(scratch + width + 1);
  const unsigned int permute16 = (lane & 16) ? 0x05040100u : 0x03020706u;
  const unsigned int permute8 = (lane & 8) ? 0x06020400u : 0x03070105u;
  unsigned int transformed[rows], bits = 0;
  #pragma unroll
  for (int row = 0; row < rows; ++row) {
    const int i = (warp * rows + row) * width + lane;
    const auto label = Direct ? qabs_label(input[i], .5f / bound, 2 * bound, bound) : labels[i];
    const auto word = transpose(label, lane, permute16, permute8);
    transformed[row] = word;
    bits |= nonzero_byte_mask(word) << (4 * row);
  }
  // Staged labels must all be read before the slab is overwritten.
  // A direct load reads only the disjoint input buffer.
  if constexpr (!Direct) __syncthreads();
  bitmap[group] = bits;
  if (bits != 0) {
    #pragma unroll
    for (int row = 0; row < rows; ++row) bit_words[row * TPB + producer] = transformed[row];
  }
  __syncthreads();
  return finish_remapped(stored, slab, scratch) && stored < CS;
}

}  // namespace compqsim::backend::hip::native_codec::detail::full_chunk
#endif

namespace compqsim::backend::hip::native_codec::detail::full_chunk {
// Both real and complex encoders enter here with staged labels, except
// the direct full-plane path which reads its FP32 input in encode().
template<bool Whole, bool Direct = false>
static __device__ inline bool pack(byte* slab, int& stored, const float* input = nullptr,
                                   float bound = 0.f) {
  static_assert(!Direct || (Whole && COMPQSIM_NATIVE_WAVE64));
#if COMPQSIM_NATIVE_WAVE64
  if constexpr (Whole) return encode<Direct>(slab, reinterpret_cast<int*>(slab + CS), stored, input, bound);
#endif
  (void)input;
  (void)bound;
  auto* bits = slab + CS;
  const auto raw_size = stored;
  d_BIT_4(stored, slab, bits);
  __syncthreads();
  return d_RZE_1(stored, bits, slab, bits + CS) && stored < raw_size;
}
}  // namespace compqsim::backend::hip::native_codec::detail::full_chunk
