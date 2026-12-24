#pragma once
#include "dither_grid.hpp"
#include "raw_primitives.hpp"
#include <climits>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && (__AMDGCN_WAVEFRONT_SIZE == 64) && \
    __has_builtin(__builtin_amdgcn_perm) && __has_builtin(__builtin_amdgcn_ds_swizzle)
#define COMPQSIM_NATIVE_WAVE64 1
#else
#define COMPQSIM_NATIVE_WAVE64 0
#endif

namespace compqsim::backend::hip::native_codec::detail::full_chunk {
// Full BIT/RZE reuses the 16 KiB label slab. The side holds the scan,
// cursor and bitmap layers, rounded up for the shared 64-bit words.
constexpr int side_bytes = (33 * sizeof(int) + CS / 8 + CS / 64 + CS / 512 + 7) & ~7;
constexpr int work_bytes = COMPQSIM_NATIVE_WAVE64 ? CS + side_bytes : 3 * CS;
}  // namespace compqsim::backend::hip::native_codec::detail::full_chunk

#if COMPQSIM_NATIVE_WAVE64
namespace compqsim::backend::hip::native_codec::detail::full_chunk {
// Adapted from hipPFPL's full-chunk BIT/RZE implementation. The same
// bit transpose and block scan serve both packing and expansion.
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

template <int distance>
static __device__ inline void prefix_step(int lane, int& sum, int& offset)
{
  const int neighbor = __builtin_amdgcn_ds_swizzle(sum, 31 | (distance << 10));
  if (lane & distance) offset += neighbor;
  sum += neighbor;
}

// Each physical wave calculates the total of earlier waves after one
// publication. LDS holds only the eight wave totals, which are read-only
// until the caller's barrier after final ZE.
static __device__ inline int exclusive_offset(int count, int* scratch)
{
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave_index = tid / 64;
  int sum = count;
  int offset = 0;
  prefix_step<1>(lane, sum, offset);
  prefix_step<2>(lane, sum, offset);
  prefix_step<4>(lane, sum, offset);
  prefix_step<8>(lane, sum, offset);
  prefix_step<16>(lane, sum, offset);
  const int other_half = __shfl_xor_sync(~0ull, sum, 32, 64);
  if (tid & 32) offset += other_half;
  if ((tid & 63) == 0) scratch[wave_index] = sum + other_half;
  __syncthreads();

  // Contributions occupy the first eight lanes of each logical half-wave.
  if (wave_index != 0) {
    int prior = lane < wave_index ? scratch[lane] : 0;
    prior += __builtin_amdgcn_ds_swizzle(prior, 31 | (1 << 10));
    prior += __builtin_amdgcn_ds_swizzle(prior, 31 | (2 << 10));
    prior += __builtin_amdgcn_ds_swizzle(prior, 31 | (4 << 10));
    offset += __builtin_amdgcn_ds_swizzle(prior, 0);
  }
  return offset;
}

template <int mask>
static __device__ __forceinline__ unsigned int bit_shuffle_xor(unsigned int value)
{
  // Bit mode routes lane XOR independently within each 32-lane half-wave.
  return __builtin_amdgcn_ds_swizzle(value, 31 | (mask << 10));
}

template <int Distance, unsigned int Alternate>
static __device__ __forceinline__ unsigned int merge_bit_partner(unsigned int value, int lane)
{
  const unsigned int peer = bit_shuffle_xor<Distance>(value);
  const bool upper = (lane & Distance) != 0;
  const unsigned int from_peer = upper ? ~Alternate : Alternate;
  const unsigned int shift = upper ? 32 - Distance : Distance;
  const unsigned int rotated = __funnelshift_r(peer, peer, shift);
  return (value & ~from_peer) | (rotated & from_peer);
}

static __device__ __forceinline__ unsigned int transpose(unsigned int a, int sublane,
    unsigned int permute16, unsigned int permute8)
{
  unsigned int q = bit_shuffle_xor<16>(a);
  a = __builtin_amdgcn_perm(q, a, permute16);
  q = bit_shuffle_xor<8>(a);
  a = __builtin_amdgcn_perm(q, a, permute8);

  a = merge_bit_partner<4, 0x0F0F0F0Fu>(a, sublane);
  a = merge_bit_partner<2, 0x33333333u>(a, sublane);
  a = merge_bit_partner<1, 0x55555555u>(a, sublane);
  return a;
}

}  // namespace compqsim::backend::hip::native_codec::detail::full_chunk
#endif
