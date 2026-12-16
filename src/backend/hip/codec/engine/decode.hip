#include "batch_backend.hpp"
#include "dither_grid.hpp"
#include "full_chunk_decode.hpp"

namespace compqsim::backend::hip::native_codec::detail {
namespace {

static_assert(CS == batch_chunk_bytes);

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

// Packet starts need not be aligned. Copy raw bytes, including any FP32 tail.
static __device__ inline void copy_chunk(byte* dst, const byte* src, int size) {
  for (int i = threadIdx.x; i < size / 8; i += TPB)
    __builtin_memcpy(dst + 8 * i, src + 8 * i, 8);
  if (int(threadIdx.x) < (size & 7)) {
    const int i = size - 1 - threadIdx.x;
    dst[i] = src[i];
  }
}

static __device__ __forceinline__ void unpack_rice_eight(RiceGroup group, const unsigned short* positions,
                                                        unsigned lane, unsigned (&words)[8]) {
  const unsigned first = 8 * lane;
  int previous = first ? int(positions[first - 1]) : -1;
  const auto* remainder = group.remainder + lane * group.k;
  const unsigned mask = (1u << group.k) - 1;
  // Eight remainders occupy k bytes. For k <= 8, the first four labels
  // fit in the leading word and the other four in the trailing word.
  // The words can overlap. For k < 4 the single load can extend at most
  // three bytes into the validated unary field. k == 0 needs no load.
  const bool narrow = group.k <= 8;
  const unsigned tail = group.k > 4 ? group.k - 4 : 0;
  const unsigned lo = narrow && group.k ? rice_u32(remainder) : 0;
  const unsigned hi = narrow && tail ? rice_u32(remainder + tail) : lo;
  #pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    const int position = positions[first + j];
    const auto quotient = unsigned(position - previous - 1);
    const auto bit = j * group.k;
    unsigned rest;
    if (narrow) {
      const unsigned word = j < 4 ? lo : hi;
      const unsigned shift = j < 4 ? bit : bit - 8 * tail;
      rest = (word >> shift) & mask;
    } else {
      rest = (rice_u32(remainder + bit / 8) >> (bit % 8)) & mask;
    }
    words[j] = (quotient << group.k) | rest;
    previous = position;
  }

  // The prevalidated table is sorted and unique. Each lane installs only
  // the escaped words in its own span before writing or predicting.
  if (group.escape_count) {
    unsigned left = 0, right = group.escape_count;
    while (left < right) {
      const auto middle = (left + right) / 2;
      if (rice_u16(group.escapes + 6 * middle) < first) left = middle + 1;
      else right = middle;
    }
    for (; left < group.escape_count; ++left) {
      const auto* escape = group.escapes + 6 * left;
      const auto symbol = rice_u16(escape);
      if (symbol >= first + 8) break;
      // Constant destinations keep the eight words in registers.
      const auto literal = rice_u32(escape + 2);
      #pragma unroll
      for (unsigned j = 0; j < 8; ++j)
        if (symbol == first + j) words[j] = literal;
    }
  }
}

static __device__ inline void expand_rice_eight(RiceGroup group, const unsigned short* positions,
                                                 unsigned lane, float step, float* destination,
                                                 DGrid dg, unsigned coord) {
  const unsigned first = 8 * lane;
  unsigned words[8];
  unpack_rice_eight(group, positions, lane, words);

  // Prediction changes only target labels. Their partner is always
  // an unchanged anchor. Literal words pass through dgrid_value verbatim.
  if (group.pair_bit != batch_rice_no_prediction) {
    const unsigned stride = 1u << group.pair_bit;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned word_re = words[2 * j], word_im = words[2 * j + 1];
      // A lane owns four complex labels. Toggling a higher bit never changes
      // the register within the lane, so each inverse uses just its pair.
      const unsigned peer_re = stride == 1 ? words[2 * (j ^ 1)] :
                               stride == 2 ? words[2 * (j ^ 2)] :
                                             __shfl_xor(word_re, int(stride / 4), 64);
      const unsigned peer_im = stride == 1 ? words[2 * (j ^ 1) + 1] :
                               stride == 2 ? words[2 * (j ^ 2) + 1] :
                                             __shfl_xor(word_im, int(stride / 4), 64);
      if (((4 * lane + j) & stride) && (word_re | word_im | peer_re | peer_im) < batch_escape) {
        const int ar = rice_signed(peer_re), ai = rice_signed(peer_im);
        const int offset_re = rice_predict_round(group.pair_re * ar - group.pair_im * ai);
        const int offset_im = rice_predict_round(group.pair_re * ai + group.pair_im * ar);
        words[2 * j] = dgrid_zz(rice_signed(word_re) + offset_re);
        words[2 * j + 1] = dgrid_zz(rice_signed(word_im) + offset_im);
      }
    }
  }
  float restored[8];
  #pragma unroll
  for (unsigned j = 0; j < 8; ++j)
    restored[j] = dgrid_value(words[j], step, dg, coord + first + j);
  __builtin_memcpy(destination + first, restored, sizeof(restored));
}

static __device__ inline void decode_rice_chunk(const RiceGroup* descriptors, float step,
                                                float* output, unsigned short* positions,DGrid dg,unsigned base) {
  const unsigned group_index = threadIdx.x / 64;
  const unsigned lane = threadIdx.x & 63u;
  const auto& group = descriptors[group_index];
  positions += group_index * batch_rice_group;
  // Divide the unary bits evenly. Rice validation limits the field to
  // 64..320 bytes. At most 24 bits per lane fit in one unaligned 32-bit
  // load even with a seven-bit offset. Clamp the last load to the field.
  static_assert(batch_rice_group == 512);
  const unsigned split = group.unary_bytes > 192;
  const unsigned shift = 3 + split;  // bytes * 8 / (64 or 128 lanes)
  unsigned completed = 0;
  for (unsigned pass = 0; pass <= split; ++pass) {
    const unsigned index = 64 * pass + lane;
    const unsigned first = (group.unary_bytes * index) >> shift;
    const unsigned last = (group.unary_bytes * (index + 1)) >> shift;
    const unsigned start = min(first / 8, group.unary_bytes - 4);
    const unsigned bits = rice_u32(group.unary + start) >> (first - 8 * start);
    unsigned word = bits & ((1u << (last - first)) - 1u);
    const unsigned count = __popc(word);
    const unsigned prefix = rice_wave_prefix(count, lane);
    unsigned symbol = completed + prefix - count;
    if (pass != split) completed = __shfl(prefix, 63, 64);
    while (word) {
      positions[symbol++] = first + __ffs(word) - 1;
      word &= word - 1;
    }
  }
  __syncthreads();
  auto* destination = output + group_index * batch_rice_group;
  expand_rice_eight(group, positions, lane, step, destination, dg, base + group_index * batch_rice_group);
}

template <bool Whole, class Packets>
__global__
__launch_bounds__(TPB) void decode_chunks(Packets packets, float* output, const int* offsets,
                                          int* statuses, int* reported,
                                          const RiceGroup* descriptors, int bytes, int chunks,
                                          std::size_t input_stride, std::size_t packet_stride) {
  const std::size_t packet = blockIdx.y;
  // A sibling workgroup can set a late RZE error. Poll once per workgroup
  // and broadcast the decision before any collective or packet access.
  if (__syncthreads_or(threadIdx.x == 0 && __atomic_load_n(statuses + packet, __ATOMIC_RELAXED) != 0)) return;
  // Full RZE: BIT 16 KiB, 32 scan words, masks and a 32-bit cursor.
  // Rice (8192 bytes for positions) reuses the same allocation.
  constexpr bool fast = Whole && COMPQSIM_NATIVE_WAVE64;
  constexpr int stock_bytes = CS + 32*sizeof(int) + 2048 + 256 + 32 + sizeof(int);
  static_assert(stock_bytes == 18852 && stock_bytes >= batch_rice_groups *
                batch_rice_group * sizeof(unsigned short));
  // The tail path needs a second slab for the variable-length inverse BIT.
  constexpr int work_bytes = fast ? stock_bytes : (COMPQSIM_NATIVE_WAVE64 ? 2 : 3) * CS;
  __shared__ long long work[(work_bytes + 7) / 8];
  const int chunk = blockIdx.x;
  const int base = chunk * CS;
  const int raw_size = Whole ? CS : min(CS, bytes - base);
  const auto* native = packet_at(packets, packet, packet_stride);
  const auto* sizes = reinterpret_cast<const unsigned short*>(native + 16);
  const auto* source = native + offsets[packet * chunks + chunk];
  const float eb = reinterpret_cast<const float*>(native)[2];
  const auto dg=dgrid_read(native);
  const auto entry = sizes[chunk];
  int stored = entry & batch_extent_mask;
  auto* destination =
      reinterpret_cast<byte*>(output) + destination_rank(packets, packet) * input_stride + base;
  if (entry & batch_rice_bit) {
    const auto* groups = descriptors + (packet * chunks + chunk) * batch_rice_groups;
    decode_rice_chunk(groups, 2 * eb, reinterpret_cast<float*>(destination),
                      reinterpret_cast<unsigned short*>(work),dg,base/sizeof(float));
    return;
  }

  if (stored == raw_size) {
    copy_chunk(destination, source, raw_size);
    return;
  }

  // The directory bounds the extent. Check the footer before reading any
  // masks, including for batches ending in a partial chunk.
  bool ok = (stored == 2 || stored >= 6) && rice_u16(source + stored - 2) == raw_size;
  auto* slab = reinterpret_cast<byte*>(work);
  auto* labels = slab + CS;
#if COMPQSIM_NATIVE_WAVE64
  // RZE always pads its bitmap to CS. Only full BIT planes use a swizzle.
  ok = ok && full_chunk::expand_bitmap<Whole>(source, stored, slab, reinterpret_cast<int*>(labels));
#else
  if (ok) {
    copy_chunk(labels, source, stored);
    __syncthreads();
    d_iRZE_1(stored, labels, slab, labels + CS);
  }
#endif
  // The vote publishes the slab. Elect one writer for the mapped status.
  if (__syncthreads_or(!ok)) {
    if (threadIdx.x == 0 && atomicExch(statuses + packet, 2) != 2) reported[packet] = 2;
    return;
  }

  auto* result = reinterpret_cast<float*>(destination);
#if COMPQSIM_NATIVE_WAVE64
  if constexpr (fast) {
    full_chunk::restore_full_chunk(slab, result, 2 * eb, dg, base / sizeof(float));
    return;
  }
#endif
  d_iBIT_4(raw_size, slab, labels);
  __syncthreads();
  const auto* words = reinterpret_cast<const unsigned*>(labels);
  for (unsigned j = threadIdx.x; j < raw_size / sizeof(float); j += TPB)
    result[j] = dgrid_value(words[j], 2 * eb, dg, base / sizeof(float) + j);
}

}  // namespace

void decode_resident(ResidentPackets packets, unsigned count, float* output,
                     ResidentScratch* scratch, int* reported, hipStream_t stream) {
  decode_chunks<true><<<dim3(resident_chunks, count), TPB, 0, stream>>>(
      packets, output, scratch->offsets, scratch->status, reported, scratch->descriptors,
      resident_bytes, resident_chunks, resident_bytes, std::size_t{0});
  checked(hipGetLastError());
}

void decode_batch_chunks(const unsigned char* packets, float* output,
                         const int* offsets, int* statuses, int* reported,
                         const RiceGroup* descriptors, int bytes, int chunks, std::size_t input_stride,
                         std::size_t packet_stride, unsigned count, hipStream_t stream) {
  const dim3 grid(chunks, count);
  if (bytes % CS == 0)
    decode_chunks<true><<<grid, TPB, 0, stream>>>(packets, output, offsets, statuses, reported, descriptors, bytes,
                                                chunks, input_stride, packet_stride);
  else
    decode_chunks<false><<<grid, TPB, 0, stream>>>(packets, output, offsets, statuses, reported, descriptors, bytes,
                                                 chunks, input_stride, packet_stride);
  checked(hipGetLastError());
}

}  // namespace compqsim::backend::hip::native_codec::detail
