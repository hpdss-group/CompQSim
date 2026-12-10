#include "batch_backend.hpp"
#include "dither_grid.hpp"
#include "raw_primitives.hpp"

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

// copy (len) bytes from global memory (source) to shared memory (destination) using separate shared memory buffer (temp)
// destination and temp must we word aligned, accesses up to CS + 3 bytes in temp
static inline __device__ void g2s(void* const __restrict__ destination, const void* const __restrict__ source, const int len, void* const __restrict__ temp)
{
  const int tid = threadIdx.x;
  const byte* const __restrict__ input = (byte*)source;
  if (len < 128) {
    byte* const __restrict__ output = (byte*)destination;
    if (tid < len) output[tid] = input[tid];
  } else {
    const int nonaligned = (int)(size_t)input;
    const int wordaligned = (nonaligned + 3) & ~3;
    const int linealigned = (nonaligned + 127) & ~127;
    const int bcnt = wordaligned - nonaligned;
    const int wcnt = (linealigned - wordaligned) / 4;
    int* const __restrict__ out_w = (int*)destination;
    if (bcnt == 0) {
      const int* const __restrict__ in_w = (int*)input;
      byte* const __restrict__ out = (byte*)destination;
      if (tid < wcnt) out_w[tid] = in_w[tid];
      for (int i = tid + wcnt; i < len / 4; i += TPB) {
        out_w[i] = in_w[i];
      }
      if (tid < (len & 3)) {
        const int i = len - 1 - tid;
        out[i] = input[i];
      }
    } else {
      const int offs = 4 - bcnt;  //(4 - bcnt) & 3;
      const int shift = offs * 8;
      const int rlen = len - bcnt;
      const int* const __restrict__ in_w = (int*)&input[bcnt];
      byte* const __restrict__ buffer = (byte*)temp;
      byte* const __restrict__ buf = (byte*)&buffer[offs];
      int* __restrict__ buf_w = (int*)&buffer[4];  //(int*)&buffer[(bcnt + 3) & 4];
      if (tid < bcnt) buf[tid] = input[tid];
      if (tid < wcnt) buf_w[tid] = in_w[tid];
      for (int i = tid + wcnt; i < rlen / 4; i += TPB) {
        buf_w[i] = in_w[i];
      }
      if (tid < (rlen & 3)) {
        const int i = len - 1 - tid;
        buf[i] = input[i];
      }
      __syncthreads();
      buf_w = (int*)buffer;
      for (int i = tid; i < (len + 3) / 4; i += TPB) {
        out_w[i] = __funnelshift_r(buf_w[i], buf_w[i + 1], shift);
      }
    }
  }
}

template<class StoreLabel, class StoreLiteral>
static __device__ __forceinline__ void unpack_rice_eight(RiceGroup group, const unsigned short* positions,
                                                         unsigned lane, StoreLabel store_label,
                                                         StoreLiteral store_literal) {
  const unsigned first = 8 * lane;
  int previous = first ? int(positions[first - 1]) : -1;
  const auto* remainder = group.remainder + lane * group.k;
  const unsigned mask = (1u << group.k) - 1;
  for (unsigned j = 0; j < 8; ++j) {
    const int position = positions[first + j];
    const auto quotient = unsigned(position - previous - 1);
    const auto bit = j * group.k;
    // The validated unary field follows the remainder field. An unaligned
    // four-byte load at the last label can read at most three bytes from it.
    const unsigned rest = group.k ? (rice_u32(remainder + bit / 8) >> (bit % 8)) & mask : 0;
    store_label(j, (quotient << group.k) | rest);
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
      store_literal(symbol - first, rice_u32(escape + 2));
    }
  }
}

static __device__ inline void expand_rice_eight(RiceGroup group, const unsigned short* positions,
                                                 unsigned lane, float step, float* destination,DGrid dg,unsigned coord) {
  const unsigned first = 8 * lane;
  float restored[8];
  unpack_rice_eight(group, positions, lane,
      [&](unsigned j, unsigned word) { restored[j] = dgrid_value(word, step, dg, coord + first + j); },
      [&](unsigned j, unsigned word) { restored[j] = __uint_as_float(word); });
  __builtin_memcpy(destination + first, restored, sizeof(restored));
}

static __device__ inline void expand_predict_rice_eight(RiceGroup group,
                                                        const unsigned short* positions,
                                                        unsigned lane, float step, float* destination,DGrid dg,unsigned coord) {
  const unsigned first = 8 * lane;
  unsigned words[8];
  const auto store_word = [&](unsigned j, unsigned word) { words[j] = word; };
  unpack_rice_eight(group, positions, lane, store_word, store_word);

  const unsigned stride = 1u << group.pair_bit;
  float restored[8];
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned word_re = words[2 * j], word_im = words[2 * j + 1];
    // A lane owns four complex labels. Toggling a higher bit never changes
    // the register within the lane, so each inverse uses just its pair.
    const unsigned peer_re = stride < 4 ? words[2 * (j ^ stride)]
                                        : __shfl_xor(word_re, int(stride / 4), 64);
    const unsigned peer_im = stride < 4 ? words[2 * (j ^ stride) + 1]
                                        : __shfl_xor(word_im, int(stride / 4), 64);
    int offset_re = 0, offset_im = 0;
    if (((4 * lane + j) & stride) && (word_re | word_im | peer_re | peer_im) < batch_escape) {
      const int ar = rice_signed(peer_re), ai = rice_signed(peer_im);
      offset_re = rice_predict_round(group.pair_re * ar - group.pair_im * ai);
      offset_im = rice_predict_round(group.pair_re * ai + group.pair_im * ar);
    }
    restored[2 * j] = word_re < batch_escape ? dgrid_value(dgrid_zz(rice_signed(word_re) + offset_re),step,dg,coord+first+2 * j)
                                              : __uint_as_float(word_re);
    restored[2 * j + 1] = word_im < batch_escape ? dgrid_value(dgrid_zz(rice_signed(word_im) + offset_im),step,dg,coord+first+2 * j + 1)
                                                  : __uint_as_float(word_im);
  }
  __builtin_memcpy(destination + first, restored, sizeof(restored));
}

static __device__ inline void decode_rice_chunk(const byte* packet, unsigned extent, float step,
                                                float* output, unsigned short* positions,DGrid dg,unsigned base) {
  const unsigned group_index = threadIdx.x / 64;
  const unsigned lane = threadIdx.x & 63u;
  RiceGroup group{};
  if (!rice_group(packet, extent, group_index, group)) return;
  positions += group_index * batch_rice_group;
  unsigned completed = 0;
  for (unsigned wave_byte = 0; wave_byte < group.unary_bytes; wave_byte += 64 * 4) {
    const auto start = wave_byte + lane * 4;
    unsigned word = 0;
    if (start + 4 <= group.unary_bytes) word = rice_u32(group.unary + start);
    else {
      for (unsigned i = 0; i < 4 && start + i < group.unary_bytes; ++i)
        word |= unsigned(group.unary[start + i]) << (8 * i);
    }
    const unsigned count = __popc(word);
    const auto prefix = rice_wave_prefix(count, lane);
    unsigned symbol = completed + prefix - count;
    completed += __shfl(prefix, 63, 64);
    while (word) {
      positions[symbol++] = 8 * start + __ffs(word) - 1;
      word &= word - 1;
    }
  }
  __syncthreads();
  auto* destination = output + group_index * batch_rice_group;
  if (group.pair_bit == batch_rice_no_prediction) expand_rice_eight(group, positions, lane, step, destination,dg,base+group_index*batch_rice_group);
  else expand_predict_rice_eight(group, positions, lane, step, destination,dg,base+group_index*batch_rice_group);
}

__global__ __launch_bounds__(TPB) void decode_chunks(
    const unsigned char* packets, float* output, const int* offsets, const int* statuses,
    int bytes, int chunks, std::size_t input_stride, std::size_t packet_stride) {
  const std::size_t packet = blockIdx.y;
  if (statuses[packet]) return;
  __shared__ long long work[3 * (CS / sizeof(long long))];
  const int chunk = blockIdx.x;
  const int base = chunk * CS;
  const int raw_size = min(CS, bytes - base);
  const auto* native = packets + packet * packet_stride;
  const auto* sizes = reinterpret_cast<const unsigned short*>(native + 16);
  const auto* source = native + offsets[packet * chunks + chunk];
  const float eb = reinterpret_cast<const float*>(native)[2];
  const auto dg=dgrid_read(native);
  const auto entry = sizes[chunk];
  int stored = entry & batch_extent_mask;
  if (entry & batch_rice_bit) {
    auto* destination = reinterpret_cast<byte*>(output) + packet * input_stride + base;
    decode_rice_chunk(source, stored, 2 * eb, reinterpret_cast<float*>(destination),
                      reinterpret_cast<unsigned short*>(work),dg,base/sizeof(float));
    return;
  }

  byte* in = reinterpret_cast<byte*>(work);
  byte* out = in + CS;
  byte* const temp = out + CS;
  g2s(in, source, stored, out);
  byte* swap = in; in = out; out = swap;
  __syncthreads();
  if (stored < raw_size) {
    swap = in; in = out; out = swap;
    d_iRZE_1(stored, in, out, temp);
    __syncthreads();
    swap = in; in = out; out = swap;
    d_iBIT_4(stored, in, out, temp);
    __syncthreads();
    swap = in; in = out; out = swap;
    if(dg.on){
      for(unsigned j=threadIdx.x;j<raw_size/sizeof(float);j+=blockDim.x)
        reinterpret_cast<float*>(out)[j]=dgrid_value(reinterpret_cast<const unsigned*>(in)[j],2*eb,dg,base/sizeof(float)+j);
    } else d_iQABS_4(stored, in, out, eb);
    __syncthreads();
  }

  auto* destination = reinterpret_cast<byte*>(output) + packet * input_stride + base;
  const auto* out_words = reinterpret_cast<const unsigned long long*>(out);
  auto* destination_words = reinterpret_cast<unsigned long long*>(destination);
  for (int i = threadIdx.x; i < raw_size / 8; i += TPB)
    destination_words[i] = out_words[i];
  const int tail = raw_size & 7;
  if (int(threadIdx.x) < tail)
    destination[raw_size - tail + threadIdx.x] = out[raw_size - tail + threadIdx.x];
  return;
}

}  // namespace

void decode_batch_chunks(const unsigned char* packets, float* output,
                         const int* offsets, const int* statuses, int bytes,
                         int chunks, std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, hipStream_t stream) {
  const dim3 grid(chunks, count);
  decode_chunks<<<grid, TPB, 0, stream>>>(packets, output, offsets, statuses, bytes,
                                         chunks, input_stride, packet_stride);
  checked(hipGetLastError());
}

}  // namespace compqsim::backend::hip::native_codec::detail
