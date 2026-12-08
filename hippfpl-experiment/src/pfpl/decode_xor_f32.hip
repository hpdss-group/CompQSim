#define HIPPFPL_LIBRARY_CODEC 2
#include "../f32_abs_decomp_gpu.hip"
#include "backend.hpp"
#include "batch_backend.hpp"
#include <hippfpl/dither_grid.hpp>

namespace hippfpl::detail {
void decode_xor(const void* packet, float* output, int* decoded, int blocks) {
  d_reset<<<1, 1>>>();
  checked(hipGetLastError());
  d_decode<<<blocks, TPB>>>(static_cast<const byte*>(packet),
      reinterpret_cast<byte*>(output), decoded);
  checked(hipGetLastError());
}
}  // namespace hippfpl::detail

namespace hippfpl::detail {
namespace {

static_assert(CS == batch_chunk_bytes);

static __device__ inline void expand_rice_eight(RiceGroup group, const unsigned short* positions,
                                                unsigned lane, float step, float* destination,DGrid dg,unsigned coord) {
  const unsigned first = 8 * lane;
  int previous = first ? int(positions[first - 1]) : -1;
  const auto* remainder = group.remainder + lane * group.k;
  const unsigned mask = (1u << group.k) - 1;
  float restored[8];
  for (unsigned j = 0; j < 8; ++j) {
    const int position = positions[first + j];
    const auto quotient = unsigned(position - previous - 1);
    const auto bit = j * group.k;
    // The validated unary field follows the remainder field. An unaligned
    // four-byte load at the last label can read at most three bytes from it.
    const unsigned rest = group.k ? (rice_u32(remainder + bit / 8) >> (bit % 8)) & mask : 0;
    const unsigned value = (quotient << group.k) | rest;
    const int bin = int(value >> 1) ^ -int(value & 1u);
    restored[j] = dgrid_value(value,step,dg,coord+first+j);
    previous = position;
  }

  // The prevalidated table is sorted and unique. Merge escapes into this
  // lane's eight outputs so no second write or inter-lane barrier is needed.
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
      restored[symbol - first] = __uint_as_float(rice_u32(escape + 2));
    }
  }
  __builtin_memcpy(destination + first, restored, sizeof(restored));
}

static __device__ inline void expand_predict_rice_eight(RiceGroup group,
                                                        const unsigned short* positions,
                                                        unsigned lane, float step, float* destination,DGrid dg,unsigned coord) {
  const unsigned first = 8 * lane;
  int previous = first ? int(positions[first - 1]) : -1;
  const auto* remainder = group.remainder + lane * group.k;
  const unsigned mask = (1u << group.k) - 1;
  unsigned words[8];
  for (unsigned j = 0; j < 8; ++j) {
    const int position = positions[first + j];
    const auto quotient = unsigned(position - previous - 1);
    const auto bit = j * group.k;
    const unsigned rest = group.k ? (rice_u32(remainder + bit / 8) >> (bit % 8)) & mask : 0;
    words[j] = (quotient << group.k) | rest;
    previous = position;
  }

  // Merge escaped floats first so the partner can see them before predicting.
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
      words[symbol - first] = rice_u32(escape + 2);
    }
  }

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

template <bool Xor>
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
  if constexpr (!Xor) {
    if (entry & batch_rice_bit) {
      auto* destination = reinterpret_cast<byte*>(output) + packet * input_stride + base;
      decode_rice_chunk(source, stored, 2 * eb, reinterpret_cast<float*>(destination),
                        reinterpret_cast<unsigned short*>(work),dg,base/sizeof(float));
      return;
    }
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
    if constexpr (Xor) {
      swap = in; in = out; out = swap;
      d_iXOR_4(stored, in, out, temp);
      __syncthreads();
    }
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

void decode_batch_chunks(bool use_xor, const unsigned char* packets, float* output,
                         const int* offsets, const int* statuses, int bytes,
                         int chunks, std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, hipStream_t stream) {
  const dim3 grid(chunks, count);
  if (use_xor)
    decode_chunks<true><<<grid, TPB, 0, stream>>>(packets, output, offsets, statuses, bytes,
                                                chunks, input_stride, packet_stride);
  else
    decode_chunks<false><<<grid, TPB, 0, stream>>>(packets, output, offsets, statuses, bytes,
                                                 chunks, input_stride, packet_stride);
  checked(hipGetLastError());
}

}  // namespace hippfpl::detail
