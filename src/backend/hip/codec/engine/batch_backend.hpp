#pragma once
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "batch_codec.hpp"

namespace compqsim::backend::hip::native_codec::detail {
inline void checked(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

inline constexpr int batch_chunk_bytes = 16384;
inline constexpr std::size_t batch_max_values = 131072;
inline constexpr unsigned batch_preview_values = 2u * 65536u;
static_assert(batch_preview_values <= batch_max_values);
inline constexpr std::size_t batch_max_packets = 32;

// Resident packets write into disjoint slots of an unpublished AoS group.
// The rank map allows interleaved zero and template slots without a scatter.
// The caller keeps all payloads and scratch alive until status is consumed.
struct ResidentPackets {
  const unsigned char* data[batch_max_packets];
  std::uint64_t ranks[batch_max_packets];
};
inline __device__ const unsigned char* packet_at(const unsigned char* base, std::size_t index,
                                                 std::size_t stride) {
  return base + index * stride;
}
inline __device__ const unsigned char* packet_at(const ResidentPackets& packets, std::size_t index,
                                                 std::size_t) {
  return packets.data[index];
}

inline __device__ std::size_t destination_rank(const unsigned char*, std::size_t index) {
  return index;
}
inline __device__ std::size_t destination_rank(const ResidentPackets& packets, std::size_t index) {
  return packets.ranks[index];
}

struct BatchPacketBounds {
  float values[batch_max_packets];
};

// The Rice packet variant retains the existing QABS words and chunk geometry.
inline constexpr unsigned batch_rice_bit = 0x8000u;
inline constexpr unsigned batch_extent_mask = 0x7fffu;
inline constexpr unsigned batch_rice_tag = 0x45434952u;
inline constexpr int batch_rice_group = 512;
inline constexpr int batch_rice_groups = batch_chunk_bytes / (4 * batch_rice_group);
inline constexpr int batch_rice_directory = 2 * batch_rice_groups;
inline constexpr int batch_rice_min = batch_rice_directory + batch_rice_groups * (1 + batch_rice_group / 8);
inline constexpr unsigned batch_escape = 1u << 23;
inline constexpr int batch_rice_size_bits = 20;
inline constexpr int batch_rice_size_mask = (1 << batch_rice_size_bits) - 1;

inline __host__ __device__ unsigned rice_u16(const unsigned char* p) {
  return unsigned(p[0]) | (unsigned(p[1]) << 8);
}
inline __host__ __device__ unsigned rice_u32(const unsigned char* p) {
  return rice_u16(p) | (rice_u16(p + 2) << 16);
}
inline __host__ __device__ void rice_put16(unsigned char* p, unsigned value) {
  p[0] = value;
  p[1] = value >> 8;
}
inline __host__ __device__ void rice_put32(unsigned char* p, unsigned value) {
  rice_put16(p, value);
  rice_put16(p + 2, value >> 16);
}

inline constexpr unsigned batch_rice_predict = 0x20u;
inline constexpr unsigned batch_rice_no_prediction = 8u;

inline __host__ __device__ int rice_sign_byte(unsigned byte) {
  return byte < 128u ? int(byte) : int(byte) - 256;
}

inline __host__ __device__ int rice_signed(unsigned zigzag) {
  return int(zigzag >> 1) ^ -int(zigzag & 1u);
}

// floor((value + 16) / 32), including negative half-step input.
inline __host__ __device__ int rice_predict_round(int value) {
  const int biased = value + 16;
  static_assert((-1 >> 5) == -1, "signed arithmetic shift required");
  return biased >> 5;
}

inline __host__ __device__ bool rice_predict_range_safe(unsigned k, unsigned unary_bytes,
                                                         int re, int im) {
  if (k > 22 || unary_bytes < batch_rice_group / 8 || unary_bytes > 5 * batch_rice_group / 8 ||
      re < -127 || re > 127 || im < -127 || im > 127) return false;
  // Exactly 512 delimiters leave at most this many zeros, including padding.
  // The existing Rice validation also caps every coded word to 23 bits.
  const unsigned count_bound = 8 * unary_bytes - batch_rice_group;
  const unsigned word_bound = (batch_escape - 1) >> k;
  const unsigned quotient = count_bound < word_bound ? count_bound : word_bound;
  const unsigned max_word = (quotient << k) | ((1u << k) - 1u);
  const unsigned max_label = (max_word + 1u) >> 1;
  const unsigned coef_l1 = (re < 0 ? -re : re) + (im < 0 ? -im : im);
  const unsigned max_prediction = (max_label * coef_l1 + 31u) / 32u;
  // Every real or imaginary restored label then stays in the native QABS range.
  return max_label + max_prediction < batch_escape / 2u;
}

struct RiceGroup {
  const unsigned char* remainder;
  const unsigned char* unary;
  const unsigned char* escapes;
  unsigned k, unary_bytes, escape_count, pair_bit;
  int pair_re, pair_im;
};

// Parse only after the outer extent check. Bounds are checked before loads.
template<bool AllowPrediction = true>
inline __host__ __device__ bool rice_group(const unsigned char* chunk, unsigned bytes,
                                           unsigned group, RiceGroup& result) {
  const auto start = rice_u16(chunk + 2 * group);
  const auto end = group + 1 == batch_rice_groups ? bytes : rice_u16(chunk + 2 * (group + 1));
  if (start < batch_rice_directory || (!group && start != batch_rice_directory) ||
      end <= start || end > bytes) return false;
  const auto tag = chunk[start];
  const unsigned k = tag & 31u;
  if (k > 22 || (tag & (AllowPrediction ? 0x40u : 0x60u))) return false;
  unsigned offset = start + 1;
  unsigned pair_bit = batch_rice_no_prediction;
  int pair_re = 0, pair_im = 0;
  if constexpr (AllowPrediction) {
    if (tag & batch_rice_predict) {
      if (end - offset < 3) return false;
      pair_bit = chunk[offset];
      pair_re = rice_sign_byte(chunk[offset + 1]);
      pair_im = rice_sign_byte(chunk[offset + 2]);
      if (pair_bit >= batch_rice_no_prediction || pair_re == -128 || pair_im == -128) return false;
      offset += 3;
    }
  }
  unsigned escapes = 0;
  if (tag & 0x80u) {
    if (end - offset < 2) return false;
    escapes = rice_u16(chunk + offset);
    if (!escapes || escapes > batch_rice_group) return false;
    offset += 2;
  }
  const auto rest = unsigned(batch_rice_group) * k / 8;
  const auto escape_bytes = 6u * escapes;
  if (rest + escape_bytes + batch_rice_group / 8 > end - offset) return false;
  const auto unary_bytes = end - offset - rest - escape_bytes;
  if (unary_bytes > 5u * batch_rice_group / 8) return false;
  if constexpr (AllowPrediction) {
    if (pair_bit != batch_rice_no_prediction && !rice_predict_range_safe(k, unary_bytes, pair_re, pair_im))
      return false;
  }
  result = {chunk + offset, chunk + offset + rest, chunk + end - escape_bytes,
            k, unary_bytes, escapes, pair_bit, pair_re, pair_im};
  return true;
}

inline __host__ __device__ unsigned rice_remainder(RiceGroup group, unsigned symbol) {
  if (group.k == 0) return 0;
  const unsigned bit = symbol * group.k;
  const unsigned start = bit / 8;
  const unsigned shift = bit % 8;
  unsigned value = 0;
  for (unsigned i = 0; 8 * i < shift + group.k; ++i)
    value |= unsigned(group.remainder[start + i]) << (8 * i);
  return (value >> shift) & ((1u << group.k) - 1u);
}

inline __device__ bool rice_group_valid(RiceGroup group) {
  unsigned count = 0;
  int previous = -1;
  // With at least one escape, its placeholder must be a canonical zero word.
  unsigned escaped = 0;
  auto lane = escaped < group.escape_count ? rice_u16(group.escapes) : batch_rice_group;
  if (escaped < group.escape_count && lane >= batch_rice_group) return false;
  for (unsigned i = 0; i < group.unary_bytes; ++i) {
    unsigned bits = group.unary[i];
    while (bits) {
      const int position = 8 * i + __ffs(bits) - 1;
      const auto quotient = unsigned(position - previous - 1);
      if (count >= batch_rice_group || quotient >= (batch_escape >> group.k)) return false;
      if (count == lane) {
        if (quotient || rice_remainder(group, count) ||
            rice_u32(group.escapes + 6 * escaped + 2) < batch_escape) return false;
        const auto last = lane;
        ++escaped;
        lane = escaped < group.escape_count ? rice_u16(group.escapes + 6 * escaped) : batch_rice_group;
        if (escaped < group.escape_count && (lane <= last || lane >= batch_rice_group)) return false;
      }
      ++count;
      previous = position;
      bits &= bits - 1;
    }
  }
  return count == batch_rice_group && escaped == group.escape_count &&
         unsigned(previous) / 8 + 1 == group.unary_bytes;
}

// The same row reduction handles signed predictor dots and unsigned lengths.
template<class Integer>
inline __device__ Integer rice_row_sum(Integer value) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && (__AMDGCN_WAVEFRONT_SIZE == 64) && \
    __has_builtin(__builtin_amdgcn_mov_dpp)
  // Pairwise swaps and half-row/full-row mirrors merge 2, 4, 8 and 16 lanes.
  value += __builtin_amdgcn_mov_dpp(value, 0xb1, 15, 15, false);
  value += __builtin_amdgcn_mov_dpp(value, 0x4e, 15, 15, false);
  value += __builtin_amdgcn_mov_dpp(value, 0x141, 15, 15, false);
  value += __builtin_amdgcn_mov_dpp(value, 0x140, 15, 15, false);
#else
  for (int d = 8; d; d >>= 1) value += __shfl_xor(value, d, 16);
#endif
  return value;
}

inline __device__ unsigned rice_wave_sum(unsigned value) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && (__AMDGCN_WAVEFRONT_SIZE == 64) && \
    __has_builtin(__builtin_amdgcn_readlane)
#if __has_builtin(__builtin_amdgcn_mov_dpp) && __has_builtin(__builtin_amdgcn_ds_swizzle)
  value = rice_row_sum(value);
  value += __builtin_amdgcn_ds_swizzle(value, 31 | (16 << 10));
#else
  for (int delta = 16; delta; delta >>= 1) value += __shfl_xor(value, delta, 64);
#endif
  // All members of a physical wave consume this same sum. Broadcast
  // the two half-wave subtotals as scalars for the width and price logic.
  return unsigned(__builtin_amdgcn_readlane(value, 0)) +
         unsigned(__builtin_amdgcn_readlane(value, 32));
#else
  for (int delta = 32; delta; delta >>= 1) value += __shfl_xor(value, delta, 64);
  return value;
#endif
}

inline __device__ unsigned rice_wave_prefix(unsigned value, unsigned lane) {
  for (int delta = 1; delta < 64; delta <<= 1) {
    const auto prior = __shfl_up(value, delta, 64);
    if (lane >= unsigned(delta)) value += prior;
  }
  return value;
}

struct RiceQuote { unsigned k, unary, bytes; };

inline __device__ RiceQuote rice_quote_labels(const unsigned (&labels)[8], unsigned sum) {
  const int center = sum ? 31 - __clz(sum) - 9 : 0;
  // S is the sum of 512 non-escape labels, each below 2^23. For the
  // three trial shifts, sum(label >> k) <= S >> k is strictly below
  // 2048, 1024, 1024 respectively, including both clamped endpoints.
  // A single wave reduction of 11 + 10 + 10 bits cannot carry across
  // fields. Keep the original preference for larger k on equal size.
  static_assert(batch_rice_group == 512 && batch_escape == (1u << 23));
  const unsigned low = max(0, center - 1);
  const unsigned mid = max(0, center);
  const unsigned high = max(0, min(22, center + 1));
  unsigned a = 0, b = 0, c = 0;
  for (const unsigned x : labels) {
    a += x >> low;
    b += x >> mid;
    c += x >> high;
  }
  const auto sums = rice_wave_sum(a | (b << 11) | (c << 21));
  const auto quote = [](unsigned k, unsigned quotient) {
    const auto unary = (batch_rice_group + quotient + 7) / 8;
    return RiceQuote{k, unary, batch_rice_group * k / 8 + unary};
  };
  auto best = quote(low, sums & 2047u);
  const auto second = quote(mid, (sums >> 11) & 1023u);
  const auto third = quote(high, sums >> 21);
  if (second.bytes <= best.bytes) best = second;
  if (third.bytes <= best.bytes) best = third;
  return best;
}

inline __device__ unsigned rice_header_bytes(unsigned escapes) {
  return 1 + (escapes ? 2 + 6 * escapes : 0);
}

template<class Plan>
inline __device__ void rice_layout(Plan& plan, unsigned& wire, unsigned& scratch) {
  plan.wire_offset = wire;
  plan.scratch_offset = scratch;
  wire += rice_header_bytes(plan.escapes) +
          batch_rice_group * plan.k / 8 + plan.unary;
  scratch += batch_rice_group * plan.k / 32 + (plan.unary + 3) / 4;
}

// Each octet OR holds one flag per bit plane. Equal adjacent bitmap
// bytes have identical flags in all eight columns, regardless of the
// fixed bit permutation inside a byte. Count changes without transposing.
__device__ inline unsigned octet_or(unsigned x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) && (__AMDGCN_WAVEFRONT_SIZE == 64) && __has_builtin(__builtin_amdgcn_mov_dpp)
  x |= __builtin_amdgcn_mov_dpp(x, 0xb1, 15, 15, false);
  x |= __builtin_amdgcn_mov_dpp(x, 0x4e, 15, 15, false);
  x |= __builtin_amdgcn_mov_dpp(x, 0x141, 15, 15, false);
#else
  for (unsigned delta = 1; delta < 8; delta <<= 1) x |= __shfl_xor(x, delta, 8);
#endif
  return x;
}

__device__ inline void stock_changes(unsigned* bitmap, unsigned* wave_bytes, unsigned word) {
  const unsigned tid = threadIdx.x;
  // The first row follows the last row of the next higher bit plane.
  // Shifting also supplies the initial zero at the top plane.
  const unsigned prior = bitmap[(tid - 8) & (blockDim.x - 1)] >> unsigned(tid < 8);
  const auto changes = octet_or(word ^ prior);
  // Each octet owns eight identical copies. Retire the reads of the
  // previous row before reusing the primary masks in place.
  __syncthreads();
  bitmap[tid] = changes;
  const unsigned total = rice_wave_sum(__popc(word) + (tid & 7 ? 0u : __popc(changes)));
  if (!(tid & 63)) wave_bytes[tid / 64] = total;
}

// At the second level there are eight rows per plane; at the last, one.
__device__ inline unsigned finish_stock(const unsigned* layer, const unsigned* wave_bytes) {
  const unsigned lane = threadIdx.x;
  const unsigned word = layer[8 * lane + (lane & 7)];
  const unsigned prior = __shfl(word, (lane - 8) & 63, 64) >> unsigned(lane < 8);
  const auto changes = octet_or(word ^ prior);
  unsigned last = changes ^ (changes >> 1);
  for (int delta = 8; delta < 64; delta <<= 1) last |= __shfl_xor(last, delta, 64);
  const unsigned subtotal = lane < 8 ? wave_bytes[lane] : 0;
  const unsigned upper = (lane & 7 ? 0u : __popc(changes)) + (lane ? 0u : __popc(last));
  const auto total = rice_wave_sum(subtotal + upper);
  return total ? min(unsigned(batch_chunk_bytes), total + 6) : 2;
}

template<bool Predict, class Plan>
inline __device__ void rice_emit_chunk(const unsigned* words, const Plan* plans, unsigned* scratch,
                                       unsigned char* packet, const unsigned* selected = nullptr) {
  const unsigned group = threadIdx.x / 64;
  const unsigned lane = threadIdx.x & 63u;
  const auto p = plans[group];
  const auto* data = words + group * batch_rice_group + 8 * lane;
  auto* packed = scratch + p.scratch_offset;
  auto* unary = packed + batch_rice_group * p.k / 32;
  const bool packed_remainders = p.k <= 15 && !p.escapes;
  const unsigned start_word = packed_remainders ? batch_rice_group * p.k / 32 : 0;
  const unsigned words_used = batch_rice_group * p.k / 32 + (p.unary + 3) / 4;
  for (unsigned j = start_word + lane; j < words_used; j += 64) packed[j] = 0;
  unsigned values[8];
  bool predicted = false;
  if constexpr (Predict) predicted = p.model_bit < batch_rice_no_prediction;
  // General encoding supplies the labels already chosen during quoting.
  // The real-only encoder reads its direct labels from the input slab.
  const auto* src = selected ? selected : data;
  for (unsigned j = 0; j < 8; ++j) values[j] = src[j];
  unsigned bits = 0, escapes = 0;
  if (!p.escapes) {
    bits = 8;
    for (unsigned j = 0; j < 8; ++j) bits += values[j] >> p.k;
  } else {
    for (unsigned j = 0; j < 8; ++j) {
      const bool escaped = values[j] >= batch_escape;
      bits += 1 + (escaped ? 0 : (values[j] >> p.k));
      escapes += escaped;
    }
  }
  auto bit = rice_wave_prefix(bits, lane) - bits;
  auto escape = p.escapes ? rice_wave_prefix(escapes, lane) - escapes : 0;
  auto* group_wire = packet + p.wire_offset;
  auto* metadata = group_wire + 1 + (predicted ? 3 : 0);
  auto* remainder = metadata + (p.escapes ? 2 : 0);
  auto* escapes_wire = remainder + batch_rice_group * p.k / 8 + p.unary;
  if (lane == 0) {
    rice_put16(packet + 2 * group, p.wire_offset);
    group_wire[0] = p.k | (p.escapes ? 0x80u : 0) | (predicted ? batch_rice_predict : 0);
    if constexpr (Predict) {
      if (predicted) {
        group_wire[1] = p.model_bit;
        group_wire[2] = static_cast<unsigned char>(p.model.re);
        group_wire[3] = static_cast<unsigned char>(p.model.im);
      }
    }
    if (p.escapes) rice_put16(metadata, p.escapes);
  }
  __syncthreads();
  if (packed_remainders) {
    // A lane owns exactly k bytes of remainders. Only the two boundary
    // unary words can overlap with a neighbour for short unary strings.
    unsigned mask = (1u << p.k) - 1;
    if (p.k <= 8) {
      unsigned lo = 0, hi = 0;
      for (int j = 3; j >= 0; --j) {
        lo = (lo << p.k) | (values[j] & mask);
        hi = (hi << p.k) | (values[4+j] & mask);
      }
      const auto rem = (static_cast<unsigned long long>(hi) << (4 * p.k)) | lo;
      auto* out = reinterpret_cast<unsigned char*>(packed) + lane * p.k;
      for (unsigned j = 0; j < p.k; ++j) out[j] = rem >> (8 * j);
    } else {
      // 9..15 bits, no escapes. Eight symbols are exactly k bytes.
      // The owner of a word is the lane whose interval contains its end.
      // Pass the preceding 0..3 bytes in registers, never read-modify-write.
      const unsigned k = p.k, s = 4 * k;
      unsigned pair[4];
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        pair[j] = (values[2*j] & mask) | ((values[2*j+1] & mask) << k);
      using U64 = unsigned long long;
      const U64 a = U64(pair[0]) | (U64(pair[1]) << (2*k));
      const U64 b = U64(pair[2]) | (U64(pair[3]) << (2*k));
      const unsigned first = lane * k;
      const unsigned off = first & 3u;
      const unsigned shift = 8 * off;
      const unsigned tail = unsigned(b >> (s - 8 * ((first+k) & 3u)));
      const auto prev = __shfl_up(tail, 1, 64);
      const U64 lo = a | (b << s), hi = b >> (64-s);
      const U64 left = (lo << shift) | (off ? prev : 0u);
      const U64 right = (hi << shift) | (off ? lo >> (64-shift) : 0ull);
      auto* dst = packed + (first >> 2);
      dst[0] = unsigned(left);
      dst[1] = unsigned(left >> 32);
      if (off + k >= 12) dst[2] = unsigned(right);
      if (off + k >= 16) dst[3] = unsigned(right >> 32);
    }
    if (bits <= 32) {
      unsigned word = 0, pos = 0;
      for (unsigned j = 0; j < 8; ++j) {
        pos += values[j] >> p.k;
        word |= 1u << pos++;
      }
      const unsigned shift = bit & 31;
      atomicOr(unary + (bit >> 5), word << shift);
      if (shift + bits > 32) atomicOr(unary + (bit >> 5) + 1, word >> (32 - shift));
    } else {
      for (unsigned j = 0; j < 8; ++j) {
        bit += values[j] >> p.k;
        atomicOr(unary + bit / 32, 1u << (bit % 32));
        ++bit;
      }
    }
  } else for (unsigned j = 0; j < 8; ++j) {
    const auto symbol = 8 * lane + j;
    auto value = values[j];
    if (value >= batch_escape) {
      rice_put16(escapes_wire + 6 * escape, symbol);
      rice_put32(escapes_wire + 6 * escape + 2, value);
      ++escape;
      value = 0;
    }
    bit += value >> p.k;
    atomicOr(unary + bit / 32, 1u << (bit % 32));
    ++bit;
    if (p.k && value) {
      value &= (1u << p.k) - 1;
      const auto start = symbol * p.k;
      atomicOr(packed + start / 32, value << (start % 32));
      if (start % 32 + p.k > 32) atomicOr(packed + start / 32 + 1, value >> (32 - start % 32));
    }
  }
  __syncthreads();
  const auto* body = reinterpret_cast<const unsigned char*>(packed);
  const unsigned bytes = batch_rice_group * p.k / 8 + p.unary;
  // The variable-length header may leave the body unaligned. Copy
  // the edges bytewise and assemble the interior as aligned words.
  const unsigned lead = -unsigned(reinterpret_cast<std::uintptr_t>(remainder)) & 3u;
  if (lane < lead) remainder[lane] = body[lane];
  const unsigned n = (bytes - lead) / 4;
  const unsigned offset = 8 * lead;
  auto* dest = reinterpret_cast<unsigned*>(remainder + lead);
  for (unsigned j = lane; j < n; j += 64) {
    const auto first = packed[j];
    const auto next = lead ? packed[j + 1] : 0u;
    dest[j] = unsigned(((static_cast<unsigned long long>(next) << 32) | first) >> offset);
  }
  const unsigned rest = 4 * n + lead + lane;
  if (rest < bytes) remainder[rest] = body[rest];
}

template <class Bound>
inline __device__ Bound batch_packet_bound(Bound uniform, std::size_t) { return uniform; }

inline __device__ float batch_packet_bound(const BatchPacketBounds& bounds, std::size_t packet) {
  return bounds.values[packet];
}

inline constexpr int resident_bytes = batch_preview_values * sizeof(float);
inline constexpr int resident_chunks = resident_bytes / batch_chunk_bytes;
struct ResidentScratch {
  RiceGroup descriptors[batch_max_packets * resident_chunks * batch_rice_groups];
  int offsets[batch_max_packets * resident_chunks];
  int status[batch_max_packets];
};
struct ResidentBatch {
  ResidentPackets packets{};
  BatchPacketBounds bounds{};
  int sizes[batch_max_packets]{};
};
void submit_resident(const ResidentBatch& batch, unsigned count, float* output,
                     ResidentScratch* scratch, int* reported, hipStream_t stream);
void decode_resident(ResidentPackets packets, unsigned count, float* output,
                     ResidentScratch* scratch, int* reported, hipStream_t stream);

void encode_batch_chunks(const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, float eb, hipStream_t stream, float* preview, int* stock_chunks,
                         int* predictor_models, bool enable_dither_grid,
                         std::uint64_t support, Reduction* partials);
void decode_batch_chunks(const unsigned char* packets, float* output,
                         const int* offsets, int* statuses, int* reported,
                         const RiceGroup* descriptors, int bytes, int chunks, std::size_t input_stride,
                         std::size_t packet_stride, unsigned count, hipStream_t stream);

}  // namespace compqsim::backend::hip::native_codec::detail
