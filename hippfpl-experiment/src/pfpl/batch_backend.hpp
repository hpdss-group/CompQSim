#pragma once
#include <hip/hip_runtime_api.h>
#include <cstddef>

namespace hippfpl::detail {

inline constexpr int batch_chunk_bytes = 16384;
inline constexpr std::size_t batch_max_values = 131072;
inline constexpr std::size_t batch_max_packets = 32;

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
  return biased >= 0 ? biased / 32 : -((31 - biased) / 32);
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
inline __host__ __device__ bool rice_group(const unsigned char* chunk, unsigned bytes,
                                           unsigned group, RiceGroup& result) {
  const auto start = rice_u16(chunk + 2 * group);
  const auto end = group + 1 == batch_rice_groups ? bytes : rice_u16(chunk + 2 * (group + 1));
  if (start < batch_rice_directory || (!group && start != batch_rice_directory) ||
      end <= start || end > bytes) return false;
  const auto tag = chunk[start];
  const unsigned k = tag & 31u;
  if (k > 22 || (tag & 0x40u)) return false;
  unsigned offset = start + 1;
  unsigned pair_bit = batch_rice_no_prediction;
  int pair_re = 0, pair_im = 0;
  if (tag & batch_rice_predict) {
    if (end - offset < 3) return false;
    pair_bit = chunk[offset];
    pair_re = rice_sign_byte(chunk[offset + 1]);
    pair_im = rice_sign_byte(chunk[offset + 2]);
    if (pair_bit >= batch_rice_no_prediction || pair_re == -128 || pair_im == -128) return false;
    offset += 3;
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
  if (pair_bit != batch_rice_no_prediction && !rice_predict_range_safe(k, unary_bytes, pair_re, pair_im))
    return false;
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

inline __device__ unsigned rice_wave_sum(unsigned value) {
  for (int delta = 32; delta; delta >>= 1) value += __shfl_xor(value, delta, 64);
  return value;
}

inline __device__ unsigned rice_wave_prefix(unsigned value, unsigned lane) {
  for (int delta = 1; delta < 64; delta <<= 1) {
    const auto prior = __shfl_up(value, delta, 64);
    if (lane >= unsigned(delta)) value += prior;
  }
  return value;
}

template <class Bound>
inline __device__ Bound batch_packet_bound(Bound uniform, std::size_t) { return uniform; }

inline __device__ float batch_packet_bound(const BatchPacketBounds& bounds, std::size_t packet) {
  return bounds.values[packet];
}

void encode_batch_chunks(bool use_xor, const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, float eb, hipStream_t stream, float* preview = nullptr, int* stock_chunks = nullptr, int* predictor_models = nullptr, bool deferred = false, void* rice_plans = nullptr);
void encode_batch_chunks(bool use_xor, const float* input, unsigned char* scratch,
                         unsigned char* packets, int bytes, int chunks,
                         std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, const BatchPacketBounds& bounds, hipStream_t stream,
                         float* preview = nullptr, int* stock_chunks = nullptr, int* predictor_models = nullptr, bool deferred = false, void* rice_plans = nullptr);
inline constexpr unsigned batch_deferred_rice_plan_bytes = 32;

void emit_deferred_direct_chunks(unsigned char* scratch, unsigned char* packets, int bytes, int chunks,
                                std::size_t input_stride, std::size_t packet_stride, unsigned count,
                                const int* sizes, const int* offsets, void* rice_plans, bool predict,
                                hipStream_t stream);
void emit_deferred_chunks(unsigned char* scratch, unsigned char* packets, int bytes, int chunks,
                          std::size_t input_stride, std::size_t packet_stride, unsigned count,
                          const int* sizes, bool predict, hipStream_t stream);
void decode_batch_chunks(bool use_xor, const unsigned char* packets, float* output,
                         const int* offsets, const int* statuses, int bytes,
                         int chunks, std::size_t input_stride, std::size_t packet_stride,
                         unsigned count, hipStream_t stream);

}  // namespace hippfpl::detail
