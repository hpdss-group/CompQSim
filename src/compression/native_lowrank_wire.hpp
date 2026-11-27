#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#define COMPQSIM_LOWRANK_HD __attribute__((host, device))
#else
#define COMPQSIM_LOWRANK_HD
#endif

namespace compqsim::compression::lowrank_wire {

// Fixed b16 block, i = row * 256 + column. The stored basis is already
// oriented for coefficient[row][k] * basis[k][column] without conjugation.
// Header: magic:u32, version/kind/rank/reserved:u8, n:u32, rows/cols:u16,
// gain:f32, body_bytes:u32, reserved:u64. All fields are little-endian.
// Body: basis[rank][256], then coefficients[256][rank].
inline constexpr std::uint32_t kMagic = 0x314b524cu;  // LRK1
inline constexpr std::uint8_t kVersion = 1;
inline constexpr unsigned kSide = 256;
inline constexpr unsigned kAmplitudes = kSide * kSide;
inline constexpr unsigned kMaxRank = 8;
inline constexpr std::size_t kHeaderBytes = 32;
inline constexpr std::size_t kRealRankBytes = 2 * kSide * sizeof(float);
inline constexpr std::size_t kComplexRankBytes = 2 * kRealRankBytes;
inline constexpr std::size_t kMinPacketBytes = kHeaderBytes + kRealRankBytes;
inline constexpr std::size_t kMaxPacketBytes = kHeaderBytes + kMaxRank * kComplexRankBytes;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

enum class Kind : std::uint8_t { Real = 1, Complex = 2 };

struct Header {
  Kind kind{};
  unsigned rank = 0;
  float gain = 1.f;
};

namespace detail {

COMPQSIM_LOWRANK_HD inline std::uint32_t read_u32(const unsigned char* data) {
  return std::uint32_t(data[0]) | (std::uint32_t(data[1]) << 8) |
         (std::uint32_t(data[2]) << 16) | (std::uint32_t(data[3]) << 24);
}

COMPQSIM_LOWRANK_HD inline void write_u32(unsigned char* data, std::uint32_t word) {
  for (unsigned i = 0; i < 4; ++i) {
    data[i] = static_cast<unsigned char>(word >> (8 * i));
  }
}

COMPQSIM_LOWRANK_HD inline std::uint32_t to_bits(float value) {
  std::uint32_t bits;
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_memcpy(&bits, &value, sizeof(bits));
#else
  std::memcpy(&bits, &value, sizeof(bits));
#endif
  return bits;
}

COMPQSIM_LOWRANK_HD inline float from_bits(std::uint32_t bits) {
  float value;
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_memcpy(&value, &bits, sizeof(value));
#else
  std::memcpy(&value, &bits, sizeof(value));
#endif
  return value;
}

COMPQSIM_LOWRANK_HD inline bool positive_finite(std::uint32_t bits) {
  return bits && bits < 0x7f800000u;
}

COMPQSIM_LOWRANK_HD inline bool max_magnitude(const unsigned char* first, const unsigned char* end,
                                             double& max) {
  std::uint32_t max_bits = 0;
  for (auto* p = first; p != end; p += sizeof(float)) {
    const auto magnitude = read_u32(p) & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) {
      return false;
    }
    if (magnitude > max_bits) {
      max_bits = magnitude;
    }
  }
  max = from_bits(max_bits);
  return true;
}

}  // namespace detail

COMPQSIM_LOWRANK_HD constexpr std::size_t entry_bytes(Kind kind) {
  return kind == Kind::Real ? sizeof(float) : kind == Kind::Complex ? 2 * sizeof(float) : 0;
}

COMPQSIM_LOWRANK_HD constexpr std::size_t packet_bytes(Kind kind, unsigned rank) {
  const auto entry = entry_bytes(kind);
  return entry && rank && rank <= kMaxRank ? kHeaderBytes + 2 * kSide * rank * entry : 0;
}

COMPQSIM_LOWRANK_HD constexpr bool valid_packet_length(std::size_t length) {
  if (length < kMinPacketBytes || length > kMaxPacketBytes) {
    return false;
  }
  const auto body = length - kHeaderBytes;
  return (body % kRealRankBytes == 0 && body <= kMaxRank * kRealRankBytes) ||
         body % kComplexRankBytes == 0;
}

COMPQSIM_LOWRANK_HD constexpr std::size_t basis_offset(Kind kind, unsigned component, unsigned column) {
  return kHeaderBytes + (std::size_t(component) * kSide + column) * entry_bytes(kind);
}

COMPQSIM_LOWRANK_HD constexpr std::size_t coefficient_offset(Kind kind, unsigned rank,
                                                          unsigned row, unsigned component) {
  return basis_offset(kind, rank, 0) + (std::size_t(row) * rank + component) * entry_bytes(kind);
}

COMPQSIM_LOWRANK_HD inline float load_f32(const unsigned char* data) {
  return detail::from_bits(detail::read_u32(data));
}

COMPQSIM_LOWRANK_HD inline void store_f32(unsigned char* data, float value) {
  detail::write_u32(data, detail::to_bits(value));
}

COMPQSIM_LOWRANK_HD inline bool write_header(unsigned char* output, std::size_t capacity,
                                            Kind kind, unsigned rank, float gain) {
  const auto length = packet_bytes(kind, rank);
  const auto gain_bits = detail::to_bits(gain);
  if (!output || !length || capacity < length || !detail::positive_finite(gain_bits)) {
    return false;
  }
  detail::write_u32(output, kMagic);
  output[4] = kVersion;
  output[5] = static_cast<unsigned char>(kind);
  output[6] = static_cast<unsigned char>(rank);
  output[7] = 0;
  detail::write_u32(output + 8, kAmplitudes);
  detail::write_u32(output + 12, kSide | (kSide << 16));
  detail::write_u32(output + 16, gain_bits);
  detail::write_u32(output + 20, static_cast<std::uint32_t>(length - kHeaderBytes));
  detail::write_u32(output + 24, 0);
  detail::write_u32(output + 28, 0);
  return true;
}

COMPQSIM_LOWRANK_HD inline bool read_header(const unsigned char* data, std::size_t length, Header& header) {
  if (!data || !valid_packet_length(length)) {
    return false;
  }
  const auto kind = static_cast<Kind>(data[5]);
  const unsigned rank = data[6];
  const auto gain = detail::read_u32(data + 16);
  if (detail::read_u32(data) != kMagic || data[4] != kVersion || data[7] ||
      detail::read_u32(data + 8) != kAmplitudes ||
      detail::read_u32(data + 12) != (kSide | (kSide << 16)) ||
      !detail::positive_finite(gain) || packet_bytes(kind, rank) != length ||
      detail::read_u32(data + 20) != length - kHeaderBytes ||
      detail::read_u32(data + 24) || detail::read_u32(data + 28)) {
    return false;
  }
  header = {kind, rank, detail::from_bits(gain)};
  return true;
}

// Native decode can trust the locally generated factors. Serialized host
// ingress scans factor words once and rejects packets that could overflow
// FP32 products or reconstruction even though their factor words are finite.
COMPQSIM_LOWRANK_HD inline bool valid_packet(const unsigned char* data, std::size_t length,
                                             std::size_t expected_amplitudes = kAmplitudes) {
  Header header;
  if (expected_amplitudes != kAmplitudes || !read_header(data, length, header)) {
    return false;
  }
  const auto* coefficients = data + basis_offset(header.kind, header.rank, 0);
  double basis_max = 0., coefficient_max = 0.;
  if (!detail::max_magnitude(data + kHeaderBytes, coefficients, basis_max) ||
      !detail::max_magnitude(coefficients, data + length, coefficient_max)) {
    return false;
  }
  const double per_component = basis_max * coefficient_max * header.rank *
      (header.kind == Kind::Complex ? 2. : 1.);
  // Reserve a few FP32 ulps for the fixed rank accumulation and gain.
  constexpr double limit = double(std::numeric_limits<float>::max()) *
      (1. - 64. * double(std::numeric_limits<float>::epsilon()));
  return per_component <= limit && per_component * header.gain <= limit;
}

}  // namespace compqsim::compression::lowrank_wire

#undef COMPQSIM_LOWRANK_HD
