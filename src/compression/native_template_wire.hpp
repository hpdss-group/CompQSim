#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#define COMPQSIM_TEMPLATE_HD __attribute__((host, device))
#else
#define COMPQSIM_TEMPLATE_HD
#endif

namespace compqsim::compression::template_wire {

// All fields are little-endian. The C++ structs below are values, never wire images.
// Header: magic:u32, version:u8, kind:u8, reserved:u16, amplitudes:u32, count:u32.
inline constexpr std::uint32_t kMagic = 0x50545143u;  // CQTP
inline constexpr std::uint8_t kVersion = 2;
// Factor capacity is a compile-time storage bound only; the wire term
// carries exactly log2(amplitudes) factors, derived from the header's
// amplitude count, so the b=16 packet layout is unchanged (148 bytes).
inline constexpr unsigned kFactorCount = 28;
inline constexpr std::uint32_t kMaxAmplitudes = 1u << kFactorCount;
inline constexpr std::uint32_t kMaxSparseEntries = 8;
inline constexpr std::size_t kHeaderBytes = 16;
inline constexpr std::size_t kComplexBytes = 8;
inline constexpr std::size_t kSparseEntryBytes = 4 + kComplexBytes;
inline constexpr std::size_t kConstantPacketBytes = kHeaderBytes + kComplexBytes;
// Product factors are ratios of the larger branch, so they are unit
// magnitude in exact arithmetic; FP32 rounding of the encoding division
// can push the magnitude slightly past 1. Packing and parsing share this
// bound (1 + 2^-22, comfortably above one FP32 rounding step).
inline constexpr double kFactorMagnitudeLimit = 1.0 + 0x1p-22;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

COMPQSIM_TEMPLATE_HD inline constexpr unsigned bits_of(std::uint32_t amplitudes) {
  unsigned bits = 0;
  while ((std::uint32_t{1} << bits) < amplitudes) ++bits;
  return bits;
}
COMPQSIM_TEMPLATE_HD inline constexpr std::size_t product_term_bytes(std::uint32_t amplitudes) {
  return 12 + (1 + bits_of(amplitudes)) * kComplexBytes;
}
static_assert(product_term_bytes(1u << 16) == 148);

enum class Kind : std::uint8_t { Constant = 1, Sparse = 2, Product = 3 };

struct Complex32 {
  float real, imag;
};

struct SparseEntry {
  std::uint32_t index;
  Complex32 value;
};

// An index is in the term's support when (index & support_mask) ==
// support_value. For each free bit j the factor contributes when the
// index bit differs from the pivot bit (pivot_mask bit j): the pivot
// branch carries factor 1 and the other branch carries the ratio. Bits
// in the support mask are fixed and their factors are canonical (1,+0).
struct ProductTerm {
  std::uint32_t support_mask, support_value, pivot_mask;
  Complex32 coefficient;
  Complex32 factors[kFactorCount];
};

struct PacketView {
  Kind kind;
  std::uint32_t amplitude_count, count;
  const unsigned char* body;
};

namespace detail {

COMPQSIM_TEMPLATE_HD inline bool valid_amplitude_count(std::uint32_t amplitudes) {
  return amplitudes && amplitudes <= kMaxAmplitudes && (amplitudes & (amplitudes - 1)) == 0;
}

COMPQSIM_TEMPLATE_HD inline std::uint32_t read_u32(const unsigned char* data) {
  return std::uint32_t(data[0]) | std::uint32_t(data[1]) << 8 |
         std::uint32_t(data[2]) << 16 | std::uint32_t(data[3]) << 24;
}

COMPQSIM_TEMPLATE_HD inline void write_u32(unsigned char* data, std::uint32_t word) {
  for (unsigned i = 0; i < 4; ++i) data[i] = static_cast<unsigned char>(word >> (8 * i));
}

COMPQSIM_TEMPLATE_HD inline std::uint32_t float_bits(float value) {
  std::uint32_t word;
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_memcpy(&word, &value, sizeof(word));
#else
  std::memcpy(&word, &value, sizeof(word));
#endif
  return word;
}

COMPQSIM_TEMPLATE_HD inline float float_from_bits(std::uint32_t word) {
  float value;
#if defined(__HIP_DEVICE_COMPILE__)
  __builtin_memcpy(&value, &word, sizeof(value));
#else
  std::memcpy(&value, &word, sizeof(value));
#endif
  return value;
}

COMPQSIM_TEMPLATE_HD inline bool finite_bits(std::uint32_t bits) {
  return (bits & 0x7f800000u) != 0x7f800000u;
}

COMPQSIM_TEMPLATE_HD inline bool finite_complex(Complex32 value) {
  return finite_bits(float_bits(value.real)) && finite_bits(float_bits(value.imag));
}

COMPQSIM_TEMPLATE_HD inline bool finite_complex(const unsigned char* bytes) {
  return finite_bits(read_u32(bytes)) && finite_bits(read_u32(bytes + 4));
}

COMPQSIM_TEMPLATE_HD inline bool factor_magnitude_ok(Complex32 value) {
  if (!finite_complex(value)) return false;
  const double re = value.real, im = value.imag;
  return re * re + im * im <= kFactorMagnitudeLimit * kFactorMagnitudeLimit;
}

COMPQSIM_TEMPLATE_HD inline Complex32 read_complex(const unsigned char* bytes) {
  return {float_from_bits(read_u32(bytes)), float_from_bits(read_u32(bytes + 4))};
}

COMPQSIM_TEMPLATE_HD inline void write_complex(unsigned char* bytes, Complex32 value) {
  write_u32(bytes, float_bits(value.real));
  write_u32(bytes + 4, float_bits(value.imag));
}

COMPQSIM_TEMPLATE_HD inline bool valid_masks(std::uint32_t amplitudes, std::uint32_t support_mask,
                                           std::uint32_t support_value, std::uint32_t pivot_mask) {
  return ((support_mask | pivot_mask) & ~(amplitudes - 1)) == 0 &&
         (support_mask & pivot_mask) == 0 && (support_value & ~support_mask) == 0;
}

COMPQSIM_TEMPLATE_HD inline bool canonical_unit(const unsigned char* bytes) {
  return read_u32(bytes) == 0x3f800000u && read_u32(bytes + 4) == 0;
}

COMPQSIM_TEMPLATE_HD inline void write_header(unsigned char* output, Kind kind, std::uint32_t amplitudes,
                         std::uint32_t count) {
  write_u32(output, kMagic);
  output[4] = kVersion;
  output[5] = static_cast<unsigned char>(kind);
  output[6] = output[7] = 0;
  write_u32(output + 8, amplitudes);
  write_u32(output + 12, count);
}

}  // namespace detail

COMPQSIM_TEMPLATE_HD inline constexpr std::size_t sparse_packet_bytes(std::uint32_t count) {
  return count && count <= kMaxSparseEntries ? kHeaderBytes + std::size_t(count) * kSparseEntryBytes : 0;
}

COMPQSIM_TEMPLATE_HD inline std::size_t product_packet_bytes(std::uint32_t count,
                                                           std::uint32_t amplitudes) {
  if (count != 1 || !detail::valid_amplitude_count(amplitudes)) return 0;
  return kHeaderBytes + product_term_bytes(amplitudes);
}

// Largest template packet for this geometry (pool stride): the maximum
// of the constant packet, a full 8-entry sparse packet and the single
// product term.
COMPQSIM_TEMPLATE_HD inline std::size_t max_template_packet_bytes(std::uint32_t amplitudes) {
  if (!detail::valid_amplitude_count(amplitudes)) return 0;
  const std::size_t sparse =
      sparse_packet_bytes(amplitudes < kMaxSparseEntries ? amplitudes : kMaxSparseEntries);
  const std::size_t product = product_packet_bytes(1, amplitudes);
  std::size_t largest = kConstantPacketBytes;
  if (sparse > largest) largest = sparse;
  if (product > largest) largest = product;
  return largest;
}

// Readers operate on a successfully parsed view.
COMPQSIM_TEMPLATE_HD inline Complex32 read_constant(const PacketView& packet) {
  return detail::read_complex(packet.body);
}

COMPQSIM_TEMPLATE_HD inline SparseEntry read_sparse(const PacketView& packet, std::uint32_t entry) {
  const auto* bytes = packet.body + std::size_t(entry) * kSparseEntryBytes;
  return {detail::read_u32(bytes), detail::read_complex(bytes + 4)};
}

COMPQSIM_TEMPLATE_HD inline ProductTerm read_product(const PacketView& packet) {
  const auto* bytes = packet.body;
  ProductTerm term{};
  term.support_mask = detail::read_u32(bytes);
  term.support_value = detail::read_u32(bytes + 4);
  term.pivot_mask = detail::read_u32(bytes + 8);
  term.coefficient = detail::read_complex(bytes + 12);
  const unsigned bits = bits_of(packet.amplitude_count);
  for (unsigned bit = 0; bit < bits; ++bit)
    term.factors[bit] = detail::read_complex(bytes + 20 + bit * kComplexBytes);
  return term;
}

COMPQSIM_TEMPLATE_HD inline bool parse_packet(const unsigned char* data, std::size_t length,
                                              std::uint32_t expected_amplitudes, PacketView& packet) {
  packet = {};
  if (!data || length < kHeaderBytes || detail::read_u32(data) != kMagic ||
      data[4] != kVersion || data[6] || data[7]) return false;

  const auto amplitudes = detail::read_u32(data + 8);
  const auto count = detail::read_u32(data + 12);
  if (!detail::valid_amplitude_count(amplitudes) || amplitudes != expected_amplitudes) return false;

  const PacketView view{static_cast<Kind>(data[5]), amplitudes, count, data + kHeaderBytes};
  switch (view.kind) {
    case Kind::Constant:
      if (count != 1 || length != kConstantPacketBytes || !detail::finite_complex(view.body)) return false;
      break;
    case Kind::Sparse: {
      const auto bytes = sparse_packet_bytes(count);
      if (!bytes || count > amplitudes || length != bytes) return false;
      std::uint32_t previous = 0;
      for (std::uint32_t i = 0; i < count; ++i) {
        const auto* entry = view.body + std::size_t(i) * kSparseEntryBytes;
        const auto index = detail::read_u32(entry);
        if (index >= amplitudes || (i && index <= previous) || !detail::finite_complex(entry + 4))
          return false;
        previous = index;
      }
      break;
    }
    case Kind::Product: {
      const auto bytes = product_packet_bytes(count, amplitudes);
      if (!bytes || length != bytes) return false;
      const unsigned bits = bits_of(amplitudes);
      const auto support_mask = detail::read_u32(view.body);
      if (!detail::valid_masks(amplitudes, support_mask, detail::read_u32(view.body + 4),
                               detail::read_u32(view.body + 8)) ||
          !detail::finite_complex(view.body + 12)) return false;
      for (unsigned bit = 0; bit < bits; ++bit) {
        const auto* factor = view.body + 20 + bit * kComplexBytes;
        if (support_mask & (std::uint32_t{1} << bit)) {
          if (!detail::canonical_unit(factor)) return false;
        } else if (!detail::factor_magnitude_ok(detail::read_complex(factor))) {
          return false;
        }
      }
      break;
    }
    default:
      return false;
  }
  packet = view;
  return true;
}

COMPQSIM_TEMPLATE_HD inline bool valid_packet(const unsigned char* data, std::size_t length,
                                              std::uint32_t expected_amplitudes) {
  PacketView packet;
  return parse_packet(data, length, expected_amplitudes, packet);
}

// A zero return leaves the destination untouched. The caller decides when a
// valid packet is smaller than the other eligible representations.
COMPQSIM_TEMPLATE_HD inline std::size_t pack_constant(unsigned char* output, std::size_t capacity,
                                 std::uint32_t amplitudes, Complex32 value) {
  if (!output || capacity < kConstantPacketBytes || !detail::valid_amplitude_count(amplitudes) ||
      !detail::finite_complex(value)) return 0;
  detail::write_header(output, Kind::Constant, amplitudes, 1);
  detail::write_complex(output + kHeaderBytes, value);
  return kConstantPacketBytes;
}

COMPQSIM_TEMPLATE_HD inline std::size_t pack_sparse(unsigned char* output, std::size_t capacity, std::uint32_t amplitudes,
                               const SparseEntry* entries, std::uint32_t count) {
  const auto bytes = sparse_packet_bytes(count);
  if (!output || !entries || !bytes || capacity < bytes || !detail::valid_amplitude_count(amplitudes) ||
      count > amplitudes) return 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    if (entries[i].index >= amplitudes || (i && entries[i].index <= entries[i - 1].index) ||
        !detail::finite_complex(entries[i].value)) return 0;
  }
  detail::write_header(output, Kind::Sparse, amplitudes, count);
  for (std::uint32_t i = 0; i < count; ++i) {
    auto* entry = output + kHeaderBytes + std::size_t(i) * kSparseEntryBytes;
    detail::write_u32(entry, entries[i].index);
    detail::write_complex(entry + 4, entries[i].value);
  }
  return bytes;
}

COMPQSIM_TEMPLATE_HD inline std::size_t pack_product(unsigned char* output, std::size_t capacity,
                               std::uint32_t amplitudes, const ProductTerm& term) {
  const auto bytes = product_packet_bytes(1, amplitudes);
  if (!output || !bytes || capacity < bytes || !detail::valid_amplitude_count(amplitudes)) return 0;
  if (!detail::valid_masks(amplitudes, term.support_mask, term.support_value, term.pivot_mask) ||
      !detail::finite_complex(term.coefficient)) return 0;
  const unsigned bits = bits_of(amplitudes);
  for (unsigned bit = 0; bit < bits; ++bit) {
    if (!(term.support_mask & (std::uint32_t{1} << bit)) &&
        !detail::factor_magnitude_ok(term.factors[bit])) return 0;
  }
  detail::write_header(output, Kind::Product, amplitudes, 1);
  auto* entry = output + kHeaderBytes;
  detail::write_u32(entry, term.support_mask);
  detail::write_u32(entry + 4, term.support_value);
  detail::write_u32(entry + 8, term.pivot_mask);
  detail::write_complex(entry + 12, term.coefficient);
  for (unsigned bit = 0; bit < bits; ++bit) {
    const auto factor = (term.support_mask & (std::uint32_t{1} << bit))
                            ? Complex32{1.f, 0.f}
                            : term.factors[bit];
    detail::write_complex(entry + 20 + bit * kComplexBytes, factor);
  }
  return bytes;
}

}  // namespace compqsim::compression::template_wire

#undef COMPQSIM_TEMPLATE_HD
