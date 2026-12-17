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
inline constexpr std::uint8_t kVersion = 1;
// Factor capacity is a compile-time storage bound only; the wire term
// carries exactly log2(amplitudes) factors, derived from the header's
// amplitude count, so the b=16 packet layout is unchanged (148 bytes).
inline constexpr unsigned kFactorCount = 28;
inline constexpr std::uint32_t kMaxAmplitudes = 1u << kFactorCount;
inline constexpr std::uint32_t kMaxPhaseTerms = 2;
inline constexpr std::uint32_t kMaxSparseEntries = 8;
inline constexpr std::size_t kHeaderBytes = 16;
inline constexpr std::size_t kComplexBytes = 8;
inline constexpr std::size_t kSparseEntryBytes = 4 + kComplexBytes;
inline constexpr std::size_t kConstantPacketBytes = kHeaderBytes + kComplexBytes;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

COMPQSIM_TEMPLATE_HD inline constexpr unsigned bits_of(std::uint32_t amplitudes) {
  unsigned bits = 0;
  while ((std::uint32_t{1} << bits) < amplitudes) ++bits;
  return bits;
}
COMPQSIM_TEMPLATE_HD inline constexpr std::size_t phase_term_bytes(std::uint32_t amplitudes) {
  return 12 + (1 + bits_of(amplitudes)) * kComplexBytes;
}
static_assert(phase_term_bytes(1u << 16) == 148);

enum class Kind : std::uint8_t { Constant = 1, Sparse = 2, Phase = 3 };

struct Complex32 {
  float real, imag;
};

struct SparseEntry {
  std::uint32_t index;
  Complex32 value;
};

// An index is in the term's support when (index & support_mask) == support_value.
// The evaluator multiplies the coefficient by factors for set index bits in
// rot_mask. Inactive factors have the canonical wire representation (1,+0).
struct PhaseTerm {
  std::uint32_t support_mask, support_value, rot_mask;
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

COMPQSIM_TEMPLATE_HD inline Complex32 read_complex(const unsigned char* bytes) {
  return {float_from_bits(read_u32(bytes)), float_from_bits(read_u32(bytes + 4))};
}

COMPQSIM_TEMPLATE_HD inline void write_complex(unsigned char* bytes, Complex32 value) {
  write_u32(bytes, float_bits(value.real));
  write_u32(bytes + 4, float_bits(value.imag));
}

COMPQSIM_TEMPLATE_HD inline bool valid_masks(std::uint32_t amplitudes, std::uint32_t support_mask,
                                           std::uint32_t support_value, std::uint32_t rot_mask) {
  return ((support_mask | rot_mask) & ~(amplitudes - 1)) == 0 &&
         (support_value & ~support_mask) == 0;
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

COMPQSIM_TEMPLATE_HD constexpr std::size_t sparse_packet_bytes(std::uint32_t count) {
  return count && count <= kMaxSparseEntries ? kHeaderBytes + std::size_t(count) * kSparseEntryBytes : 0;
}

COMPQSIM_TEMPLATE_HD inline std::size_t phase_packet_bytes(std::uint32_t count,
                                                          std::uint32_t amplitudes) {
  if (!count || count > kMaxPhaseTerms || !detail::valid_amplitude_count(amplitudes))
    return 0;
  return kHeaderBytes + std::size_t(count) * phase_term_bytes(amplitudes);
}

// Readers operate on a successfully parsed view and an in-range entry index.
COMPQSIM_TEMPLATE_HD inline Complex32 read_constant(const PacketView& packet) {
  return detail::read_complex(packet.body);
}

COMPQSIM_TEMPLATE_HD inline SparseEntry read_sparse(const PacketView& packet, std::uint32_t entry) {
  const auto* bytes = packet.body + std::size_t(entry) * kSparseEntryBytes;
  return {detail::read_u32(bytes), detail::read_complex(bytes + 4)};
}

COMPQSIM_TEMPLATE_HD inline PhaseTerm read_phase(const PacketView& packet, std::uint32_t entry) {
  const auto* bytes = packet.body + std::size_t(entry) * phase_term_bytes(packet.amplitude_count);
  PhaseTerm term{};
  term.support_mask = detail::read_u32(bytes);
  term.support_value = detail::read_u32(bytes + 4);
  term.rot_mask = detail::read_u32(bytes + 8);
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
    case Kind::Phase: {
      const auto bytes = phase_packet_bytes(count, amplitudes);
      if (!bytes || length != bytes) return false;
      const unsigned bits = bits_of(amplitudes);
      for (std::uint32_t i = 0; i < count; ++i) {
        const auto* entry = view.body + std::size_t(i) * phase_term_bytes(amplitudes);
        const auto rot_mask = detail::read_u32(entry + 8);
        if (!detail::valid_masks(amplitudes, detail::read_u32(entry), detail::read_u32(entry + 4), rot_mask) ||
            !detail::finite_complex(entry + 12)) return false;
        for (unsigned bit = 0; bit < bits; ++bit) {
          const auto* factor = entry + 20 + bit * kComplexBytes;
          if (rot_mask & (std::uint32_t{1} << bit)) {
            if (!detail::finite_complex(factor)) return false;
          } else if (detail::read_u32(factor) != 0x3f800000u || detail::read_u32(factor + 4) != 0) {
            return false;
          }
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

COMPQSIM_TEMPLATE_HD inline std::size_t pack_phase(unsigned char* output, std::size_t capacity, std::uint32_t amplitudes,
                              const PhaseTerm* terms, std::uint32_t count) {
  const auto bytes = phase_packet_bytes(count, amplitudes);
  if (!output || !terms || !bytes || capacity < bytes || !detail::valid_amplitude_count(amplitudes)) return 0;
  const unsigned bits = bits_of(amplitudes);
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto& term = terms[i];
    if (!detail::valid_masks(amplitudes, term.support_mask, term.support_value, term.rot_mask) ||
        !detail::finite_complex(term.coefficient)) return 0;
    for (unsigned bit = 0; bit < bits; ++bit) {
      if ((term.rot_mask & (std::uint32_t{1} << bit)) && !detail::finite_complex(term.factors[bit]))
        return 0;
    }
  }
  detail::write_header(output, Kind::Phase, amplitudes, count);
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto& term = terms[i];
    auto* entry = output + kHeaderBytes + std::size_t(i) * phase_term_bytes(amplitudes);
    detail::write_u32(entry, term.support_mask);
    detail::write_u32(entry + 4, term.support_value);
    detail::write_u32(entry + 8, term.rot_mask);
    detail::write_complex(entry + 12, term.coefficient);
    for (unsigned bit = 0; bit < bits; ++bit) {
      const auto factor = (term.rot_mask & (std::uint32_t{1} << bit)) ? term.factors[bit] : Complex32{1.f, 0.f};
      detail::write_complex(entry + 20 + bit * kComplexBytes, factor);
    }
  }
  return bytes;
}

}  // namespace compqsim::compression::template_wire

#undef COMPQSIM_TEMPLATE_HD
