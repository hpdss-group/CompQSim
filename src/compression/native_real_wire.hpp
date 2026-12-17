#pragma once

#include <cstddef>
#include <cstdint>

#include "compression/native_packet.hpp"

namespace compqsim::compression::real_wire {

// Real packets carry one FP32 scalar per complex amplitude in 4096-scalar
// (16 KiB) subchunks behind a 16-byte header plus a 2-byte directory entry
// per subchunk. All sizes derive from the actual amplitude count; the
// b=16 layout (16 subchunks, 48-byte header) is unchanged.
inline constexpr std::uint32_t kChunkScalars = 4096;
inline constexpr std::uint32_t kChunkBytes = kChunkScalars * sizeof(float);
inline constexpr std::uint32_t kMaxAmplitudes = 1u << 28;
inline constexpr std::uint32_t kMinAmplitudes = kChunkScalars;

inline bool valid_amplitude_count(std::uint32_t amplitudes) {
  return amplitudes >= kMinAmplitudes && amplitudes <= kMaxAmplitudes &&
         (amplitudes & (amplitudes - 1)) == 0;
}
inline constexpr std::uint32_t chunks_for(std::uint32_t amplitudes) {
  return amplitudes / kChunkScalars;
}
inline constexpr std::uint32_t raw_bytes_for(std::uint32_t amplitudes) {
  return amplitudes * sizeof(float);
}
inline constexpr std::uint32_t header_bytes_for(std::uint32_t amplitudes) {
  return 16u + 2u * chunks_for(amplitudes);
}
inline constexpr std::uint32_t minimum_bytes_for(std::uint32_t amplitudes) {
  return 16u + 4u * chunks_for(amplitudes);
}

// Length raw_bytes identifies contiguous raw FP32 reals. A shorter packet is
// a native stream of the same real scalars with its own chunk lengths.
inline bool valid_payload(const unsigned char* payload, std::size_t length,
                          std::uint32_t bound_bits, std::uint32_t amplitudes) {
  if (!valid_amplitude_count(amplitudes)) return false;
  const std::uint32_t raw_bytes = raw_bytes_for(amplitudes);
  if (!payload || length < minimum_bytes_for(amplitudes) || length > raw_bytes ||
      bound_bits < 0x00800000u || bound_bits > 0x7effffffu)
    return false;
  if (length == raw_bytes) return true;
  const auto marker = native_packet_le(payload, 4);
  const bool dither = (marker & 0x80000000u) != 0;
  // The dither marker stores the raw extent masked to its low 28 bits (see
  // native_packet_valid); bit 30 is the mixed-mode flag, whose state the
  // decoder re-reads from the header, so it is not part of the comparison.
  if (dither ? ((marker & 0x0fffffffu) != (raw_bytes & 0x0fffffffu) ||
      native_packet_le(payload + 4, 4) >= 2147483647u || (native_packet_le(payload + 12, 4) & 0x7fffffffu) >= 2147483647u ||
      native_packet_le(payload + 8, 4) != bound_bits) : native_packet_le(payload + 8, 8) != bound_bits) return false;
  if (length + 8u >= raw_bytes ||
      !native_packet_valid(payload, length, raw_bytes, bound_bits)) return false;
  for (std::uint32_t chunk = 0; chunk < chunks_for(amplitudes); ++chunk)
    if ((native_packet_le(payload + 16u + 2u * chunk, 2) & 0x7fffu) < 2u) return false;
  return true;
}

}  // namespace compqsim::compression::real_wire
