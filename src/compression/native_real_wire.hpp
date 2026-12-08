#pragma once

#include "compression/native_packet.hpp"

namespace compqsim::compression::real_wire {

inline constexpr unsigned amplitudes = 1u << 16;
inline constexpr unsigned raw_bytes = amplitudes * sizeof(float);
inline constexpr unsigned minimum_bytes = 16u + 4u * (raw_bytes / 16384u);
inline constexpr unsigned gain_bytes = 4;

inline bool valid_gain_bits(std::uint32_t bits) {
  return bits >= 0x00800000u && bits < 0x7f800000u;
}

// Length raw_bytes identifies contiguous raw FP32 reals. A shorter packet is
// a normal PFPLRaw stream of the same real scalars with its own chunk lengths.
inline bool valid_payload(const unsigned char* payload, std::size_t length, std::uint32_t bound_bits) {
  if (!payload || length < minimum_bytes || length > raw_bytes ||
      bound_bits < 0x00800000u || bound_bits > 0x7effffffu)
    return false;
  if (length == raw_bytes) return true;
  const auto marker=native_packet_le(payload,4);
  const bool dither=(marker & 0x80000000u)!=0;
  if (dither ? ((marker|0x40000000u)!=(raw_bytes|0xc0000000u) ||
      native_packet_le(payload+4,4)>=2147483647u || (native_packet_le(payload+12,4)&0x7fffffffu)>=2147483647u ||
      native_packet_le(payload+8,4)!=bound_bits) : native_packet_le(payload + 8, 8)!=bound_bits) return false;
  if (length + 8u >= raw_bytes ||
      !native_packet_valid(payload, length, raw_bytes, false, bound_bits)) return false;
  for (unsigned chunk = 0; chunk < raw_bytes / 16384u; ++chunk)
    if ((native_packet_le(payload + 16u + 2u * chunk, 2)&0x7fffu) < 2u) return false;
  return true;
}

}  // namespace compqsim::compression::real_wire
