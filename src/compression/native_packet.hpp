// Shared native FP32 packet extent checks. No HIP headers or codec internals.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#define COMPQSIM_PACKET_HD __attribute__((host, device))
#else
#define COMPQSIM_PACKET_HD
#endif

namespace compqsim::compression {
COMPQSIM_PACKET_HD inline std::uint64_t native_packet_le(const unsigned char* data, unsigned width) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < width; ++i) value |= std::uint64_t(data[i]) << (8 * i);
  return value;
}

// expected_bound_bits is the native FP32 word for Raw/XOR, FP64 word for Pcodec.
// Callers validate metadata and pointer/extent ownership before entry.
COMPQSIM_PACKET_HD inline bool native_packet_valid(const unsigned char* packet, std::size_t stored,
                                                   std::size_t raw_bytes, bool pcodec,
                                                   std::uint64_t expected_bound_bits) {
  if (stored < (pcodec ? 64u : 16u)) return false;
  if (pcodec) {
    const std::size_t chunks = (raw_bytes / sizeof(float) + 131071) / 131072;
    if (native_packet_le(packet, 8) != 0x323350474f435042ULL ||
        native_packet_le(packet + 8, 8) != raw_bytes || native_packet_le(packet + 16, 8) != 131072 ||
        native_packet_le(packet + 24, 8) != chunks || native_packet_le(packet + 32, 8) != stored ||
        native_packet_le(packet + 40, 8) != 0 || native_packet_le(packet + 56, 8) != 512 ||
        native_packet_le(packet + 48, 8) != expected_bound_bits || stored < 64 + 16 * chunks + 8)
      return false;
    std::size_t end = 64 + 16 * chunks;
    for (std::size_t i = 0; i < chunks; ++i) {
      const auto offset = native_packet_le(packet + 64 + 16 * i, 8);
      const auto length = native_packet_le(packet + 72 + 16 * i, 8);
      if (offset != end || offset % 8 || offset > stored - 8 ||
          length < 16 || length % 8 || length > stored - 8 - offset) return false;
      end = std::size_t(offset + length);
    }
    return end == stored - 8 && native_packet_le(packet + stored - 8, 8) == 0;
  }
  const std::size_t chunks = (raw_bytes + 16383) / 16384;
  if(stored<16) return false;
  const auto raw_word=native_packet_le(packet,4);
  const bool shifted=bool(raw_word>>31);
  if (stored < 16 + 2 * chunks || (shifted?(raw_word&0x0fffffffu):raw_word) != raw_bytes ||
      (!shifted && native_packet_le(packet + 4, 4) != 0) ||
      native_packet_le(packet + 8, 4) != expected_bound_bits) return false;
  // Legacy padding is uninterpreted unless a chunk declares the Rice layout.
  const bool rice_packet = shifted?bool(native_packet_le(packet+12,4)>>31):native_packet_le(packet + 12, 4) == 0x45434952u;
  bool has_rice_chunk = false;
  std::size_t total = 16 + 2 * chunks;
  for (std::size_t i = 0; i < chunks; ++i) {
    const auto entry = native_packet_le(packet + 16 + 2 * i, 2);
    const bool rice_chunk = (entry & 0x8000u) != 0;
    const auto length = entry & 0x7fffu;
    const auto left = raw_bytes - i * 16384;
    const auto maximum = left < 16384 ? left : 16384;
    if (!length || length > maximum || total > stored || length > stored - total) return false;
    if (rice_chunk && (!rice_packet || maximum != 16384 || length >= maximum)) return false;
    has_rice_chunk |= rice_chunk;
    total += length;
  }
  return total == stored && (!has_rice_chunk || rice_packet);
}
}  // namespace compqsim::compression
#undef COMPQSIM_PACKET_HD
