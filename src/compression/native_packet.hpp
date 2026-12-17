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
inline constexpr std::uint32_t kNativeChunkAmplitudes = 1u << 16;
inline constexpr std::size_t kNativeChunkDirectoryEntryBytes = 8;
inline constexpr std::size_t kNativeChunkCountBytes = 4;

// A block is one native stream up to 2^16 amplitudes. Larger blocks split into
// 2^16-amplitude streams behind a uint32 count + descriptor directory.
COMPQSIM_PACKET_HD inline std::uint32_t native_chunk_count(std::uint32_t amplitudes) {
  return amplitudes <= kNativeChunkAmplitudes ? 1u
      : amplitudes / kNativeChunkAmplitudes;
}
COMPQSIM_PACKET_HD inline bool native_has_chunk_directory(std::uint32_t amplitudes) {
  return amplitudes > kNativeChunkAmplitudes;
}
COMPQSIM_PACKET_HD inline std::size_t native_directory_bytes(std::uint32_t amplitudes) {
  return native_has_chunk_directory(amplitudes)
      ? kNativeChunkCountBytes +
            native_chunk_count(amplitudes) * kNativeChunkDirectoryEntryBytes
      : 0u;
}

COMPQSIM_PACKET_HD inline std::uint64_t native_packet_le(const unsigned char* data, unsigned width) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < width; ++i) value |= std::uint64_t(data[i]) << (8 * i);
  return value;
}

// Callers validate metadata and pointer/extent ownership before entry.
COMPQSIM_PACKET_HD inline bool native_packet_valid(const unsigned char* packet, std::size_t stored,
                                                   std::size_t raw_bytes,
                                                   std::uint32_t expected_bound_bits) {
  if (stored < 16u) return false;
  const std::size_t chunks = (raw_bytes + 16383) / 16384;
  const auto raw_word=native_packet_le(packet,4);
  const bool shifted=bool(raw_word>>31);
  // A dither ("shifted") header carries the raw extent in its low 28 bits
  // only; bits 28-30 are dither mode flags and bit 31 is the dither marker.
  // Whole-block Real packets reach 2^30 raw bytes (b=28), so the full extent
  // cannot fit the field: encoders store raw_bytes & 0x0fffffff and every
  // validator compares the masked field, deriving the full extent from the
  // amplitude count it already knows.
  if (stored < 16 + 2 * chunks ||
      (shifted ? (raw_word & 0x0fffffffu) != (raw_bytes & 0x0fffffffu)
               : raw_word != raw_bytes) ||
      (!shifted && native_packet_le(packet + 4, 4) != 0) ||
      native_packet_le(packet + 8, 4) != expected_bound_bits) return false;
  // Legacy padding is uninterpreted unless a chunk declares the Rice layout.
  const bool rice_packet = shifted?bool(native_packet_le(packet+12,4)>>31):native_packet_le(packet + 12, 4) == 0x45434952u;
  std::size_t total = 16 + 2 * chunks;
  for (std::size_t i = 0; i < chunks; ++i) {
    const auto entry = native_packet_le(packet + 16 + 2 * i, 2);
    const bool rice_chunk = (entry & 0x8000u) != 0;
    const auto length = entry & 0x7fffu;
    const auto left = raw_bytes - i * 16384;
    const auto maximum = left < 16384 ? left : 16384;
    if (!length || length > maximum || total > stored || length > stored - total) return false;
    if (rice_chunk && (!rice_packet || maximum != 16384 || length >= maximum)) return false;
    total += length;
  }
  return total == stored;
}
}  // namespace compqsim::compression
#undef COMPQSIM_PACKET_HD
