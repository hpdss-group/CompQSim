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
inline constexpr std::size_t kNativeSubchunkBytes = 16384;
inline constexpr std::size_t kNativeFrameHeaderBytes = 16;
inline constexpr std::uint32_t kNativeRiceMagic = 0x45434952u;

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

// Metadata and pointer/extent ownership are checked before entry. Both
// scalar and cooperative directory walks use these same predicates.
COMPQSIM_PACKET_HD inline bool native_frame_valid(const unsigned char* packet, std::size_t stored,
                                                  std::size_t raw_bytes,
                                                  std::uint32_t expected_bound_bits,
                                                  bool& rice_packet) {
  if (stored < kNativeFrameHeaderBytes) return false;
  const std::size_t chunks = (raw_bytes + kNativeSubchunkBytes - 1) / kNativeSubchunkBytes;
  const auto raw_word=native_packet_le(packet,4);
  const bool shifted=bool(raw_word>>31);
  // A dither ("shifted") header carries the raw extent in its low 28 bits
  // only; bits 28-30 are dither mode flags and bit 31 is the dither marker.
  // Whole-block Real packets reach 2^30 raw bytes (b=28), so the full extent
  // cannot fit the field: encoders store raw_bytes & 0x0fffffff and every
  // validator compares the masked field, deriving the full extent from the
  // amplitude count it already knows.
  if (stored < kNativeFrameHeaderBytes + 2 * chunks ||
      (shifted ? (raw_word & 0x0fffffffu) != (raw_bytes & 0x0fffffffu)
               : raw_word != raw_bytes) ||
      (!shifted && native_packet_le(packet + 4, 4) != 0) ||
      native_packet_le(packet + 8, 4) != expected_bound_bits) return false;
  // Legacy padding is uninterpreted unless a chunk declares the Rice layout.
  rice_packet = shifted ? bool(native_packet_le(packet + 12, 4) >> 31)
                        : native_packet_le(packet + 12, 4) == kNativeRiceMagic;
  return true;
}

COMPQSIM_PACKET_HD inline unsigned native_chunk_length(const unsigned char* packet, std::size_t i,
                                                       std::size_t maximum, bool rice_packet) {
  const auto entry = native_packet_le(packet + kNativeFrameHeaderBytes + 2 * i, 2);
  const unsigned length = unsigned(entry) & 0x7fffu;
  if (length > maximum ||
      ((entry & 0x8000u) && (!rice_packet || maximum != kNativeSubchunkBytes || length >= maximum)))
    return 0;
  return length;
}

COMPQSIM_PACKET_HD inline bool native_packet_valid(const unsigned char* packet, std::size_t stored,
                                                   std::size_t raw_bytes,
                                                   std::uint32_t expected_bound_bits) {
  bool rice_packet = false;
  if (!native_frame_valid(packet, stored, raw_bytes, expected_bound_bits, rice_packet))
    return false;
  const std::size_t chunks = (raw_bytes + kNativeSubchunkBytes - 1) / kNativeSubchunkBytes;
  std::size_t total = kNativeFrameHeaderBytes + 2 * chunks;
  for (std::size_t i = 0; i < chunks; ++i) {
    const auto left = raw_bytes - i * kNativeSubchunkBytes;
    const auto length = native_chunk_length(
        packet, i, left < kNativeSubchunkBytes ? left : kNativeSubchunkBytes, rice_packet);
    if (!length || total > stored || length > stored - total) return false;
    total += length;
  }
  return total == stored;
}
}  // namespace compqsim::compression
#undef COMPQSIM_PACKET_HD
