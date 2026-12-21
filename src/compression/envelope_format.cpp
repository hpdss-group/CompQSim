#include "compression/envelope_format.hpp"

#include <algorithm>
#include <stdexcept>

#include "compression/native_packet.hpp"
#include <string>

namespace compqsim::compression {
namespace {

[[noreturn]] void throw_registry(const std::string& what) {
  throw std::runtime_error("compqsim: wire: " + what);
}

}  // namespace

std::uint8_t representation_to_code(Representation representation) {
  switch (representation) {
    case Representation::kRaw:
    case Representation::kZero:
    case Representation::kStructural:
    case Representation::kQuantized:
    case Representation::kReal:
    case Representation::kAlias:
    case Representation::kLossyProduct:
      return static_cast<std::uint8_t>(representation);
  }
  throw_registry("unknown representation id " +
                 std::to_string(static_cast<int>(static_cast<std::uint8_t>(representation))));
}

Representation representation_from_code(std::uint8_t code) {
  switch (code) {
    case static_cast<std::uint8_t>(Representation::kRaw): return Representation::kRaw;
    case static_cast<std::uint8_t>(Representation::kZero): return Representation::kZero;
    case static_cast<std::uint8_t>(Representation::kStructural): return Representation::kStructural;
    case static_cast<std::uint8_t>(Representation::kQuantized): return Representation::kQuantized;
    case static_cast<std::uint8_t>(Representation::kReal): return Representation::kReal;
    case static_cast<std::uint8_t>(Representation::kAlias): return Representation::kAlias;
    case static_cast<std::uint8_t>(Representation::kLossyProduct): return Representation::kLossyProduct;
    default:
      throw_registry("unknown representation code " + std::to_string(static_cast<int>(code)));
  }
}

std::optional<std::uint64_t> quantized_generic_lower_bound_bytes(
    std::uint32_t amplitudes) noexcept {
  // Current generic/structure encoders cover power-of-two geometries up to
  // 2^28 amplitudes (u32 amplitude counts, 28 phase factors).
  if (!amplitudes || amplitudes > (1u << 28) ||
      (amplitudes & (amplitudes - 1)) != 0)
    return std::nullopt;
  const std::uint32_t streams = native_chunk_count(amplitudes);
  const std::uint32_t stream_amplitudes =
      std::min(amplitudes, kNativeChunkAmplitudes);
  // 16384-byte chunks per stream; each contributes a 2-byte directory entry
  // and at least 1 payload byte in any packet native_packet_valid accepts.
  const std::uint64_t chunks =
      (std::uint64_t(stream_amplitudes) * sizeof(float) * 2 + kNativeSubchunkBytes - 1) /
      kNativeSubchunkBytes;
  const std::uint64_t stream_bytes = kNativeFrameHeaderBytes + 3 * chunks;
  const std::uint64_t quantized = kEnvelopePrefixSize + kInterleavedParamsBytes +
      native_directory_bytes(amplitudes) + std::uint64_t(streams) * stream_bytes;
  const std::uint64_t raw = kEnvelopePrefixSize +
      std::uint64_t(amplitudes) * 2 * sizeof(float);
  return std::min(quantized, raw);
}

std::size_t envelope_header_size(const BlockMeta& meta) {
  switch (meta.representation) {
    case Representation::kAlias:
      return kEnvelopePrefixSize + kOrbitAliasParamsBytes;
    case Representation::kRaw:
    case Representation::kZero:
    case Representation::kStructural:
    case Representation::kLossyProduct:
      return kEnvelopePrefixSize;
    case Representation::kQuantized:
    case Representation::kReal:
      return kEnvelopePrefixSize + kInterleavedParamsBytes;
  }
  throw_registry("unknown representation");
}

}  // namespace compqsim::compression
