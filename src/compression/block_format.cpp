#include "compression/block_format.hpp"
#include "compression/native_packet.hpp"

#include <stdexcept>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include "memory/memory_manager.hpp"

namespace compqsim {
namespace compression {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}


}  // namespace

CompressedBlock::CompressedBlock(CompressedBlock&& other) noexcept
    : id(other.id), meta(std::move(other.meta)), payload(other.payload) {
  other.payload = kNullBuffer;
  other.id = 0;
}

CompressedBlock& CompressedBlock::operator=(CompressedBlock&& other) noexcept {
  if (this != &other) {
    reset();
    id = other.id;
    meta = std::move(other.meta);
    payload = other.payload;
    other.payload = kNullBuffer;
    other.id = 0;
  }
  return *this;
}

CompressedBlock::~CompressedBlock() { reset(); }

void CompressedBlock::reset() noexcept {
  if (!payload.null()) {
    memory::MemoryManager::instance().release_payload(payload);
  }
  payload = kNullBuffer;
}

bool is_lossy_codec(const std::string& codec) noexcept {
  return codec == kCodecPFPLRaw || codec == kCodecPFPLXor || codec == kCodecPcodec;
}

void validate_block_meta(const BlockMeta& meta) {
  if (meta.format_version != kFormatVersion || meta.scalar_type != ScalarType::kFp32)
    throw_invalid("unsupported block version or scalar type");
  if (!meta.amplitude_count) throw_invalid("empty amplitude block");
  const std::uint64_t raw = std::uint64_t(meta.amplitude_count) * 8;
  if (meta.codec == kCodecRaw) {
    if (meta.layout != PayloadLayout::kAoS ||
        !std::holds_alternative<RawParams>(meta.params) || meta.payload_len != raw)
      throw_invalid("invalid FP32 AoS Raw metadata");
    return;
  }
  if (meta.codec == kCodecZero) {
    if (meta.layout != PayloadLayout::kAoS || meta.payload_len ||
        !std::holds_alternative<ZeroParams>(meta.params))
      throw_invalid("invalid zero-block metadata");
    return;
  }
  if (is_lossy_codec(meta.codec) && meta.layout == PayloadLayout::kAoS) {
    const auto* p = std::get_if<InterleavedParams>(&meta.params);
    const bool pcodec = meta.codec == kCodecPcodec;
    const auto header_bytes = pcodec ? 64 + 16 * ((raw + 524287) / 524288) + 8
                                    : 16 + 2 * ((raw + 16383) / 16384);
    if (!p || !(p->error_bound > 0.0) || !std::isfinite(p->error_bound) ||
        double(float(p->error_bound)) != p->error_bound ||
        meta.payload_len < header_bytes ||
        std::uint64_t(meta.payload_len) + kInterleavedParamsBytes >= raw ||
        (pcodec && raw % 16384))
      throw_invalid("invalid interleaved PFPL block metadata");
    return;
  }
  const auto* p = std::get_if<PlanarParams>(&meta.params);
  if (!is_lossy_codec(meta.codec) || meta.layout != PayloadLayout::kPlanar || !p) throw_invalid("invalid planar block metadata");
  std::uint64_t length = 0;
  for (const auto& plane : p->planes) {
    length += plane.payload_len;
    switch (plane.kind) {
      case PlaneKind::kZero:
        if (plane.payload_len || plane.error_bound != 0) throw_invalid("invalid zero plane");
        break;
      case PlaneKind::kRaw:
        if (plane.payload_len != raw / 2 || plane.error_bound != 0)
          throw_invalid("invalid Raw plane");
        break;
      case PlaneKind::kNative:
        if ((meta.codec == kCodecPcodec && (raw / 2) % 16384) || !plane.payload_len || !(plane.error_bound > 0) || !std::isfinite(plane.error_bound) ||
            double(float(plane.error_bound)) != plane.error_bound)
          throw_invalid("invalid native plane");
        break;
      default: throw_invalid("unknown plane kind");
    }
  }
  if (length != meta.payload_len || length + kPlanarParamsBytes >= raw)
    throw_invalid("invalid planar payload length");
}

void validate_host_block_payload(const BlockMeta& meta, const std::byte* payload,
                                 std::size_t length) {
  validate_block_meta(meta);
  if (length != meta.payload_len || (length && !payload))
    throw_invalid("invalid host block payload length or pointer");
  if (!is_lossy_codec(meta.codec) || meta.layout != PayloadLayout::kAoS) return;
  const auto eb = std::get<InterleavedParams>(meta.params).error_bound;
  const bool pcodec = meta.codec == kCodecPcodec;
  std::uint64_t bound_bits = 0;
  if (pcodec) std::memcpy(&bound_bits, &eb, sizeof(eb));
  else {
    const float bound = float(eb);
    std::uint32_t fp32_bits;
    std::memcpy(&fp32_bits, &bound, sizeof(bound));
    bound_bits = fp32_bits;
  }
  if (!native_packet_valid(reinterpret_cast<const unsigned char*>(payload), length,
                           std::size_t(meta.amplitude_count) * 2 * sizeof(float), pcodec, bound_bits))
    throw_invalid("invalid native interleaved header or extent");
}

std::uint64_t max_encoded_bytes(const std::string& codec, std::uint32_t block_qubits) {
  if (block_qubits > 59) throw_invalid("block width exceeds byte-count range");
  if (codec != kCodecRaw && codec != kCodecZero && !is_lossy_codec(codec))
    throw_invalid("max_encoded_bytes: unknown codec: " + codec);
  // Persisted capacity is distinct from native scratch capacity. The adapter
  // selects whole-block Raw whenever a serialized planar block is no smaller.
  return (std::uint64_t{1} << block_qubits) * 8;
}

}  // namespace compression
}  // namespace compqsim
