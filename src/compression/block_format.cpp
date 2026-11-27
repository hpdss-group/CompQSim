#include "compression/block_format.hpp"
#include "compression/native_packet.hpp"
#include "compression/native_lowrank_wire.hpp"
#include "compression/native_template_wire.hpp"
#include "compression/native_real_wire.hpp"

#include <stdexcept>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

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

bool is_lossy_codec(const std::string& codec) noexcept {
  if (codec == kCodecLowRank) return true;
  if (codec == kCodecPair || codec == kCodecTemplate || is_real_projection_codec(codec)) return true;
  return codec == kCodecPFPLRaw || codec == kCodecPFPLXor || codec == kCodecPcodec;
}

void validate_block_meta(const BlockMeta& meta) {
  if (meta.format_version != kFormatVersion || meta.scalar_type != ScalarType::kFp32)
    throw_invalid("unsupported block version or scalar type");
  if (!meta.amplitude_count) throw_invalid("empty amplitude block");
  const std::uint64_t raw = std::uint64_t(meta.amplitude_count) * 8;
  if (meta.codec == kCodecOrbitAlias) {
    const auto* alias = std::get_if<OrbitAliasParams>(&meta.params);
    if (!alias || meta.amplitude_count != (1u<<16) || meta.payload_len ||
        meta.layout != PayloadLayout::kAoS || alias->owner >= (1u<<12) ||
        alias->parity >= (1u<<28) || alias->local_xor >= meta.amplitude_count || alias->phase > 3)
      throw_invalid("invalid orbit alias metadata");
    return;
  }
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
  if (meta.codec == kCodecTemplate) {
    if (raw != kPairOriginalBytes || meta.layout != PayloadLayout::kAoS ||
        !std::holds_alternative<RawParams>(meta.params) ||
        meta.payload_len < template_wire::kConstantPacketBytes ||
        meta.payload_len > template_wire::phase_packet_bytes(2))
      throw_invalid("invalid b16 template metadata");
    return;
  }
  if (is_real_projection_codec(meta.codec)) {
    const auto* params = std::get_if<InterleavedParams>(&meta.params);
    const auto gain_bytes = meta.codec == kCodecRealScaled ? real_wire::gain_bytes : 0u;
    if (meta.amplitude_count != real_wire::amplitudes || meta.layout != PayloadLayout::kAoS ||
        !params || !(params->error_bound >= std::numeric_limits<float>::min()) ||
        params->error_bound > std::numeric_limits<float>::max() / 2. ||
        double(float(params->error_bound)) != params->error_bound ||
        meta.payload_len < real_wire::minimum_bytes + gain_bytes ||
        meta.payload_len > real_wire::raw_bytes + gain_bytes)
      throw_invalid("invalid b16 real-only block metadata");
    return;
  }
  if (meta.codec == kCodecPair) {
    const auto* params = std::get_if<InterleavedParams>(&meta.params);
    if (raw != kPairOriginalBytes || meta.layout != PayloadLayout::kAoS ||
        !params || !(params->error_bound > 0.) || !std::isfinite(params->error_bound) ||
        double(float(params->error_bound)) != params->error_bound ||
        meta.payload_len < kPairMinPacketBytes ||
        std::uint64_t(meta.payload_len) + kInterleavedParamsBytes >= raw)
      throw_invalid("invalid b16 AoS pair metadata");
    return;
  }
  if (meta.codec == kCodecLowRank) {
    if (meta.amplitude_count != lowrank_wire::kAmplitudes || meta.layout != PayloadLayout::kAoS ||
        !std::holds_alternative<RawParams>(meta.params) ||
        !lowrank_wire::valid_packet_length(meta.payload_len))
      throw_invalid("invalid b16 low-rank block metadata");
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
  if (meta.codec == kCodecTemplate) {
    if (!template_wire::valid_packet(reinterpret_cast<const unsigned char*>(payload), length,
                                    meta.amplitude_count))
      throw_invalid("invalid template payload");
    return;
  }
  if (is_real_projection_codec(meta.codec)) {
    if (!payload) throw_invalid("missing real projection payload");
    const auto bound = float(std::get<InterleavedParams>(meta.params).error_bound);
    std::uint32_t bits;
    std::memcpy(&bits, &bound, sizeof(bits));
    const auto* data = reinterpret_cast<const unsigned char*>(payload);
    if (meta.codec == kCodecRealScaled) {
      if (length < real_wire::gain_bytes) throw_invalid("missing real projection gain");
      length -= real_wire::gain_bytes;
      if (!real_wire::valid_gain_bits(std::uint32_t(native_packet_le(data + length, real_wire::gain_bytes))))
        throw_invalid("invalid real projection gain");
    }
    if (!real_wire::valid_payload(data, length, bits))
      throw_invalid("invalid real-only packet extent or header");
    return;
  }
  if (meta.codec == kCodecPair) {
    const auto bound = float(std::get<InterleavedParams>(meta.params).error_bound);
    std::uint32_t bits;
    std::memcpy(&bits, &bound, sizeof(bits));
    if (!pair_packet_valid(reinterpret_cast<const unsigned char*>(payload), length, bits))
      throw_invalid("invalid pair header or embedded PFPLRaw packet");
    return;
  }
  if (meta.codec == kCodecLowRank) {
    if (!lowrank_wire::valid_packet(reinterpret_cast<const unsigned char*>(payload), length,
                                    meta.amplitude_count))
      throw_invalid("invalid low-rank block header, factors or extent");
    return;
  }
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
