#include "compression/block_format.hpp"
#include "core/errors.hpp"
#include "compression/native_packet.hpp"
#include "compression/native_template_wire.hpp"
#include "compression/native_real_wire.hpp"

#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace compqsim {
namespace compression {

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

Representation representation_for_options_codec(std::string_view codec) {
  if (codec == "native") return Representation::kQuantized;
  if (codec == "raw") return Representation::kRaw;
  throw_invalid("Options::codec must be native or raw");
}

bool is_lossy_representation(const BlockMeta& meta) noexcept {
  // Structural(模板)包精确重建 FP32 值,不属有损;Real/Quantized 有损。
  return exactness(meta.representation) == Exactness::kLossy;
}

std::uint32_t retained_native_streams(const BlockMeta& meta) noexcept {
  if (meta.representation == compqsim::compression::Representation::kQuantized) return native_chunk_count(meta.amplitude_count);
  if (is_structure_representation(meta.representation)) return 1;
  return 0;
}

namespace {

bool is_power_of_two(std::uint32_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

float bound_from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint32_t bound_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

bool valid_bound(double bound) {
  return bound > 0.0 && std::isfinite(bound) &&
      double(float(bound)) == bound &&
      bound >= std::numeric_limits<float>::min() &&
      bound <= std::numeric_limits<float>::max() / 2.;
}

// Each subchunk stream is a complete native packet whose raw extent covers
// exactly 2^16 complex amplitudes (or one smaller chunk when b <= 16).
void validate_native_payload(const BlockMeta& meta, const std::byte* payload,
                             std::size_t length, double block_bound) {
  const std::uint64_t raw = std::uint64_t(meta.amplitude_count) * 8;
  const std::uint32_t chunks = native_chunk_count(meta.amplitude_count);
  const bool directory = native_has_chunk_directory(meta.amplitude_count);
  const std::size_t payload_length = static_cast<std::size_t>(length);
  const auto* data = reinterpret_cast<const unsigned char*>(payload);
  if (!directory) {
    if (!native_packet_valid(data, payload_length, std::size_t(raw),
                             bound_bits(float(block_bound))))
      throw_invalid("invalid native interleaved header or extent");
    return;
  }
  const std::size_t header = native_directory_bytes(meta.amplitude_count);
  if (payload_length < header) throw_invalid("native chunk directory is truncated");
  if (native_packet_le(data, 4) != chunks)
    throw_invalid("native chunk count disagrees with amplitude_count");
  std::vector<std::uint64_t> offsets(chunks);
  float maximum = 0.f;
  for (std::uint32_t chunk = 0; chunk < chunks; ++chunk) {
    const auto* entry = data + kNativeChunkCountBytes +
        chunk * kNativeChunkDirectoryEntryBytes;
    offsets[chunk] = native_packet_le(entry, 4);
    const float bound = bound_from_bits(
        static_cast<std::uint32_t>(native_packet_le(entry + 4, 4)));
    if (!valid_bound(double(bound)))
      throw_invalid("native chunk error bound is invalid");
    maximum = std::max(maximum, bound);
  }
  if (double(maximum) != block_bound)
    throw_invalid("native chunk bounds do not match the block representative bound");
  std::uint64_t expected = header;
  const std::size_t chunk_raw = std::uint64_t(kNativeChunkAmplitudes) * 8;
  for (std::uint32_t chunk = 0; chunk < chunks; ++chunk) {
    if (offsets[chunk] != expected || offsets[chunk] >= payload_length)
      throw_invalid("native chunk offsets are not contiguous");
    const std::uint64_t next = chunk + 1 < chunks ? offsets[chunk + 1]
                                                  : std::uint64_t(payload_length);
    if (next <= offsets[chunk])
      throw_invalid("native chunk extents are not increasing");
    const auto* entry = data + kNativeChunkCountBytes +
        chunk * kNativeChunkDirectoryEntryBytes;
    const auto bits = static_cast<std::uint32_t>(native_packet_le(entry + 4, 4));
    if (!native_packet_valid(data + offsets[chunk], std::size_t(next - offsets[chunk]),
                             chunk_raw, bits))
      throw_invalid("invalid native chunk stream header or extent");
    expected = next;
  }
  if (expected != payload_length) throw_invalid("native chunk directory does not cover payload");
}

}  // namespace

void validate_block_meta(const BlockMeta& meta) {
  // Representation is a closed enum: any out-of-range id is rejected here
  // before family/exactness helpers (whose defaults are unreachable) run.
  switch (meta.representation) {
    case Representation::kRaw:
    case Representation::kZero:
    case Representation::kStructural:
    case Representation::kQuantized:
    case Representation::kReal:
    case Representation::kAlias:
      break;
    default:
      throw_invalid("unknown block representation");
  }
  if (meta.format_version != kFormatVersion || meta.scalar_type != ScalarType::kFp32)
    throw_invalid("unsupported block version or scalar type");
  if (!meta.amplitude_count) throw_invalid("empty amplitude block");
  const std::uint64_t raw = std::uint64_t(meta.amplitude_count) * 8;
  if (meta.representation == Representation::kAlias) {
    const auto* alias = std::get_if<OrbitAliasParams>(&meta.params);
    if (!alias || !is_power_of_two(meta.amplitude_count) || meta.payload_len ||
        alias->owner >= (std::uint64_t{1} << 63) || alias->parity >= (std::uint64_t{1} << 63) ||
        alias->local_xor >= meta.amplitude_count || alias->phase > 3)
      throw_invalid("invalid orbit alias metadata");
    return;
  }
  if (meta.representation == compqsim::compression::Representation::kRaw) {
    if (!std::holds_alternative<RawParams>(meta.params) || meta.payload_len != raw)
      throw_invalid("invalid FP32 Raw metadata");
    return;
  }
  if (meta.representation == Representation::kZero) {
    if (meta.payload_len || !std::holds_alternative<ZeroParams>(meta.params))
      throw_invalid("invalid zero-block metadata");
    return;
  }
  if (meta.representation == Representation::kStructural) {
    if (!template_wire::detail::valid_amplitude_count(meta.amplitude_count) ||
        !std::holds_alternative<StructuralParams>(meta.params) ||
        meta.payload_len < template_wire::kConstantPacketBytes ||
        meta.payload_len > template_wire::phase_packet_bytes(2, meta.amplitude_count))
      throw_invalid("invalid template metadata");
    return;
  }
  if (is_real_representation(meta.representation)) {
    const auto* params = std::get_if<RealParams>(&meta.params);
    if (!real_wire::valid_amplitude_count(meta.amplitude_count) || !params ||
        !valid_bound(params->error_bound) ||
        meta.payload_len < real_wire::minimum_bytes_for(meta.amplitude_count) ||
        meta.payload_len > real_wire::raw_bytes_for(meta.amplitude_count))
      throw_invalid("invalid real-only block metadata");
    return;
  }
  const auto* params = std::get_if<InterleavedParams>(&meta.params);
  if (!is_lossy_representation(meta.representation) || !params) throw_invalid("invalid native block metadata");
  if (!is_power_of_two(meta.amplitude_count) || meta.amplitude_count > (1u << 28))
    throw_invalid("native block amplitude count is not a supported power of two");
  if (!valid_bound(params->error_bound))
    throw_invalid("invalid native error bound");
  // A persisted native packet must be strictly smaller than its Raw envelope
  // alternative; otherwise the encoder selects Raw for the whole block.
  if (!meta.payload_len ||
      std::uint64_t(meta.payload_len) + kInterleavedParamsBytes >= raw)
    throw_invalid("invalid native block payload length");
  const auto directory = native_directory_bytes(meta.amplitude_count);
  if (std::uint64_t(meta.payload_len) <= directory)
    throw_invalid("invalid native block payload length");
  const std::uint32_t chunks = native_chunk_count(meta.amplitude_count);
  const std::uint64_t chunk_raw = std::uint64_t(
      std::min<std::uint32_t>(meta.amplitude_count, kNativeChunkAmplitudes)) * 8;
  const std::uint64_t stream_frame = 16 + 2 * ((chunk_raw + 16383) / 16384);
  if (std::uint64_t(meta.payload_len) < directory + stream_frame * chunks)
    throw_invalid("invalid native block payload length");
}

void validate_host_block_payload(const BlockMeta& meta, const std::byte* payload,
                                 std::size_t length) {
  validate_block_meta(meta);
  if (length != meta.payload_len || (length && !payload))
    throw_invalid("invalid host block payload length or pointer");
  if (meta.representation == Representation::kStructural) {
    if (!template_wire::valid_packet(reinterpret_cast<const unsigned char*>(payload), length,
                                    meta.amplitude_count))
      throw_invalid("invalid template payload");
    return;
  }
  if (is_real_representation(meta.representation)) {
    const auto bound = float(std::get<RealParams>(meta.params).error_bound);
    const auto* data = reinterpret_cast<const unsigned char*>(payload);
    if (!real_wire::valid_payload(data, length, bound_bits(bound), meta.amplitude_count))
      throw_invalid("invalid real-only packet extent or header");
    return;
  }
  if (!is_lossy_representation(meta.representation)) return;
  const float bound = float(std::get<InterleavedParams>(meta.params).error_bound);
  validate_native_payload(meta, payload, length, double(bound));
}

std::uint64_t max_encoded_bytes(Representation representation, std::uint32_t block_qubits) {
  if (static_cast<std::uint8_t>(representation) > static_cast<std::uint8_t>(Representation::kAlias))
    throw_invalid("max_encoded_bytes: unknown representation");
  if (representation != Representation::kRaw && representation != Representation::kZero &&
      representation != Representation::kStructural && representation != Representation::kAlias &&
      !is_lossy_representation(representation))
    throw_invalid("max_encoded_bytes: unknown representation");
  if (block_qubits > 59) throw_invalid("block width exceeds byte-count range");
  if (representation == Representation::kAlias) return 0;  // Owner reference has no payload.
  // Persisted capacity is distinct from native scratch capacity. The adapter
  // selects whole-block Raw whenever the serialized native packet is no smaller.
  return (std::uint64_t{1} << block_qubits) * 8;
}

}  // namespace compression
}  // namespace compqsim
