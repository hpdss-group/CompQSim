#include "compression/block_format.hpp"

#include <algorithm>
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

std::uint64_t load_le(const std::byte* data, unsigned width) {
  std::uint64_t value = 0;
  for (unsigned i = 0; i < width; ++i)
    value |= std::uint64_t(std::to_integer<unsigned>(data[i])) << (8 * i);
  return value;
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
  return codec == kCodecHipSZ || codec == kCodecPFPL || codec == kCodecPFPLRaw ||
         codec == kCodecPFPLXor || codec == kCodecPcodec;
}

CodecParams make_requested_params(const std::string& codec, double abs_error_bound) {
  if (codec == kCodecRaw) return RawParams{};
  if (!is_lossy_codec(codec)) throw_invalid("unknown codec: " + codec);
  if (!(abs_error_bound >= 0.0) || !std::isfinite(abs_error_bound)) {
    throw_invalid("invalid compression bound");
  }
  PlanarParams params;
  params.codec = codec;
  for (auto& plane : params.planes) plane.error_bound = abs_error_bound;
  return params;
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
  if (meta.codec == kCodecHipSZ && meta.layout == PayloadLayout::kAoS) {
    const auto* p = std::get_if<HipSZParams>(&meta.params);
    const auto header_bytes = ((std::uint64_t(meta.amplitude_count) * 2 + 32767) / 32768) * 1024;
    if (!p || p->mode != 0 || p->component_layout != 0 ||
        !(p->error_bound > 0.0) || !std::isfinite(p->error_bound) ||
        double(float(p->error_bound)) != p->error_bound ||
        meta.payload_len < header_bytes || meta.payload_len >= raw)
      throw_invalid("invalid interleaved hipSZ block metadata");
    return;
  }
  if (is_lossy_codec(meta.codec) && meta.layout == PayloadLayout::kAoS) {
    const auto* p = std::get_if<InterleavedParams>(&meta.params);
    const bool pcodec = meta.codec == kCodecPcodec;
    const auto header_bytes = pcodec
        ? 64 + 16 * ((std::uint64_t(meta.amplitude_count) * 2 + 131071) / 131072) + 8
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
  if (!is_lossy_codec(meta.codec) || meta.layout != PayloadLayout::kPlanar || !p ||
      p->codec != meta.codec) throw_invalid("invalid planar block metadata");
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
        if (!plane.payload_len || !(plane.error_bound > 0) || !std::isfinite(plane.error_bound) ||
            double(float(plane.error_bound)) != plane.error_bound)
          throw_invalid("invalid native plane");
        if (meta.codec == kCodecPcodec && (raw / 2) % 16384)
          throw_invalid("unaligned Pcodec plane geometry");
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
  const std::uint64_t scalars = std::uint64_t(meta.amplitude_count) * 2;
  if (meta.codec != kCodecHipSZ) {
    const auto eb = std::get<InterleavedParams>(meta.params).error_bound;
    const std::uint64_t raw = scalars * sizeof(float);
    if (meta.codec != kCodecPcodec) {
      const auto chunks = (raw + 16383) / 16384;
      const auto bound_bits = std::uint32_t(load_le(payload + 8, 4));
      float bound = 0.0f;
      std::memcpy(&bound, &bound_bits, sizeof(bound));
      const auto header = load_le(payload, 8);
      const auto version = std::uint32_t(header >> 32);
      bool format_valid = version == 0 && load_le(payload + 12, 4) == 0;
      const bool selective = version == kPfplFp32SelectiveGridPacketMagic;
      if (version == kPfplFp32GridPacketMagic || selective) {
        const auto grid_bits = std::uint32_t(load_le(payload + 12, 4));
        float grid = 0.0f;
        std::memcpy(&grid, &grid_bits, sizeof(grid));
        format_valid = std::isfinite(grid) && grid >= std::numeric_limits<float>::min() &&
                       grid <= bound;
      }
      const bool dither = version == kPfplFp32DitherPacketMagic ||
                          version == kPfplFp32ZeroDitherPacketMagic;
      const auto header_bytes = dither ? kPfplFp32DitherHeaderBytes : 16;
      // Check the complete extended header before reading its fields.
      if (length < header_bytes + 2 * chunks)
        throw_invalid("truncated interleaved PFPL native header");
      std::uint64_t total = header_bytes + 2 * chunks;
      if (dither) {
        const auto delta_bits = load_le(payload + 16, 8);
        double delta;
        std::memcpy(&delta, &delta_bits, sizeof(delta));
        format_valid = meta.codec == kCodecPFPLRaw && load_le(payload + 12, 4) == 0 &&
            std::isfinite(delta) && delta > 0.0 && delta < 2.0 * double(bound) &&
            load_le(payload + 40, 8) <= std::numeric_limits<std::uint64_t>::max() - scalars;
      }
      if ((header & 0xffffffffULL) != raw || double(bound) != eb || !format_valid)
        throw_invalid("invalid interleaved PFPL native header");
      for (std::uint64_t i = 0; i < chunks; ++i) {
        const auto entry = load_le(payload + header_bytes + 2 * i, 2);
        const auto bytes = selective ? entry & kPfplFp32ChunkLengthMask : entry;
        const auto remaining = raw - i * 16384;
        if (!bytes || bytes > std::min<std::uint64_t>(remaining, 16384) ||
            total > length || bytes > length - total ||
            (selective && (entry & kPfplFp32ChunkGridFlag) &&
             bytes == std::min<std::uint64_t>(remaining, 16384)))
          throw_invalid("invalid interleaved PFPL packet extent");
        total += bytes;
      }
      if (total != length) throw_invalid("inconsistent interleaved PFPL packet length");
    } else {
      const auto chunks = (scalars + 131071) / 131072;
      const auto bound_bits = load_le(payload + 48, 8);
      double bound = 0.0;
      std::memcpy(&bound, &bound_bits, sizeof(bound));
      if (load_le(payload, 8) != 0x323350474f435042ULL ||
          load_le(payload + 8, 8) != raw || load_le(payload + 16, 8) != 131072 ||
          load_le(payload + 24, 8) != chunks || load_le(payload + 32, 8) != length ||
          load_le(payload + 40, 8) != 0 || load_le(payload + 56, 8) != 512 || bound != eb)
        throw_invalid("invalid interleaved Pcodec native header");
      std::uint64_t end = 64 + 16 * chunks;
      for (std::uint64_t i = 0; i < chunks; ++i) {
        const auto offset = load_le(payload + 64 + 16 * i, 8);
        const auto bytes = load_le(payload + 72 + 16 * i, 8);
        if (offset != end || offset % 8 || offset > length - 8 ||
            bytes < 16 || bytes % 8 || bytes > length - 8 - offset)
          throw_invalid("invalid interleaved Pcodec packet extent");
        end = offset + bytes;
      }
      if (end != length - 8 || load_le(payload + length - 8, 8) != 0)
        throw_invalid("inconsistent interleaved Pcodec packet length");
    }
    return;
  }
  const std::uint64_t rates = ((scalars + 32767) / 32768) * 1024;
  const std::uint64_t lanes = (scalars + 31) / 32;
  std::uint64_t total = rates;
  // Same format checks as the planar decoder: each lane has 32 values, a
  // nonzero rate consumes one sign word plus rate bit-plane words.
  for (std::uint64_t i = 0; i < rates; ++i) {
    const unsigned rate = std::to_integer<unsigned>(payload[i]);
    if (rate > 31 || (i >= lanes && rate != 0))
      throw_invalid("invalid interleaved hipSZ packet rate");
    const unsigned bytes = rate ? 4 + 4 * rate : 0;
    if (total > length || bytes > length - total)
      throw_invalid("truncated interleaved hipSZ packet data");
    total += bytes;
  }
  if (total != length) throw_invalid("inconsistent interleaved hipSZ packet length");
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
