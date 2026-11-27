#include "communication/wire_format.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "memory/memory_manager.hpp"

namespace compqsim {
namespace communication {
namespace {

[[noreturn]] void throw_wire(const std::string& what) {
  throw std::runtime_error("compqsim: wire: " + what);
}

// 显式小端写/读(不假设主机字节序)。
void put_u16(std::vector<std::byte>& out, std::uint16_t v) {
  out.push_back(static_cast<std::byte>(v & 0xFF));
  out.push_back(static_cast<std::byte>((v >> 8) & 0xFF));
}
void put_u32(std::vector<std::byte>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
void put_u64(std::vector<std::byte>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
struct Reader {
  const std::byte* data;
  std::size_t len;
  std::size_t pos = 0;
  std::size_t remaining() const { return len - pos; }
  std::uint8_t u8() { need(1); return static_cast<std::uint8_t>(data[pos++]); }
  std::uint16_t u16() {
    need(2);
    const std::uint16_t v = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(static_cast<std::uint8_t>(data[pos])) |
        (static_cast<std::uint16_t>(static_cast<std::uint8_t>(data[pos + 1])) << 8));
    pos += 2;
    return v;
  }
  std::uint32_t u32() {
    need(4);
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(data[pos + i])) << (8 * i);
    }
    pos += 4;
    return v;
  }
  std::uint64_t u64() {
    need(8);
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
      v |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(data[pos + i])) << (8 * i);
    }
    pos += 8;
    return v;
  }
  double f64() {
    std::uint64_t bits = u64();
    double out;
    std::memcpy(&out, &bits, sizeof(double));
    return out;
  }
  void need(std::size_t n) const {
    if (remaining() < n) {
      throw_wire("truncated message: need " + std::to_string(n) + " bytes at offset " +
                 std::to_string(pos) + ", have " + std::to_string(remaining()));
    }
  }
};

void put_f64(std::vector<std::byte>& out, double v) {
  std::uint64_t bits;
  std::memcpy(&bits, &v, sizeof(double));
  put_u64(out, bits);
}

constexpr std::uint8_t kCodecRawCode = 0;

void write_envelope(std::vector<std::byte>& out, const compression::CompressedBlock& block) {
  compression::validate_block_meta(block.meta);
  if (block.meta.codec == compression::kCodecOrbitAlias)
    throw_wire("orbit aliases are local to a single-rank compressed state");
  put_u64(out, block.id);
  out.push_back(static_cast<std::byte>(codec_to_code(block.meta.codec)));
  put_u16(out, block.meta.format_version);
  put_u32(out, block.meta.amplitude_count);
  put_u32(out, block.meta.payload_len);
  out.push_back(static_cast<std::byte>(block.meta.scalar_type));
  out.push_back(static_cast<std::byte>(block.meta.layout));
  if (const auto* raw = std::get_if<compression::RawParams>(&block.meta.params)) {
    (void)raw;  // raw 无参数
  } else if (const auto* stream = std::get_if<compression::InterleavedParams>(&block.meta.params)) {
    put_f64(out, stream->error_bound);
  } else if (const auto* planar = std::get_if<compression::PlanarParams>(&block.meta.params)) {
    for (const auto& plane : planar->planes) {
      out.push_back(static_cast<std::byte>(plane.kind));
      put_f64(out, plane.error_bound);
      put_u32(out, plane.payload_len);
    }
  } else if (std::holds_alternative<compression::ZeroParams>(block.meta.params)) {
    // Exact zero marker has no parameters or payload.
  } else {
    throw_wire("block codec \"" + block.meta.codec + "\" has no wire encoding");
  }
  // 载荷字节经 memory 层 Host 访问接口读取(校验租约有效性)。
  if (block.meta.payload_len) {
    const std::byte* payload = memory::block_payload_read(block);
    out.insert(out.end(), payload, payload + block.meta.payload_len);
  }
}

}  // namespace

std::uint8_t codec_to_code(const std::string& codec) {
  if (codec == compression::kCodecRaw) return kCodecRawCode;
  if (codec == compression::kCodecPFPLRaw) return 3;
  if (codec == compression::kCodecPFPLXor) return 4;
  if (codec == compression::kCodecPcodec) return 5;
  if (codec == compression::kCodecZero) return 6;
  if (codec == compression::kCodecLowRank) return 13;
  if (codec == compression::kCodecPair) return 9;
  if (codec == compression::kCodecTemplate) return 10;
  if (codec == compression::kCodecOrbitAlias) return 12;
  if (codec == compression::kCodecReal) return 11;
  if (codec == compression::kCodecRealScaled) return 14;
  throw_wire("unknown codec \"" + codec + "\" has no registry code");
}

std::string codec_from_code(std::uint8_t code) {
  switch (code) {
    case kCodecRawCode:
      return compression::kCodecRaw;
    case 3: return compression::kCodecPFPLRaw;
    case 4: return compression::kCodecPFPLXor;
    case 5: return compression::kCodecPcodec;
    case 6: return compression::kCodecZero;
    case 13: return compression::kCodecLowRank;
    case 9: return compression::kCodecPair;
    case 10: return compression::kCodecTemplate;
    case 12: return compression::kCodecOrbitAlias;
    case 11: return compression::kCodecReal;
    case 14: return compression::kCodecRealScaled;
    default:
      throw_wire("unknown codec code " + std::to_string(static_cast<int>(code)));
  }
}

std::size_t envelope_header_size(const compression::BlockMeta& meta) {
  if (meta.codec == compression::kCodecOrbitAlias)
    return kEnvelopePrefixSize + compression::kOrbitAliasParamsBytes;
  if (meta.codec == compression::kCodecLowRank) return kEnvelopePrefixSize;
  if (meta.codec == compression::kCodecRaw || meta.codec == compression::kCodecZero ||
      meta.codec == compression::kCodecTemplate) {
    return kEnvelopePrefixSize;
  }
  if (meta.layout == compression::PayloadLayout::kPlanar && compression::is_lossy_codec(meta.codec)) {
    return kEnvelopePrefixSize + compression::kPlanarParamsBytes;
  }
  if (compression::is_lossy_codec(meta.codec) && meta.layout == compression::PayloadLayout::kAoS)
    return kEnvelopePrefixSize + compression::kInterleavedParamsBytes;
  throw_wire("unknown codec \"" + meta.codec + "\"");
}

std::uint64_t single_block_upper_bound(const std::string& codec,
                                       std::uint32_t block_qubits) {
  // Exact fallback bounds every block without changing its logical partition.
  const std::uint64_t raw_bytes = std::uint64_t{1} << (block_qubits + 3);  // 2^b × 8
  const std::uint64_t block_bound =
      std::max(compression::max_encoded_bytes(codec, block_qubits), raw_bytes);
  // 信封参数部分按该 codec 的最大信封取(raw 信封更小,不影响上界)。
  const std::uint64_t envelope =
      compression::is_lossy_codec(codec) ? kEnvelopePrefixSize + compression::kPlanarParamsBytes : kEnvelopePrefixSize;
  return kMessageHeaderSize + envelope + block_bound;
}

std::uint64_t message_upper_bound(std::uint64_t aggregate_bytes_cap,
                                  const std::string& codec, std::uint32_t block_qubits) {
  const std::uint64_t single = single_block_upper_bound(codec, block_qubits);
  return aggregate_bytes_cap > single ? aggregate_bytes_cap : single;
}

std::vector<std::byte> encode_message(
    MessageType type, const std::vector<const compression::CompressedBlock*>& blocks) {
  if (blocks.empty()) {
    return {};
  }
  if (blocks.size() > 0xFFFF) {
    throw_wire("message block count " + std::to_string(blocks.size()) +
               " exceeds u16 count field");
  }
  // Reserve the serialized length once: geometric growth (or a fixed per-block
  // allowance for Zero packets) can exceed the sender's admission estimate.
  std::uint64_t total = kMessageHeaderSize;
  for (const auto* block : blocks)
    total += envelope_header_size(block->meta) + std::uint64_t(block->meta.payload_len);
  if (total > 0x7FFFFFFF) {
    throw_wire("message size " + std::to_string(total) + " exceeds MPI count limit");
  }
  std::vector<std::byte> out;
  out.reserve(static_cast<std::size_t>(total));
  put_u32(out, kWireMagic);
  put_u16(out, kWireVersion);
  out.push_back(static_cast<std::byte>(type));
  put_u16(out, static_cast<std::uint16_t>(blocks.size()));
  const std::size_t payload_len_pos = out.size();
  put_u32(out, 0);  // 占位,信封写完后回填
  for (const compression::CompressedBlock* block : blocks) {
    write_envelope(out, *block);
  }
  const std::uint32_t payload_len =
      static_cast<std::uint32_t>(out.size() - kMessageHeaderSize);
  for (int i = 0; i < 4; ++i) {
    out[payload_len_pos + i] =
        static_cast<std::byte>((payload_len >> (8 * i)) & 0xFF);
  }
  return out;
}

std::vector<compression::CompressedBlock> decode_message(const std::byte* data,
                                                          std::size_t len) {
  Reader r{data, len};
  if (len < kMessageHeaderSize) throw_wire("message shorter than header");
  const auto magic = r.u32();
  const auto version = r.u16();
  const auto type = r.u8();
  const auto count = r.u16();
  const auto payload_len = r.u32();
  if (magic != kWireMagic) throw_wire("bad magic");
  if (version != kWireVersion) throw_wire("unsupported wire version");
  if (type != static_cast<std::uint8_t>(MessageType::kBlockBatch) &&
      type != static_cast<std::uint8_t>(MessageType::kBlockSingle))
    throw_wire("unknown message type");
  if (std::uint64_t(payload_len) + kMessageHeaderSize != len)
    throw_wire("payload_len inconsistent with message size");
  std::vector<compression::CompressedBlock> blocks;
  blocks.reserve(count);
  for (std::uint16_t i = 0; i < count; ++i) {
    compression::CompressedBlock block;
    block.id = r.u64();
    const std::uint8_t codec_code = r.u8();
    block.meta.codec = codec_from_code(codec_code);
    if (block.meta.codec == compression::kCodecOrbitAlias)
      throw_wire("orbit alias is unsupported in message input");
    block.meta.format_version = r.u16();
    if (block.meta.format_version != compression::kFormatVersion) {
      throw_wire("unsupported block format version " +
                 std::to_string(block.meta.format_version));
    }
    block.meta.amplitude_count = r.u32();
    block.meta.payload_len = r.u32();
    block.meta.scalar_type = static_cast<compression::ScalarType>(r.u8());
    block.meta.layout = static_cast<compression::PayloadLayout>(r.u8());
    if (block.meta.codec == compression::kCodecLowRank) {
      block.meta.params = compression::RawParams{};
    } else if (block.meta.codec == compression::kCodecRaw || block.meta.codec == compression::kCodecTemplate) {
      block.meta.params = compression::RawParams{};
    } else if (block.meta.codec == compression::kCodecZero) {
      block.meta.params = compression::ZeroParams{};
    } else if (compression::is_lossy_codec(block.meta.codec) &&
               block.meta.layout == compression::PayloadLayout::kAoS) {
      block.meta.params = compression::InterleavedParams{r.f64()};
    } else if (block.meta.layout == compression::PayloadLayout::kPlanar) {
      compression::PlanarParams params;
      for (auto& plane : params.planes) {
        plane.kind = static_cast<compression::PlaneKind>(r.u8());
        plane.error_bound = r.f64();
        plane.payload_len = r.u32();
      }
      block.meta.params = params;
    } else {
      throw_wire("unsupported payload layout");
    }
    compression::validate_block_meta(block.meta);
    r.need(block.meta.payload_len);
    compression::validate_host_block_payload(block.meta, data + r.pos, block.meta.payload_len);
    // 接收块 = 操作输入:按实际长度池分配(不因身份立即安装进任何块表;
    // 持久化发布由 Runtime 显式进行)。
    if (block.meta.payload_len) {
      block.payload = memory::MemoryManager::instance().allocate_payload(block.meta.payload_len);
      std::memcpy(memory::MemoryManager::instance().host_write(block.payload, block.meta.payload_len),
                  data + r.pos, block.meta.payload_len);
    }
    r.pos += block.meta.payload_len;
    blocks.push_back(std::move(block));
  }
  if (r.remaining() != 0) throw_wire("trailing bytes after last envelope");
  return blocks;
}

std::vector<std::vector<std::byte>> pack_blocks(
    const std::vector<const compression::CompressedBlock*>& blocks, const PackingConfig& cfg) {
  std::vector<std::vector<std::byte>> packets;
  std::vector<const compression::CompressedBlock*> batch;
  const auto flush = [&]() {
    if (!batch.empty()) {
      packets.push_back(encode_message(MessageType::kBlockBatch, batch));
      batch.clear();
    }
  };
  for (const compression::CompressedBlock* block : blocks) {
    const std::uint64_t incremental =
        envelope_header_size(block->meta) + block->meta.payload_len + kMessageHeaderSize;
    if (incremental > cfg.max_message_bytes) {
      // 单块超阈值:独立成包,允许超 B(kBlockSingle)。
      flush();
      packets.push_back(encode_message(
          MessageType::kBlockSingle,
          std::vector<const compression::CompressedBlock*>{block}));
      continue;
    }
    const std::uint64_t current = batch.empty() ? 0 : [&] {
      // 当前批已含消息头与全部信封;精确累计避免重复计算头开销。
      std::uint64_t bytes = kMessageHeaderSize;
      for (const compression::CompressedBlock* b : batch) {
        bytes += envelope_header_size(b->meta) + b->meta.payload_len;
      }
      return bytes;
    }();
    if (!batch.empty() &&
        (batch.size() >= cfg.max_blocks_per_message ||
         current + envelope_header_size(block->meta) + block->meta.payload_len >
             cfg.max_message_bytes)) {
      flush();
    }
    batch.push_back(block);
  }
  flush();
  return packets;
}

}  // namespace communication
}  // namespace compqsim
