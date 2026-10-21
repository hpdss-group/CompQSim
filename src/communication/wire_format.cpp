#include "communication/wire_format.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"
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
constexpr std::uint8_t kCodecHipSZCode = 1;

void write_envelope(std::vector<std::byte>& out, const compression::CompressedBlock& block) {
  if (!compression::zero_certificate_consistent(block.meta)) {
    throw_wire("zero-certificated block " + std::to_string(block.id) +
               " carries payload_len " + std::to_string(block.meta.payload_len));
  }
  put_u64(out, block.id);
  out.push_back(static_cast<std::byte>(codec_to_code(block.meta.codec)));
  put_u16(out, block.meta.format_version);
  put_u32(out, block.meta.amplitude_count);
  put_u32(out, block.meta.payload_len);
  out.push_back(static_cast<std::byte>(block.meta.is_zero ? 1 : 0));
  if (const auto* raw = std::get_if<compression::RawParams>(&block.meta.params)) {
    (void)raw;  // raw 无参数
  } else if (const auto* hipsz = std::get_if<compression::HipSZParams>(&block.meta.params)) {
    out.push_back(static_cast<std::byte>(hipsz->mode));
    put_f64(out, hipsz->error_bound);
    out.push_back(static_cast<std::byte>(hipsz->component_layout));
  } else {
    throw_wire("block codec \"" + block.meta.codec + "\" has no wire encoding");
  }
  if (block.meta.is_zero) {
    return;  // 零证书块:信封即完整描述,无载荷字节
  }
  // 载荷字节经 memory 层 Host 访问接口读取(校验租约有效性)。
  const std::byte* payload = memory::block_payload_read(block);
  out.insert(out.end(), payload, payload + block.meta.payload_len);
}

}  // namespace

std::uint8_t codec_to_code(const std::string& codec) {
  if (codec == compression::kCodecRaw) return kCodecRawCode;
  if (codec == compression::kCodecHipSZ) return kCodecHipSZCode;
  throw_wire("unknown codec \"" + codec + "\" has no registry code");
}

std::string codec_from_code(std::uint8_t code) {
  switch (code) {
    case kCodecRawCode:
      return compression::kCodecRaw;
    case kCodecHipSZCode:
      return compression::kCodecHipSZ;
    default:
      throw_wire("unknown codec code " + std::to_string(static_cast<int>(code)));
  }
}

std::size_t envelope_header_size(const compression::BlockMeta& meta) {
  if (meta.codec == compression::kCodecRaw) {
    return kEnvelopePrefixSize;
  }
  if (meta.codec == compression::kCodecHipSZ) {
    return kEnvelopePrefixSize + 10;  // mode u8 + error_bound f64 + layout u8
  }
  throw_wire("unknown codec \"" + meta.codec + "\"");
}

std::uint64_t single_block_upper_bound(const std::string& codec,
                                       std::uint32_t block_qubits) {
  // 覆盖 hipSZ 回退 Raw 的更大载荷:上界取 max(codec 编码上界, raw 块字节)
  // —— 与 runtime 容量校验同式。
  const std::uint64_t raw_bytes = std::uint64_t{1} << (block_qubits + 4);  // 2^b × 16
  const std::uint64_t block_bound =
      std::max(compression::max_encoded_bytes(codec, block_qubits), raw_bytes);
  // 信封参数部分按该 codec 的最大信封取(raw 信封更小,不影响上界)。
  const std::uint64_t envelope =
      codec == compression::kCodecHipSZ ? kEnvelopePrefixSize + 10 : kEnvelopePrefixSize;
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
  std::vector<std::byte> out;
  out.reserve(kMessageHeaderSize + blocks.size() * (kEnvelopePrefixSize + 64));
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
  const std::uint64_t total = out.size();
  if (total > 0x7FFFFFFF) {
    throw_wire("message size " + std::to_string(total) + " exceeds MPI count limit");
  }
  for (int i = 0; i < 4; ++i) {
    out[payload_len_pos + i] =
        static_cast<std::byte>((payload_len >> (8 * i)) & 0xFF);
  }
  return out;
}

std::vector<compression::CompressedBlock> decode_message(const std::byte* data,
                                                          std::size_t len) {
  // 解析必需骨架(两构建一致):头部/信封字段必须读出以推进位置,count
  // 是循环边界,payload_len 是定位下一块的唯一依据,未知 codec 码无法
  // 确定信封参数段长度。magic/version/类型/payload_len 一致性/尾随字节
  // 五项验证为契约检查:正式解码信任内部消息(协商长度与
  // 自有编码器保证),Reader::need(保留的轻量守卫)仍防护一切越界读。
  Reader r{data, len};
  if constexpr (kContractChecks) {
    if (len < kMessageHeaderSize) {
      throw_wire("message shorter than header (" + std::to_string(len) + " bytes)");
    }
  }
  const std::uint32_t magic = r.u32();
  const std::uint16_t version = r.u16();
  const std::uint8_t type = r.u8();
  const std::uint16_t count = r.u16();
  const std::uint32_t payload_len = r.u32();
  if constexpr (kContractChecks) {
    if (magic != kWireMagic) {
      throw_wire("bad magic 0x" + std::to_string(magic));
    }
    if (version != kWireVersion) {
      throw_wire("unsupported wire version " + std::to_string(version));
    }
    if (type != static_cast<std::uint8_t>(MessageType::kBlockBatch) &&
        type != static_cast<std::uint8_t>(MessageType::kBlockSingle)) {
      throw_wire("unknown message type " + std::to_string(static_cast<int>(type)));
    }
    if (static_cast<std::uint64_t>(payload_len) + kMessageHeaderSize != len) {
      throw_wire("payload_len " + std::to_string(payload_len) +
                 " inconsistent with size " + std::to_string(len));
    }
  } else {
    // 正式构建不验证,字段仅用于推进解析位置。
    (void)magic;
    (void)version;
    (void)type;
    (void)payload_len;
  }
  std::vector<compression::CompressedBlock> blocks;
  blocks.reserve(count);
  for (std::uint16_t i = 0; i < count; ++i) {
    compression::CompressedBlock block;
    block.id = r.u64();
    const std::uint8_t codec_code = r.u8();
    block.meta.codec = codec_from_code(codec_code);
    block.meta.format_version = r.u16();
    block.meta.amplitude_count = r.u32();
    block.meta.payload_len = r.u32();
    const std::uint8_t is_zero_raw = r.u8();
    if constexpr (kContractChecks) {
      if (is_zero_raw > 1) {
        throw_wire("invalid is_zero flag " + std::to_string(static_cast<int>(is_zero_raw)));
      }
    }
    block.meta.is_zero = is_zero_raw != 0;
    if (block.meta.codec == compression::kCodecRaw) {
      block.meta.params = compression::RawParams{};
    } else {
      compression::HipSZParams params;
      params.mode = r.u8();
      params.error_bound = r.f64();
      params.component_layout = r.u8();
      block.meta.params = params;
    }
    if constexpr (kContractChecks) {
      if (!compression::zero_certificate_consistent(block.meta)) {
        throw_wire("zero-certificated block " + std::to_string(block.id) +
                   " declares payload_len " + std::to_string(block.meta.payload_len));
      }
    }
    if (block.meta.is_zero) {
      // 零证书块:信封即完整描述,不分配池、不拷贝载荷。
      blocks.push_back(std::move(block));
      continue;
    }
    r.need(block.meta.payload_len);
    // 接收块 = 操作输入:按实际长度池分配(不因身份立即安装进任何块表;
    // 持久化发布由 Runtime 显式进行)。
    block.payload = memory::MemoryManager::instance().allocate_payload(
        block.meta.payload_len);
    std::memcpy(memory::MemoryManager::instance().host_write(
                    block.payload, block.meta.payload_len),
                data + r.pos, block.meta.payload_len);
    r.pos += block.meta.payload_len;
    blocks.push_back(std::move(block));
  }
  if constexpr (kContractChecks) {
    if (r.remaining() != 0) {
      throw_wire("trailing bytes after last envelope (" + std::to_string(r.remaining()) +
                 ")");
    }
  }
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
