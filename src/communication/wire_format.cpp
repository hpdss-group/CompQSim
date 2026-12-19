#include "communication/wire_format.hpp"

#include "compression/envelope_format.hpp"

#include <algorithm>
#include <cstring>
#include <map>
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
void write_u32_at(std::vector<std::byte>& out, std::size_t pos, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out[pos + i] = static_cast<std::byte>((v >> (8 * i)) & 0xFF);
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

void write_envelope_header(std::vector<std::byte>& out,
                           const compression::CompressedBlock& block) {
  compression::validate_block_meta(block.meta);
  put_u64(out, block.id);
  out.push_back(static_cast<std::byte>(compression::representation_to_code(block.meta.representation)));
  put_u16(out, block.meta.format_version);
  put_u32(out, block.meta.amplitude_count);
  put_u32(out, block.meta.payload_len);
  out.push_back(static_cast<std::byte>(block.meta.scalar_type));
  if (std::holds_alternative<compression::RawParams>(block.meta.params) ||
      std::holds_alternative<compression::StructuralParams>(block.meta.params)) {
    // raw/structural have no parameters.
  } else if (const auto* stream = std::get_if<compression::InterleavedParams>(&block.meta.params)) {
    put_f64(out, stream->error_bound);
  } else if (const auto* real = std::get_if<compression::RealParams>(&block.meta.params)) {
    put_f64(out, real->error_bound);
  } else if (const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params)) {
    put_u64(out, alias->owner);
    put_u64(out, alias->parity);
    put_u32(out, alias->local_xor);
    out.push_back(static_cast<std::byte>(alias->phase));
  } else if (std::holds_alternative<compression::ZeroParams>(block.meta.params)) {
    // Exact zero marker has no parameters or payload.
  } else {
    throw_wire("block representation has no wire encoding");
  }
}

void write_envelope(std::vector<std::byte>& out, const compression::CompressedBlock& block) {
  write_envelope_header(out, block);
  // 载荷字节经 memory 层 Host 访问接口读取(校验租约有效性)。
  if (block.meta.payload_len) {
    const std::byte* payload = memory::block_payload_read(block);
    out.insert(out.end(), payload, payload + block.meta.payload_len);
  }
}

// Shared message-header validation (decode_message / decode_message_to_tier).
std::uint16_t read_message_header(Reader& r, std::size_t len) {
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
  return count;
}

// Shared block-envelope parsing (id + meta + validate_block_meta); payload
// bytes are left for the caller (Reader::pos sits at the payload start).
compression::CompressedBlock read_block_envelope(Reader& r) {
  compression::CompressedBlock block;
  block.id = r.u64();
  const std::uint8_t codec_code = r.u8();
  block.meta.representation = compression::representation_from_code(codec_code);
  block.meta.format_version = r.u16();
  if (block.meta.format_version != compression::kFormatVersion) {
    throw_wire("unsupported block format version " +
               std::to_string(block.meta.format_version));
  }
  block.meta.amplitude_count = r.u32();
  block.meta.payload_len = r.u32();
  block.meta.scalar_type = static_cast<compression::ScalarType>(r.u8());
  if (block.meta.representation == compqsim::compression::Representation::kRaw) {
    block.meta.params = compression::RawParams{};
  } else if (block.meta.representation == compqsim::compression::Representation::kStructural) {
    block.meta.params = compression::StructuralParams{};
  } else if (block.meta.representation == compqsim::compression::Representation::kZero) {
    block.meta.params = compression::ZeroParams{};
  } else if (block.meta.representation == compqsim::compression::Representation::kQuantized) {
    block.meta.params = compression::InterleavedParams{r.f64()};
  } else if (block.meta.representation == compqsim::compression::Representation::kReal) {
    block.meta.params = compression::RealParams{r.f64()};
  } else if (block.meta.representation == compqsim::compression::Representation::kAlias) {
    compression::OrbitAliasParams alias;
    alias.owner = r.u64();
    alias.parity = r.u64();
    alias.local_xor = r.u32();
    alias.phase = r.u8();
    block.meta.params = alias;
  } else {
    throw_wire("unsupported payload layout");
  }
  compression::validate_block_meta(block.meta);
  return block;
}

// 单块长度上界的两个共享分量:信封参数按该表示的最大信封取
// (raw 信封更小,不影响上界),载荷按 max(编码上界, Raw 字节)。
std::pair<std::uint64_t, std::uint64_t> envelope_and_block_bound(
    compression::Representation representation, std::uint32_t block_qubits) {
  const std::uint64_t raw_bytes = std::uint64_t{1} << (block_qubits + 3);  // 2^b × 8
  const std::uint64_t block_bound =
      std::max(compression::max_encoded_bytes(representation, block_qubits), raw_bytes);
  const std::uint64_t envelope =
      representation == compqsim::compression::Representation::kAlias
          ? kMaxEnvelopeBytes
          : (compression::is_lossy_representation(representation)
                 ? compression::kEnvelopePrefixSize + compression::kInterleavedParamsBytes
                 : compression::kEnvelopePrefixSize);
  return {envelope, block_bound};
}

}  // namespace

std::uint64_t single_block_upper_bound(compression::Representation representation,
                                       std::uint32_t block_qubits) {
  // Exact fallback bounds every block without changing its logical partition.
  const auto [envelope, block_bound] = envelope_and_block_bound(representation, block_qubits);
  return kMessageHeaderSize + envelope + block_bound;
}

std::uint64_t ipc_single_block_upper_bound(compression::Representation representation,
                                           std::uint32_t block_qubits) {
  const auto [envelope, block_bound] = envelope_and_block_bound(representation, block_qubits);
  return kIpcPacketHeaderSize + envelope + kIpcEntryMaxOverheadBytes + block_bound;
}

std::uint64_t message_upper_bound(std::uint64_t aggregate_bytes_cap,
                                  compression::Representation representation,
                                  std::uint32_t block_qubits) {
  const std::uint64_t single = single_block_upper_bound(representation, block_qubits);
  const std::uint64_t ipc_single = ipc_single_block_upper_bound(representation, block_qubits);
  return std::max({aggregate_bytes_cap, single, ipc_single});
}

std::vector<std::byte> encode_message(
    MessageType type, const std::vector<const compression::CompressedBlock*>& blocks,
    const ScratchBudget& budget) {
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
    total += compression::envelope_header_size(block->meta) + std::uint64_t(block->meta.payload_len);
  // The message header carries a u32 payload length; the MPI layer posts
  // oversized messages as same-tag segments, so int32 is not the limit here.
  if (total > 0xFFFFFFFFull) {
    throw_wire("message size " + std::to_string(total) + " exceeds u32 payload length field");
  }
  // Device-resident payloads stay resident: gather them into the framed
  // message in place (zero demote_block, zero source mutation). Headers and
  // Host payloads are written first; device bytes are filled by one batched
  // gather per attached allocator afterwards.
  bool any_device = false;
  for (const auto* block : blocks) {
    if (block->meta.payload_len > 0 && block->payload.tier == MemoryTier::kDevice) {
      any_device = true;
      break;
    }
  }
  if (!any_device) {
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
    write_u32_at(out, payload_len_pos, payload_len);
    return out;
  }

  auto& manager = memory::MemoryManager::instance();
  // BufferHandle carries no device_id (the slot's device is MemoryManager-private),
  // so the gather allocator is resolved from the attached set: the production
  // invariant is one attached allocator per process. With several attached,
  // fall back to per-block copy_device_to_host (which resolves the slot device
  // internally) rather than guessing an allocator for a foreign device pointer.
  constexpr int kProbeDeviceIds = 256;
  int attached_count = 0;
  int attached_id = -1;
  for (int dev = 0; dev < kProbeDeviceIds; ++dev) {
    if (manager.device_allocator(dev) != nullptr) {
      ++attached_count;
      attached_id = dev;
    }
  }
  if (attached_count == 0) {
    throw_wire("device block in message but no device allocator is attached");
  }
  const bool batched = attached_count == 1;

  std::vector<std::byte> out;
  out.reserve(static_cast<std::size_t>(total));
  put_u32(out, kWireMagic);
  put_u16(out, kWireVersion);
  out.push_back(static_cast<std::byte>(type));
  put_u16(out, static_cast<std::uint16_t>(blocks.size()));
  const std::size_t payload_len_pos = out.size();
  put_u32(out, 0);  // 占位,信封写完后回填
  std::map<int, std::vector<memory::GatherItem>> dev_gathers;
  for (const compression::CompressedBlock* block : blocks) {
    write_envelope_header(out, *block);
    if (block->meta.payload_len == 0) continue;
    const std::size_t off = out.size();
    out.resize(off + block->meta.payload_len);
    if (block->payload.tier == MemoryTier::kDevice) {
      if (batched) {
        dev_gathers[attached_id].push_back(memory::GatherItem{
            manager.device_read(block->payload), off, block->meta.payload_len});
      } else {
        manager.copy_device_to_host(block->payload, out.data() + off,
                                     block->meta.payload_len);
      }
    } else {
      std::memcpy(out.data() + off, memory::block_payload_read(*block),
                  block->meta.payload_len);
    }
  }
  // `out` is fully sized before gathering: only dst_offset integers were
  // recorded, never pointers into `out`, so no reallocation can invalidate them.
  for (const auto& [dev_id, items] : dev_gathers) {
    memory::DeviceAllocator* allocator = manager.device_allocator(dev_id);
    if (allocator == nullptr) {
      throw_wire("no device allocator attached for device " + std::to_string(dev_id));
    }
    allocator->gather_d2h_batch(out.data(), items.data(), items.size(), budget);
  }
  const std::uint32_t payload_len =
      static_cast<std::uint32_t>(out.size() - kMessageHeaderSize);
  write_u32_at(out, payload_len_pos, payload_len);
  return out;
}

std::vector<compression::CompressedBlock> decode_message(const std::byte* data,
                                                          std::size_t len) {
  Reader r{data, len};
  const auto count = read_message_header(r, len);
  std::vector<compression::CompressedBlock> blocks;
  blocks.reserve(count);
  for (std::uint16_t i = 0; i < count; ++i) {
    compression::CompressedBlock block = read_block_envelope(r);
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

std::vector<compression::CompressedBlock> decode_message_to_tier(
    const std::byte* data, std::size_t len, int device_id, std::uint64_t device_budget_mb,
    std::uint64_t host_budget_mb) {
  if (device_id < 0) return decode_message(data, len);
  auto& manager = memory::MemoryManager::instance();
  memory::DeviceAllocator* allocator = manager.device_allocator(device_id);
  if (allocator == nullptr) return decode_message(data, len);

  Reader r{data, len};
  const auto count = read_message_header(r, len);
  std::vector<compression::CompressedBlock> blocks;
  blocks.reserve(count);
  std::vector<memory::ScatterItem> scatter_items;
  for (std::uint16_t i = 0; i < count; ++i) {
    compression::CompressedBlock block = read_block_envelope(r);
    const std::uint64_t payload_len = block.meta.payload_len;
    if (payload_len != 0) {
      r.need(static_cast<std::size_t>(payload_len));
      // Validate on the wire bytes first: once scattered to device there is
      // no host copy left to validate without an extra round trip.
      compression::validate_host_block_payload(block.meta, data + r.pos,
                                               static_cast<std::size_t>(payload_len));
      const std::size_t remaining = static_cast<std::size_t>(count - i);
      auto handle = manager.try_allocate_device(payload_len, device_id, device_budget_mb,
                                                 remaining);
      if (!handle.null()) {
        block.payload = handle;
        scatter_items.push_back(memory::ScatterItem{
            manager.device_write(block.payload, payload_len), r.pos, payload_len});
      } else {
        block.payload = manager.allocate_payload(payload_len);
        std::memcpy(manager.host_write(block.payload, payload_len), data + r.pos,
                    static_cast<std::size_t>(payload_len));
      }
      r.pos += static_cast<std::size_t>(payload_len);
    }
    blocks.push_back(std::move(block));
  }
  if (r.remaining() != 0) throw_wire("trailing bytes after last envelope");
  if (!scatter_items.empty()) {
    allocator->scatter_h2d_batch(data, scatter_items.data(), scatter_items.size(),
                                 {device_budget_mb, host_budget_mb});
  }
  // CompressedBlock RAII releases every lease above if anything threw.
  return blocks;
}

std::vector<std::vector<std::byte>> pack_blocks(
    const std::vector<const compression::CompressedBlock*>& blocks, const PackingConfig& cfg,
    const ScratchBudget& budget) {
  std::vector<std::vector<std::byte>> packets;
  std::vector<const compression::CompressedBlock*> batch;
  // 当前批字节数(含消息头)运行累计:避免每块重扫整批(K 放大时退化)。
  std::uint64_t batch_bytes = kMessageHeaderSize;
  const auto flush = [&]() {
    if (!batch.empty()) {
      packets.push_back(encode_message(MessageType::kBlockBatch, batch, budget));
      batch.clear();
      batch_bytes = kMessageHeaderSize;
    }
  };
  for (const compression::CompressedBlock* block : blocks) {
    const std::uint64_t block_bytes =
        compression::envelope_header_size(block->meta) + block->meta.payload_len;
    if (block_bytes + kMessageHeaderSize > cfg.max_message_bytes) {
      // 单块超阈值:独立成包,允许超 B(kBlockSingle)。
      flush();
      packets.push_back(encode_message(
          MessageType::kBlockSingle,
          std::vector<const compression::CompressedBlock*>{block}, budget));
      continue;
    }
    if (!batch.empty() &&
        (batch.size() >= cfg.max_blocks_per_message ||
         batch_bytes + block_bytes > cfg.max_message_bytes)) {
      flush();
    }
    batch.push_back(block);
    batch_bytes += block_bytes;
  }
  flush();
  return packets;
}

}  // namespace communication
}  // namespace compqsim
