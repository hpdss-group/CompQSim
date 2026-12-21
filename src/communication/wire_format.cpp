#include "communication/wire_format.hpp"

#include "communication/wire_codec_internal.hpp"
#include "compression/envelope_format.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace compqsim {
namespace communication {
namespace {

using namespace wire_codec;

constexpr const char* kWireErrPrefix = "compqsim: wire: ";

[[noreturn]] void throw_wire(const std::string& what) {
  throw std::runtime_error("compqsim: wire: " + what);
}

void write_envelope(std::vector<std::byte>& out, const compression::CompressedBlock& block,
                    PayloadTransferPort& port) {
  write_envelope_header(out, block,
                        "compqsim: wire: block representation has no wire encoding");
  // 载荷字节经注入的 port 读取(校验租约有效性;步骤 4d 后无单例直调)。
  if (block.meta.payload_len) {
    const std::byte* payload = port.block_payload_read(block);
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
  if (std::uint64_t(count) * compression::kEnvelopePrefixSize > r.remaining())
    throw_wire("block count " + std::to_string(count) +
               " exceeds remaining envelope bytes");
  return count;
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
          : (representation == compression::Representation::kQuantized ||
                     representation == compression::Representation::kReal
                 ? compression::kEnvelopePrefixSize + compression::kInterleavedParamsBytes
                 : compression::kEnvelopePrefixSize);
  return {envelope, block_bound};
}

Reader make_reader(const std::byte* data, std::size_t len) {
  return Reader{data, len, 0, kWireErrPrefix};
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
    const ScratchBudget& budget, PayloadTransferPort& port) {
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
      write_envelope(out, *block, port);
    }
    const std::uint32_t payload_len =
        static_cast<std::uint32_t>(out.size() - kMessageHeaderSize);
    write_u32_at(out, payload_len_pos, payload_len);
    return out;
  }

  std::vector<std::byte> out;
  out.reserve(static_cast<std::size_t>(total));
  put_u32(out, kWireMagic);
  put_u16(out, kWireVersion);
  out.push_back(static_cast<std::byte>(type));
  put_u16(out, static_cast<std::uint16_t>(blocks.size()));
  const std::size_t payload_len_pos = out.size();
  put_u32(out, 0);  // 占位,信封写完后回填
  std::map<int, std::vector<GatherItem>> dev_gathers;
  for (const compression::CompressedBlock* block : blocks) {
    write_envelope_header(out, *block,
                          "compqsim: wire: block representation has no wire encoding");
    if (block->meta.payload_len == 0) continue;
    const std::size_t off = out.size();
    out.resize(off + block->meta.payload_len);
    if (block->payload.tier == MemoryTier::kDevice) {
      const int dev = port.device_id_of(block->payload);
      if (!port.device_attached(dev)) {
        throw_wire("device block in message but no device allocator is attached");
      }
      dev_gathers[dev].push_back(GatherItem{
          port.device_read(block->payload), off, block->meta.payload_len});
    } else {
      std::memcpy(out.data() + off, port.block_payload_read(*block),
                  block->meta.payload_len);
    }
  }
  // `out` is fully sized before gathering: only dst_offset integers were
  // recorded, never pointers into `out`, so no reallocation can invalidate them.
  for (const auto& [dev_id, items] : dev_gathers) {
    if (!port.device_attached(dev_id)) {
      throw_wire("no device allocator attached for device " + std::to_string(dev_id));
    }
    port.gather_d2h_batch(dev_id, out.data(), items.data(), items.size(), budget);
  }
  const std::uint32_t payload_len =
      static_cast<std::uint32_t>(out.size() - kMessageHeaderSize);
  write_u32_at(out, payload_len_pos, payload_len);
  return out;
}

std::vector<compression::CompressedBlock> decode_message(const std::byte* data,
                                                           std::size_t len,
                                                           PayloadTransferPort& port) {
  Reader r = make_reader(data, len);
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
      block.payload = port.allocate_host_payload(block.meta.payload_len);
      std::memcpy(port.host_write(block.payload, block.meta.payload_len),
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
    std::uint64_t host_budget_mb, PayloadTransferPort& port) {
  if (device_id < 0) return decode_message(data, len, port);
  if (!port.device_attached(device_id)) return decode_message(data, len, port);

  Reader r = make_reader(data, len);
  const auto count = read_message_header(r, len);
  std::vector<compression::CompressedBlock> blocks;
  blocks.reserve(count);
  std::vector<ScatterItem> scatter_items;
  for (std::uint16_t i = 0; i < count; ++i) {
    compression::CompressedBlock block = read_block_envelope(r);
    const std::uint64_t payload_len = block.meta.payload_len;
    if (payload_len != 0) {
      r.need(static_cast<std::size_t>(payload_len));
      // Validate on the wire bytes first: once scattered to device there is
      // no host copy left to validate without an extra round trip.
      compression::validate_host_block_payload(block.meta, data + r.pos,
                                               static_cast<std::size_t>(payload_len));
      // 临时接收块不投机分页(remaining=1),避免钉死多槽页挤压后续 Raw 块。
      auto handle = port.try_allocate_device_payload(payload_len, device_id, device_budget_mb);
      if (!handle.null()) {
        block.payload = handle;
        scatter_items.push_back(ScatterItem{
            port.device_write(block.payload, payload_len), r.pos, payload_len});
      } else {
        block.payload = port.allocate_host_payload(payload_len);
        std::memcpy(port.host_write(block.payload, payload_len), data + r.pos,
                    static_cast<std::size_t>(payload_len));
      }
      r.pos += static_cast<std::size_t>(payload_len);
    }
    blocks.push_back(std::move(block));
  }
  if (r.remaining() != 0) throw_wire("trailing bytes after last envelope");
  if (!scatter_items.empty()) {
    port.scatter_h2d_batch(device_id, data, scatter_items.data(), scatter_items.size(),
                           {device_budget_mb, host_budget_mb});
  }
  // CompressedBlock RAII releases every lease above if anything threw.
  return blocks;
}

std::vector<std::vector<std::byte>> pack_blocks(
    const std::vector<const compression::CompressedBlock*>& blocks, const PackingConfig& cfg,
    const ScratchBudget& budget, PayloadTransferPort& port) {
  std::vector<std::vector<std::byte>> packets;
  std::vector<const compression::CompressedBlock*> batch;
  // 当前批字节数(含消息头)运行累计:避免每块重扫整批(K 放大时退化)。
  std::uint64_t batch_bytes = kMessageHeaderSize;
  const auto flush = [&]() {
    if (!batch.empty()) {
      packets.push_back(encode_message(MessageType::kBlockBatch, batch, budget, port));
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
          std::vector<const compression::CompressedBlock*>{block}, budget, port));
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
