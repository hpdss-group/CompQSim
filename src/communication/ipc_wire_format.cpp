#include "communication/ipc_wire_format.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "communication/wire_codec_internal.hpp"
#include "communication/wire_format.hpp"  // kIpcPacketHeaderSize

namespace compqsim {
namespace communication {
namespace {

constexpr const char* kErrPrefix = "compqsim: exchange: malformed IPC1 packet: ";
constexpr std::size_t kIpcHeaderBytes = kIpcPacketHeaderSize;  // 90B,唯一定义在 wire_format.hpp

[[noreturn]] void fail_ipc(const std::string& what) {
  throw std::runtime_error(std::string(kErrPrefix) + what);
}

}  // namespace

std::uint64_t ipc_entry_bytes(const IpcSendEntry& entry) {
  std::uint64_t bytes = compression::envelope_header_size(entry.block->meta) + 1;
  if (entry.storage_kind == kIpcKindSlab) bytes += 8;
  if (entry.storage_kind == kIpcKindInlineHost) bytes += entry.block->meta.payload_len;
  return bytes;
}

std::vector<std::byte> encode_ipc_packet(std::uint64_t slab_gen, const IpcMemHandle& handle,
                                         std::uint64_t total_slab_bytes,
                                         const IpcSendEntry* entries, std::size_t count) {
  using namespace wire_codec;
  if (count > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("compqsim: exchange: IPC1 block count " +
                             std::to_string(count) + " exceeds u32 count field");
  }
  std::uint64_t exact_bytes = kIpcHeaderBytes;
  for (std::size_t i = 0; i < count; ++i) exact_bytes += ipc_entry_bytes(entries[i]);
  std::vector<std::byte> out;
  out.reserve(static_cast<std::size_t>(exact_bytes));
  put_u32(out, kIpcWireMagic);
  put_u16(out, kIpcWireVersion);
  put_u64(out, slab_gen);
  out.insert(out.end(), handle.bytes.begin(), handle.bytes.end());
  put_u64(out, total_slab_bytes);
  put_u32(out, static_cast<std::uint32_t>(count));
  for (std::size_t i = 0; i < count; ++i) {
    const IpcSendEntry& entry = entries[i];
    write_envelope_header(out, *entry.block,
                          "compqsim: exchange: block representation has no IPC1 wire encoding");
    out.push_back(static_cast<std::byte>(entry.storage_kind));
    if (entry.storage_kind == kIpcKindSlab) {
      put_u64(out, entry.slab_offset);
    } else if (entry.storage_kind == kIpcKindInlineHost) {
      const std::uint32_t payload_len = entry.block->meta.payload_len;
      if (payload_len > 0) {
        if (entry.inline_payload == nullptr) {
          throw std::invalid_argument(
              "compqsim: exchange: IPC1 inline entry needs resolved host payload bytes");
        }
        out.insert(out.end(), entry.inline_payload, entry.inline_payload + payload_len);
      }
    }
  }
  return out;
}

IpcParsedPacket parse_ipc_packet(const std::byte* data, std::size_t len) {
  using namespace wire_codec;
  Reader r{data, len, 0, kErrPrefix};
  const std::uint32_t magic = r.u32();
  const std::uint16_t version = r.u16();
  IpcParsedPacket packet;
  packet.slab_gen = r.u64();
  r.need(64);
  std::memcpy(packet.handle.bytes.data(), data + r.pos, 64);
  r.pos += 64;
  packet.total_slab_bytes = r.u64();
  const std::uint32_t block_count = r.u32();
  if (magic != kIpcWireMagic || version != kIpcWireVersion) {
    fail_ipc("bad magic or version");
  }
  constexpr std::size_t kMinEntryBytes = compression::kEnvelopePrefixSize + 1;
  if (std::uint64_t(block_count) * kMinEntryBytes > r.remaining()) {
    fail_ipc("block count " + std::to_string(block_count) +
             " exceeds remaining packet bytes");
  }
  packet.entries.reserve(block_count);
  for (std::uint32_t bi = 0; bi < block_count; ++bi) {
    IpcParsedEntry entry;
    try {
      entry.block = read_block_envelope(r);
    } catch (const std::invalid_argument& e) {
      fail_ipc(std::string("invalid block metadata: ") + e.what());
    } catch (const std::exception& e) {
      const std::string what = e.what();
      if (what.rfind(kErrPrefix, 0) == 0) throw std::runtime_error(what);
      fail_ipc(what);
    }
    entry.storage_kind = r.u8();
    const std::uint32_t payload_len = entry.block.meta.payload_len;
    if (entry.storage_kind == kIpcKindEmpty) {
      if (payload_len != 0) fail_ipc("empty entry with payload");
    } else if (entry.storage_kind == kIpcKindSlab) {
      entry.slab_offset = r.u64();
      if (payload_len == 0 || entry.slab_offset % 16 != 0 ||
          entry.slab_offset > packet.total_slab_bytes ||
          payload_len > packet.total_slab_bytes - entry.slab_offset) {
        fail_ipc("slab entry out of bounds");
      }
    } else if (entry.storage_kind == kIpcKindInlineHost) {
      if (payload_len == 0 || r.remaining() < payload_len) {
        fail_ipc("inline entry out of bounds");
      }
      entry.inline_payload = data + r.pos;
      r.pos += payload_len;
    } else {
      fail_ipc("unknown storage kind " + std::to_string(static_cast<unsigned>(entry.storage_kind)));
    }
    packet.entries.push_back(std::move(entry));
  }
  if (r.remaining() != 0) fail_ipc("trailing bytes");
  return packet;
}

}  // namespace communication
}  // namespace compqsim
