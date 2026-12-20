// IPC1 线格式(纯字节:节点内 GPU 直连交换的封包/解包与协议校验)。
// 从 mpi_exchange.cpp 抽离为无 MPI/无设备依赖模块,可在 CPU fast 档
// 单测全部畸形包校验分支;字节布局与既有实现逐字节一致(协议不变)。
// 载荷字节的解析停留在描述符层:分配、设备 scatter/gather 与远端
// slab 映射仍由 mpi_exchange 在解析后执行。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "communication/payload_transfer_port.hpp"
#include "compression/block_format.hpp"

namespace compqsim {
namespace communication {

inline constexpr std::uint32_t kIpcWireMagic = 0x49504331;  // "IPC1" (little-endian)
inline constexpr std::uint16_t kIpcWireVersion = 1;
inline constexpr std::uint8_t kIpcKindEmpty = 0;
inline constexpr std::uint8_t kIpcKindSlab = 1;
inline constexpr std::uint8_t kIpcKindInlineHost = 2;

inline std::uint64_t ipc_align16(std::uint64_t n) { return (n + 15ull) & ~15ull; }

// 解包分发判据:缓冲至少 4 字节且魔数匹配(slab 包与普通 v4 包同 tag
// 通道复用,靠魔数分流)。
inline bool ipc_packet_magic_at(const std::byte* data, std::size_t len) {
  if (len < 4) return false;
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(data[i])) << (8 * i);
  }
  return v == kIpcWireMagic;
}

// 一条待封包条目(block 非拥有,仅封包调用内解引用)。
// kIpcKindInlineHost 时 inline_payload 指向已解析的宿主载荷字节
// (调用方经 PayloadTransferPort::block_payload_read 取得)。
struct IpcSendEntry {
  const compression::CompressedBlock* block = nullptr;
  const std::byte* inline_payload = nullptr;
  std::uint64_t slab_offset = 0;  // valid for kIpcKindSlab
  std::uint8_t storage_kind = kIpcKindEmpty;
};

std::uint64_t ipc_entry_bytes(const IpcSendEntry& entry);

std::vector<std::byte> encode_ipc_packet(std::uint64_t slab_gen, const IpcHandleBytes& handle,
                                         std::uint64_t total_slab_bytes,
                                         const IpcSendEntry* entries, std::size_t count);

// 解析后的一条条目:block 为仅元数据壳(payload 空);inline 入口的
// inline_payload 指向输入缓冲内的字节(解析调用期间有效)。
struct IpcParsedEntry {
  compression::CompressedBlock block;
  std::uint8_t storage_kind = kIpcKindEmpty;
  std::uint64_t slab_offset = 0;  // valid for kIpcKindSlab
  const std::byte* inline_payload = nullptr;  // valid for kIpcKindInlineHost
};

struct IpcParsedPacket {
  std::uint64_t slab_gen = 0;
  IpcHandleBytes handle{};
  std::uint64_t total_slab_bytes = 0;
  std::vector<IpcParsedEntry> entries;
};

// 严格校验并解析:头部全字段/魔数版本/块格式版本/条目界(slab 偏移
// 对齐与范围、inline 剩余、empty 不得带载荷)/尾随字节。失败抛
// std::runtime_error("compqsim: exchange: malformed IPC1 packet: ...")。
IpcParsedPacket parse_ipc_packet(const std::byte* data, std::size_t len);

}  // namespace communication
}  // namespace compqsim
