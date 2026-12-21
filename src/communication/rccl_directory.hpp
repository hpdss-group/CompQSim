// RCL1 块目录(计划 C1):一条有向边 (src->dst) 的块信封目录。
//
// 目录帧(经 MPI 稀疏信封交换承载;每有向边恰一帧):
//   magic 'RCL1' u32 | version u16=1 | flags u16=0
//   src_rank i32 | dst_rank i32 | round_seq u64
//   entry_count u32 | total_bytes u64
//   entries[entry_count]:块信封头(wire_codec_internal 同式:
//     id/representation/format_version/amplitude_count/payload_len/
//     scalar_type/params),顺序按 BlockId 严格递增。
// total_bytes = Σ(exact_packet_bytes) == Σ(envelope_header + payload_len)。
// 解析严格校验:魔数/版本/条数/类型/几何(validate_block_meta)/长度和/
// 尾随字节/重复 id/乱序,任一不符抛 std::runtime_error。
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "compression/block_format.hpp"

namespace compqsim {
namespace communication {

inline constexpr std::uint32_t kDirectoryMagic = 0x314C4352u;  // "RCL1"
inline constexpr std::uint16_t kDirectoryVersion = 1;

struct DirectoryEntry {
  BlockId id = 0;
  compression::BlockMeta meta;
  std::uint64_t packet_bytes() const noexcept;  // envelope_header + payload_len
};

struct BlockDirectory {
  int src = -1;
  int dst = -1;
  std::uint64_t round_seq = 0;
  std::vector<DirectoryEntry> entries;
  std::uint64_t total_bytes = 0;  // Σ packet_bytes
};

// 编码:blocks 须已按 id 严格递增排序(调用方契约;编码时复核,不满足抛错)。
// 仅读块元数据,不触载荷(发送侧租约在 gather 前取得)。
std::vector<std::byte> encode_directory(
    int src, int dst, std::uint64_t round_seq,
    const std::vector<const compression::CompressedBlock*>& blocks);

// 严格解析:校验 expect_src/expect_dst/round_seq 与帧内一致。
BlockDirectory decode_directory(const std::byte* data, std::size_t len, int expect_src,
                                int expect_dst, std::uint64_t expect_round_seq);

}  // namespace communication
}  // namespace compqsim
