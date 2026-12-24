// RCL1 块目录(计划 C1):一条有向边 (src->dst) 的块信封目录。
//
// 目录帧(经 MPI 稀疏信封交换承载;每有向边恰一帧):
//   magic 'RCL1' u32 | version u16=1 | flags u16 (互斥的帧格式)
//   src_rank i32 | dst_rank i32 | round_seq u64
//   entry_count u32 | total_bytes u64
//   entries:块信封头(wire_codec_internal 同式:
//     id/representation/format_version/amplitude_count/payload_len/
//     scalar_type/params),顺序按 BlockId 严格递增。
// flags=0 保留原帧。flags=1 时，每个 kZero 信封后跟同几何块数 u8 (1..128)，
// 块数 > 1 再跟正步长 u64。entry_count 仍为展开后的块总数。其他表示不变。
// flags=2 时条目区为 group u64、低位优先的非零位图、依序排列的非零信封。
// flags=3 时只有 group u64，整帧为零。两者均依赖收发双方相同的静态路由。
// total_bytes = Σ(payload_len)(RCCL 数据面仅载荷;信封只存在于本目录)。
// 解析严格校验:魔数/版本/条数/类型/几何(validate_block_meta)/长度和/
// 尾随字节/重复 id/乱序,任一不符抛 std::runtime_error。
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "compression/block_format.hpp"

namespace compqsim {
namespace communication {

inline constexpr std::uint32_t kDirectoryMagic = 0x314C4352u;  // "RCL1"
inline constexpr std::uint16_t kDirectoryVersion = 1;
inline constexpr std::uint16_t kDirectoryBitmap = 2;
inline constexpr std::uint16_t kDirectoryAllZero = 3;

struct DirectoryEntry {
  BlockId id = 0;
  compression::BlockMeta meta;
  std::uint64_t payload_bytes() const noexcept { return meta.payload_len; }
};

struct BlockDirectory {
  int src = -1;
  int dst = -1;
  std::uint64_t round_seq = 0;
  std::vector<DirectoryEntry> entries;
  std::uint64_t total_bytes = 0;  // Σ payload_len(RCCL 边长口径)
};

// Only for complete, identically ordered static routes. The callback enumerates
// all ids synchronously, including zero slots. No dynamic filtering or aliases.
struct StaticDirectoryRoute {
  std::uint64_t group = 0;
  std::uint32_t amplitudes = 0;
  std::uint64_t count = 0;
  std::function<void(const std::function<void(BlockId)>&)> for_ids;
};

// 编码:blocks 须已按 id 严格递增排序(调用方契约;编码时复核,不满足抛错)。
// 仅读块元数据,不触载荷(发送侧租约在 gather 前取得)。
std::vector<std::byte> encode_directory(
    int src, int dst, std::uint64_t round_seq,
    const std::vector<const compression::CompressedBlock*>& blocks,
    const StaticDirectoryRoute* route = nullptr);

// 严格解析:校验 expect_src/expect_dst/round_seq 与帧内一致。
BlockDirectory decode_directory(const std::byte* data, std::size_t len, int expect_src,
                                int expect_dst, std::uint64_t expect_round_seq,
                                const StaticDirectoryRoute* route = nullptr);

}  // namespace communication
}  // namespace compqsim
