// BlockPlacement:初始轮转分片映射(值类型)。
//
// 只承载初始化枚举与分片大小:rank 的第 k 个初始块 = rank + k·R,空分片
// 合法(num_blocks < R 时部分 rank 零块)。执行期持有者由
// runtime/distribution.hpp 的 StageDistribution 演进,不再由本类型固定;
// 调度侧的 executor 分配见 runtime/window_scheduler.hpp。
// 分片大小调整时只改本文件与状态装配点。
#pragma once

#include <cstdint>
#include <stdexcept>

#include "core/types.hpp"

namespace compqsim {

class BlockPlacement {
 public:
  BlockPlacement() = default;  // R=1:全部块驻留单一分片(单进程语义)

  // 轮转归属(唯一内置策略);rank_count < 1 抛 std::invalid_argument。
  static BlockPlacement round_robin(int rank_count) {
    if (rank_count < 1) {
      throw std::invalid_argument("compqsim: BlockPlacement: rank_count must be >= 1");
    }
    return BlockPlacement(rank_count);
  }

  int shard_size() const noexcept { return shard_size_; }

  // rank 的第 k 个(0 起)持有块 id = rank + k·R。
  BlockId owned_id(int rank, std::uint64_t k) const noexcept {
    return static_cast<BlockId>(rank) + k * static_cast<std::uint64_t>(shard_size_);
  }

  // rank 在共 total_blocks 块中应持有的块数(可能为 0 —— 空分片)。
  std::uint64_t owned_count(int rank, std::uint64_t total_blocks) const noexcept {
    if (rank < 0 || static_cast<std::uint64_t>(rank) >= total_blocks) {
      return 0;
    }
    return (total_blocks - 1 - static_cast<std::uint64_t>(rank)) /
               static_cast<std::uint64_t>(shard_size_) +
           1;
  }

 private:
  explicit BlockPlacement(int rank_count) : shard_size_(rank_count) {}

  int shard_size_ = 1;
};

}  // namespace compqsim
