// BlockPlacement:BlockId → rank 的分片归属映射(值类型,ADR 0008 §4)。
//
// 职责边界:回答"这是什么逻辑块的 owner / 本地下标 / 某 rank 持有哪些块"。
// 存储(CompressedState)、初始化、结果查询、窗口回送路由统一经本类型
// 取归属 —— 分片策略调整(如所有权迁移)时只改本文件与状态装配点,
// 取模公式不再散落。首版策略 = 固定轮转:owner = id mod R、
// local_index = id / R、owned(rank, k) = rank + k·R;空分片合法
//(num_blocks < R 时部分 rank 零块)。调度侧的 executor 分配不属于归属
//(见 runtime/window_scheduler.hpp),两者不可合并。
#pragma once

#include <cstdint>
#include <stdexcept>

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

  // 权威 owner(固定,不随窗口变化)。
  int owner(BlockId id) const noexcept {
    return static_cast<int>(id % static_cast<std::uint64_t>(shard_size_));
  }

  // owner 侧本地存储下标(vector 下标,无 hash map)。
  std::uint64_t local_index(BlockId id) const noexcept {
    return id / static_cast<std::uint64_t>(shard_size_);
  }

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

  bool owns(int rank, BlockId id) const noexcept { return owner(id) == rank; }

 private:
  explicit BlockPlacement(int rank_count) : shard_size_(rank_count) {}

  int shard_size_ = 1;
};

}  // namespace compqsim
