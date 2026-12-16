// StageDistribution:块 → 当前持有 rank 的紧凑函数式分布描述(非目录)。
//
// 无固定 Owner 路由的核心:每个逻辑块在任一时刻恰有一个当前持有者;
// 初始分布 = 轮转(inner 为空:holder(b) = b mod R,与历史 BlockPlacement
// 同式);Stage s 完成后的分布 = 本 Stage 的组划分 + executor 公式:
//   holder(b) = executor_s(group_s(b))
// 描述只携带 (layout, inner, R, policy) —— 不物化逐块表,不保存历史
// 调度;Result 保存最终分布,空电路即初始分布。
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/layout.hpp"
#include "core/schedule_math.hpp"

namespace compqsim {

// Per-stage upper bound on the blocks any single rank can hold:
// ceil(group_count / ranks) * blocks_per_group. The executor never splits a
// group, so this is the exact upper bound used by the numeric certificate.
inline std::uint64_t stage_block_bound(const StateLayout& layout,
                                       const std::vector<std::uint32_t>& inner, int ranks) {
  if (ranks < 1) throw std::invalid_argument("compqsim: stage_block_bound ranks < 1");
  BlockGroupIterator it(layout, inner);
  const std::uint64_t groups = it.group_count();
  const std::uint64_t per_rank =
      (groups + static_cast<std::uint64_t>(ranks) - 1) / static_cast<std::uint64_t>(ranks);
  if (per_rank != 0 && it.blocks_per_group() >
                           std::numeric_limits<std::uint64_t>::max() / per_rank)
    throw std::overflow_error("compqsim: stage block bound overflows");
  return per_rank * it.blocks_per_group();
}

class StageDistribution {
 public:
  // 空描述(未执行任何 Stage 前的占位;holder 调用为编程误用)。
  StageDistribution() = default;
  // 迭代器不可默认构造 → 经唯一指针持有;移动语义显式缺省。
  StageDistribution(StageDistribution&&) noexcept = default;
  StageDistribution& operator=(StageDistribution&&) noexcept = default;
  StageDistribution(const StageDistribution&) = delete;
  StageDistribution& operator=(const StageDistribution&) = delete;

  // inner 为空 ⇒ 初始轮转分布(holder(b) = b mod R)。
  StageDistribution(const StateLayout& layout, std::vector<std::uint32_t> inner,
                    int rank_count, ExecutorPolicy policy)
      : iter_(std::make_unique<BlockGroupIterator>(layout, std::move(inner))),
        rank_count_(rank_count),
        policy_(policy) {
    if (rank_count < 1) {
      throw std::invalid_argument("compqsim: StageDistribution: rank_count < 1");
    }
  }

  // 静态工厂:初始轮转分布(owner(b) = b mod R)。
  static StageDistribution initial(const StateLayout& layout, int rank_count) {
    return StageDistribution(layout, {}, rank_count, ExecutorPolicy::kRoundRobin);
  }

  // 当前持有者:executor(locate(b).group);绝对组号函数,与窗口无关。
  int holder(BlockId id) const {
    const std::uint64_t group = iter_->locate(id).group;
    return executor_rank(group, rank_count_, policy_);
  }

  // Invert local_ordinal for the rank-local quality array. The outer
  // executor residue depends on the same policy as holder().
  BlockId block_at(int rank, std::uint64_t index) const {
    if (index >= held_count(rank))
      throw std::out_of_range("compqsim: local block ordinal outside this shard");
    const auto slots = iter_->blocks_per_group();
    const auto group = index / slots * rank_count_ + residue(rank);
    return iter_->block_id(group, index % slots);
  }

  // rank 应持有的块数(空分片合法):持有组数 × 每组块数。
  std::uint64_t held_count(int rank) const {
    if (rank < 0 || rank >= rank_count_) return 0;
    const auto ranks = static_cast<std::uint64_t>(rank_count_);
    const auto groups = iter_->group_count();
    const auto owned_groups = groups / ranks + (residue(rank) < groups % ranks);
    return owned_groups * iter_->blocks_per_group();
  }

 private:
  std::uint64_t residue(int rank) const noexcept {
    const auto shift = executor_rank(0, rank_count_, policy_);
    return (std::uint64_t(rank) + rank_count_ - shift) % rank_count_;
  }
  std::unique_ptr<BlockGroupIterator> iter_;  // 唯一指针:迭代器不可默认构造
  int rank_count_ = 1;
  ExecutorPolicy policy_ = ExecutorPolicy::kRoundRobin;
};

}  // namespace compqsim
