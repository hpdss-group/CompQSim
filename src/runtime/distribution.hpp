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
#include <memory>
#include <stdexcept>
#include <vector>

#include "core/layout.hpp"
#include "runtime/window_scheduler.hpp"

namespace compqsim {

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
    const std::uint64_t group = iterator().locate(id).group;
    const std::uint64_t shifted =
        policy_ == ExecutorPolicy::kRoundRobin ? group : group + 1;
    return static_cast<int>(shifted % static_cast<std::uint64_t>(rank_count_));
  }

  // rank 应持有的块数(空分片合法):持有组数 × 每组块数。
  std::uint64_t held_count(int rank) const {
    std::uint64_t groups = 0;
    for (std::uint64_t g = 0; g < iterator().group_count(); ++g) {
      const std::uint64_t shifted =
          policy_ == ExecutorPolicy::kRoundRobin ? g : g + 1;
      if (static_cast<int>(shifted % static_cast<std::uint64_t>(rank_count_)) == rank) {
        ++groups;
      }
    }
    return groups * iterator().blocks_per_group();
  }

  const BlockGroupIterator& iterator() const noexcept { return *iter_; }
  int rank_count() const noexcept { return rank_count_; }
  ExecutorPolicy policy() const noexcept { return policy_; }

 private:
  std::unique_ptr<BlockGroupIterator> iter_;  // 唯一指针:迭代器不可默认构造
  int rank_count_ = 1;
  ExecutorPolicy policy_ = ExecutorPolicy::kRoundRobin;
};

}  // namespace compqsim
