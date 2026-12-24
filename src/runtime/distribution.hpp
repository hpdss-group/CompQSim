// StageDistribution:块 → 当前持有 rank 的紧凑函数式分布描述(非目录)。
//
// 无固定 Owner 路由的核心:每个逻辑块在任一时刻恰有一个当前持有者;
// 初始分布可直接使用首阶段布局，或轮转(inner 为空、bpg=1 时 holder(b) = b mod R,与历史
// BlockPlacement 同式);Stage s 完成后的分布 = 本 Stage 的组划分 +
// StageSchedule 的 executor 公式(普通或同卡配对,见 schedule_math)。
// 描述携带 (layout, inner, StageSchedule) —— 不物化逐块表,不保存历史调度;
// Result 保存最终分布,空电路即初始分布。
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
// schedule.max_held_groups() * blocks_per_group. The executor never splits
// a group, so this is the exact upper bound used by the numeric
// certificate. For paired schedules max_held_groups() is
// 2 * ceil(pairs / ranks) (see pauli_orbit::decide_stage_schedule, which
// admits pairing whenever group_xor != 0 and pairs >= ranks); the int
// ranks overload below delegates via the ordinary schedule.
inline std::uint64_t stage_block_bound(const StateLayout& layout,
                                       const std::vector<std::uint32_t>& inner,
                                       const StageSchedule& schedule) {
  BlockGroupIterator it(layout, inner);
  if (!schedule.valid() || schedule.group_count != it.group_count())
    throw std::invalid_argument("compqsim: stage_block_bound schedule geometry mismatch");
  const std::uint64_t per_rank = schedule.max_held_groups();
  if (per_rank != 0 &&
      it.blocks_per_group() > std::numeric_limits<std::uint64_t>::max() / per_rank)
    throw std::overflow_error("compqsim: stage block bound overflows");
  return per_rank * it.blocks_per_group();
}

inline std::uint64_t stage_block_bound(const StateLayout& layout,
                                       const std::vector<std::uint32_t>& inner, int ranks) {
  if (ranks < 1) throw std::invalid_argument("compqsim: stage_block_bound ranks < 1");
  BlockGroupIterator it(layout, inner);
  return stage_block_bound(
      layout, inner,
      ordinary_stage_schedule(it.group_count(), ranks, ExecutorPolicy::kRoundRobin));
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

  // inner 为空 + 普通调度 ⇒ 初始轮转分布(holder(b) = b mod R)。调度描述的
  // 组数必须与迭代器一致,rank 数必须一致,否则描述自相矛盾。
  StageDistribution(const StateLayout& layout, std::vector<std::uint32_t> inner,
                    StageSchedule schedule)
      : iter_(std::make_unique<BlockGroupIterator>(layout, std::move(inner))),
        schedule_(schedule) {
    if (!schedule_.valid() || schedule_.group_count != iter_->group_count())
      throw std::invalid_argument("compqsim: StageDistribution schedule geometry mismatch");
  }

  // 静态工厂:初始轮转分布(owner(b) = b mod R)。
  static StageDistribution initial(const StateLayout& layout, int rank_count) {
    BlockGroupIterator it(layout, {});
    return StageDistribution(
        layout, {}, ordinary_stage_schedule(it.group_count(), rank_count,
                                            ExecutorPolicy::kRoundRobin));
  }

  // 当前持有者:executor(locate(b).group);绝对组号函数,与窗口无关。
  int holder(BlockId id) const {
    const std::uint64_t group = iter_->locate(id).group;
    return schedule_.executor(group);
  }

  // rank 应持有的块数(空分片合法):持有组数 × 每组块数。
  std::uint64_t held_count(int rank) const {
    return schedule_.held_groups(rank) * iter_->blocks_per_group();
  }

  // Inverse of local_ordinal. Both members of a pair share the same rank,
  // including in the final partial window.
  std::uint64_t local_group(int rank, std::uint64_t ordinal) const {
    if (ordinal >= schedule_.held_groups(rank))
      throw std::out_of_range("stage distribution: group outside local shard");
    const auto unit = schedule_.pair ? ordinal / 2 : ordinal;
    const auto visit = unit * schedule_.ranks + schedule_.canonical_slot(rank);
    const auto index = schedule_.unit_at(visit);
    if (!schedule_.pair) return index;
    return schedule_.rep_group(index) ^ ((ordinal & 1) ? schedule_.group_xor : 0);
  }

  const StageSchedule& schedule() const noexcept { return schedule_; }
  const BlockGroupIterator& iterator() const noexcept { return *iter_; }

 private:
  std::unique_ptr<BlockGroupIterator> iter_;  // 唯一指针:迭代器不可默认构造
  StageSchedule schedule_;
};

}  // namespace compqsim
