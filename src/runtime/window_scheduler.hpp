// WindowScheduler:窗口 executor 分配与窗口切分的纯策略模块。不调用
// MPI、不分配设备资源;相同输入产生相同输出。
//
// 与 StageDistribution 的边界:分布回答"当前哪个 rank 持有哪些块",
// 调度回答"这一轮哪个 rank 计算哪个组";两者共用同一份 StageSchedule
// 描述,但语义不得合并 —— executor 只决定计算位置,不回送旧 owner。
//
// 三条契约:
//   1. 同一窗口的 executor 分配是不可变快照(WindowSchedule 按值持有
//      StageSchedule,构造后不变);
//   2. 准入缩窗 = 取窗口访问序列的前缀(prefix),绝不按缩后窗口重算 ——
//      executor 是绝对组号的函数,任意前缀限制不改变任何组的分配;
//   3. 每窗口每 executor 至多一组:候选宽度由 StageSchedule 按阶段边界
//      (代表/配对相位)封顶,相位内的组 executor 互异;全体窗口按访问序
//      推进恰执行每组一次(由驱动以 cursor 保证)。
#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>

#include "core/schedule_math.hpp"

namespace compqsim {

class WindowSchedule {
 public:
  WindowSchedule() = default;

  WindowSchedule(StageSchedule schedule, std::uint64_t visit_begin,
                 std::uint64_t group_count) noexcept
      : schedule_(schedule), visit_begin_(visit_begin), count_(group_count) {}

  const StageSchedule& schedule() const noexcept { return schedule_; }
  std::uint64_t visit_begin() const noexcept { return visit_begin_; }
  std::uint64_t group_count() const noexcept { return count_; }
  std::uint64_t visit_end() const noexcept { return visit_begin_ + count_; }

  // 窗内第 i 个访问位置的物理组号与 executor(i < count 为调用方纪律)。
  std::uint64_t group_at(std::uint64_t i) const {
    return schedule_.group_at(visit_begin_ + i);
  }
  int executor_at(std::uint64_t i) const { return schedule_.executor(group_at(i)); }
  // 绝对组号 → executor rank(对任意组号良定义;窗口内组由驱动保证)。
  int executor(std::uint64_t group) const noexcept { return schedule_.executor(group); }
  std::uint64_t first_group() const { return schedule_.group_at(visit_begin_); }

  // 窗内由 rank 执行的唯一位置与物理组号(O(1) 计算,不在窗内返回 nullopt):
  // 窗口绝不跨越 StageSchedule 相位边界,相位内相邻组 executor 按 (rank+1)%R 递增。
  std::optional<std::uint64_t> local_index(int rank) const noexcept {
    if (count_ == 0 || rank < 0 || rank >= schedule_.ranks) return std::nullopt;
    const int base = executor_at(0);
    const auto r = static_cast<std::uint64_t>(schedule_.ranks);
    const auto s = static_cast<std::uint64_t>(schedule_.canonical_slot(rank));
    const auto base_s = static_cast<std::uint64_t>(schedule_.canonical_slot(base));
    const auto delta = (s + r - base_s) % r;
    return delta < count_ ? std::optional<std::uint64_t>(delta) : std::nullopt;
  }
  std::optional<std::uint64_t> local_group(int rank) const {
    const auto idx = local_index(rank);
    return idx ? std::optional<std::uint64_t>(group_at(*idx)) : std::nullopt;
  }

  // 契约 2:取本快照的前 count 个访问位置作为缩窗(executor 分配保持不变,
  // 且仍在原阶段相位内)。count > group_count() 为编程误用,取 min 钳制。
  WindowSchedule prefix(std::uint64_t count) const noexcept {
    return WindowSchedule(schedule_, visit_begin_,
                          count < count_ ? count : count_);
  }

 private:
  StageSchedule schedule_;
  std::uint64_t visit_begin_ = 0;
  std::uint64_t count_ = 0;
};

class WindowScheduler {
 public:
  explicit WindowScheduler(int rank_count, ExecutorPolicy policy = ExecutorPolicy::kRoundRobin)
      : rank_count_(rank_count), policy_(policy) {
    // rank_count < 1 时 executor 取模为未定义行为,构造期即拒绝。
    if (rank_count < 1)
      throw std::invalid_argument("compqsim: WindowScheduler: rank_count < 1");
  }

  // 候选窗口宽 = min(R, 本相位剩余)(每 executor 至多一组且不跨相位边界)。
  std::uint64_t candidate_count(const StageSchedule& schedule,
                                std::uint64_t cursor) const noexcept {
    return schedule.candidate_count(cursor);
  }

  // 落定窗口快照;w 为集体准入后的最终宽度(≤ candidate_count,调用方纪律,
  // 与历史语义一致:schedule 不钳制,仅 prefix 钳制)。
  WindowSchedule schedule(const StageSchedule& stage_schedule, std::uint64_t cursor,
                          std::uint64_t w) const {
    if (stage_schedule.ranks != rank_count_)
      throw std::invalid_argument("compqsim: WindowScheduler schedule rank mismatch");
    return WindowSchedule(stage_schedule, cursor, w);
  }

  int rank_count() const noexcept { return rank_count_; }
  ExecutorPolicy policy() const noexcept { return policy_; }

 private:
  int rank_count_;
  ExecutorPolicy policy_;
};

}  // namespace compqsim
