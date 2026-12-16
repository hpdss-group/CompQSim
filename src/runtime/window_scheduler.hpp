// WindowScheduler:窗口 executor 分配与窗口切分的纯策略模块。不调用
// MPI、不分配设备资源;相同输入产生相同输出。
//
// 与 StageDistribution 的边界:分布回答"当前哪个 rank 持有哪些块",
// 调度回答"这一轮哪个 rank 计算哪个组";两者可指向同一 rank,但语义
// 不得合并 —— executor 只决定计算位置,不回送旧 owner。
//
// 三条契约:
//   1. 同一窗口的 executor 分配是不可变快照(WindowSchedule 构造后不变);
//   2. 准入缩窗 = 取候选分配的前缀(prefix()),绝不按缩后窗口重算 ——
//      executor 是绝对组号的函数,任意前缀限制不改变任何组的分配,
//      保证准入期内存估算与实际执行一致;
//   3. 每窗口每 executor 至多一组、组号连续推进 ⇒ 全体窗口合并恰执行
//      每组一次(由驱动保证,candidate_count 上限 R 承载"每 executor ≤1")。
#pragma once

#include <cstdint>
#include <stdexcept>

#include "core/schedule_math.hpp"

namespace compqsim {

class WindowSchedule {
 public:
  WindowSchedule() = default;

  WindowSchedule(std::uint64_t first_group, std::uint64_t group_count, int rank_count,
                 ExecutorPolicy policy)
      : first_(first_group),
        count_(group_count),
        rank_count_(rank_count),
        policy_(policy) {}

  std::uint64_t first_group() const noexcept { return first_; }
  std::uint64_t group_count() const noexcept { return count_; }
  std::uint64_t end_group() const noexcept { return first_ + count_; }
  // 绝对组号 → executor rank(对任意组号良定义;窗口内组由驱动保证)。
  int executor(std::uint64_t group) const noexcept {
    return executor_rank(group, rank_count_, policy_);
  }

  // 契约 2:取本快照的前 count 组作为缩窗(executor 分配保持不变)。
  // count > group_count() 为编程误用,取 min 钳制。
  WindowSchedule prefix(std::uint64_t count) const noexcept {
    return WindowSchedule(first_, count < count_ ? count : count_, rank_count_, policy_);
  }

 private:
  std::uint64_t first_ = 0;
  std::uint64_t count_ = 0;
  int rank_count_ = 1;
  ExecutorPolicy policy_ = ExecutorPolicy::kRoundRobin;
};

class WindowScheduler {
 public:
  explicit WindowScheduler(int rank_count, ExecutorPolicy policy = ExecutorPolicy::kRoundRobin)
      : rank_count_(rank_count), policy_(policy) {
    // rank_count < 1 时 executor_rank 的取模为未定义行为(同类守卫见
    // StageDistribution/stage_block_bound),构造期即拒绝。
    if (rank_count < 1)
      throw std::invalid_argument("compqsim: WindowScheduler: rank_count < 1");
  }

  // 候选窗口组数 = min(remaining, R)(每 executor 至多一组)。
  std::uint64_t candidate_count(std::uint64_t remaining_groups) const noexcept {
    const std::uint64_t r = static_cast<std::uint64_t>(rank_count_);
    return remaining_groups < r ? remaining_groups : r;
  }

  // 落定窗口快照;w 为集体准入后的最终组数(≤ candidate_count)。
  WindowSchedule schedule(std::uint64_t cursor, std::uint64_t w) const noexcept {
    return WindowSchedule(cursor, w, rank_count_, policy_);
  }

  // Prioritize the window containing the peak block. On one rank, XOR
  // preserves the locality of every aligned subcube. With peers, rotate
  // whole windows so executors still receive contiguous group numbers.
  std::uint64_t visit_group(std::uint64_t visit, std::uint64_t groups,
                            std::uint64_t peak) const noexcept {
    if (!peak) return visit;
    if (rank_count_ == 1) return visit ^ peak;
    const auto start = peak - peak % rank_count_;
    return (visit + start) % groups;
  }

  int rank_count() const noexcept { return rank_count_; }
  ExecutorPolicy policy() const noexcept { return policy_; }

 private:
  int rank_count_;
  ExecutorPolicy policy_;
};

}  // namespace compqsim
