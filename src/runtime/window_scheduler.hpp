// WindowScheduler:窗口 executor 分配与窗口切分的纯策略模块(ADR 0008 §6
// 的策略收敛点)。不调用 MPI、不分配设备资源;相同输入产生相同输出。
//
// 与 BlockPlacement 的边界:placement 回答"块的权威 owner 是谁"(持久),
// 调度回答"这一轮哪个 rank 计算哪个组"(瞬态);两者可指向同一 rank,
// 但语义不得合并 —— 固定回送仍按 owner 路由,executor 只决定计算位置。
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

namespace compqsim {

// executor 分配策略。kRoundRobin = group mod R(默认,ADR 0008 §6);
// kRoundRobinShifted = (group + 1) mod R —— 测试专用:同为窗口内排列,
// 用于证明计算结果与调度公式解耦(经 detail::simulate_spmd 显式参数
// 注入,无进程级全局状态)。
enum class ExecutorPolicy : std::uint8_t {
  kRoundRobin = 0,
  kRoundRobinShifted,
};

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
  int rank_count() const noexcept { return rank_count_; }

  // 绝对组号 → executor rank(对任意组号良定义;窗口内组由驱动保证)。
  int executor(std::uint64_t group) const noexcept {
    const std::uint64_t shifted =
        policy_ == ExecutorPolicy::kRoundRobin ? group : group + 1;
    return static_cast<int>(shifted % static_cast<std::uint64_t>(rank_count_));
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
      : rank_count_(rank_count), policy_(policy) {}

  // 候选窗口组数 = min(remaining, R)(每 executor 至多一组)。
  std::uint64_t candidate_count(std::uint64_t remaining_groups) const noexcept {
    const std::uint64_t r = static_cast<std::uint64_t>(rank_count_);
    return remaining_groups < r ? remaining_groups : r;
  }

  // 落定窗口快照;w 为集体准入后的最终组数(≤ candidate_count)。
  WindowSchedule schedule(std::uint64_t cursor, std::uint64_t w) const noexcept {
    return WindowSchedule(cursor, w, rank_count_, policy_);
  }

  ExecutorPolicy policy() const noexcept { return policy_; }
  int rank_count() const noexcept { return rank_count_; }

 private:
  int rank_count_;
  ExecutorPolicy policy_;
};

}  // namespace compqsim
