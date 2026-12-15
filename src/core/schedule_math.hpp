// 调度纯算术:executor 分配策略与组号映射(无状态、无 MPI、无设备依赖,
// runtime 调度与 backend 执行上下文共同使用,故置于 core 层)。
//
// executor 只决定计算位置(StageDistribution::holder 回答持有位置,两者
// 可指向同一 rank 但语义不得合并);公式是 StageDistribution 与
// WindowSchedule 的唯一共用实现,保持两类各自语义的转发口径。
#pragma once

#include <cstdint>

namespace compqsim {

// executor 分配策略。kRoundRobin = group mod R(默认);
// kRoundRobinShifted = (group + 1) mod R —— 测试专用:同为窗口内排列,
// 用于证明计算结果与调度公式解耦(经 detail::simulate_spmd 显式参数
// 注入,无进程级全局状态)。
enum class ExecutorPolicy : std::uint8_t {
  kRoundRobin = 0,
  kRoundRobinShifted,
};

// 绝对组号 → executor rank 的唯一公式实现。StageDistribution::holder 与
// WindowSchedule::executor 均转发至此,保持两类各自语义(持有 vs 计算位置)。
inline int executor_rank(std::uint64_t group, int rank_count,
                         ExecutorPolicy policy) noexcept {
  const std::uint64_t shifted = policy == ExecutorPolicy::kRoundRobin ? group : group + 1;
  return static_cast<int>(shifted % static_cast<std::uint64_t>(rank_count));
}

// 本 rank 已执行先行组数(组内偏移基数)。前置条件:executor_rank(group)==本 rank。
// 同 executor ⇔ 同 (group mod R)(shifted 只置换余数类),先行同类组数恰 floor(group/R)。
inline std::uint64_t local_ordinal(std::uint64_t group, int rank_count) noexcept {
  return group / static_cast<std::uint64_t>(rank_count);
}

}  // namespace compqsim
