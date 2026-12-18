// 调度纯算术:executor 分配策略与组号映射(无状态、无 MPI、无设备依赖,
// runtime 调度与 backend 执行上下文共同使用,故置于 core 层)。
//
// executor 只决定计算位置(StageDistribution::holder 回答持有位置,两者
// 可指向同一 rank 但语义不得合并);StageSchedule 是组→执行位置、访问序、
// 质量切片与持有量的唯一描述。普通调度 executor=(group+shift)%R、访问序
// 物理序;配对调度去掉 pivot 位得连续 pair_index,executor=(pair+shift)%R,
// 访问序按每 R 个配对分块(先代表组、后配对组),使代表组与配对组同卡且
// 同一 rank 上代表紧跟其配对(快照生命周期)。shift 仅来自测试注入的
// ExecutorPolicy(生产恒 0),不改变残差类与切片公式。
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace compqsim {

// executor 分配策略。kRoundRobin = group mod R(默认);
// kRoundRobinShifted = (group + 1) mod R —— 测试专用:同为窗口内排列,
// 用于证明计算结果与调度公式解耦(经 detail::simulate_spmd 显式参数
// 注入,无进程级全局状态)。
enum class ExecutorPolicy : std::uint8_t {
  kRoundRobin = 0,
  kRoundRobinShifted,
};

// 一阶段的组调度描述(按值持有,约 40 字节):普通或配对,由
// pauli_orbit::decide_stage_schedule 依据 mask 与资格式一次性确定。
struct StageSchedule {
  std::uint64_t group_count = 0;
  std::uint64_t group_xor = 0;
  std::uint64_t pivot = 0;  // group_xor 最高置位值;无配对时 0
  int ranks = 0;
  int shift = 0;
  bool pair = false;

  bool valid() const noexcept { return ranks >= 1 && group_count >= 1; }

  std::uint64_t pairs() const noexcept { return group_count / 2; }

  // 去掉 pivot 位:低位不变、高位右移一位。配对组先规范化到代表组
  // (mate 的低位被 group_xor 低位翻转,直接去位会错位),普通调度恒等。
  std::uint64_t pair_index(std::uint64_t group) const noexcept {
    if (!pivot) return group;
    const std::uint64_t canon = is_mate(group) ? (group ^ group_xor) : group;
    const auto below = pivot - 1;
    return (canon & below) | ((canon & ~(pivot | below)) >> 1);
  }

  bool is_mate(std::uint64_t group) const noexcept {
    return pair && pivot && (group & pivot);
  }

  std::uint64_t rep_group(std::uint64_t pair_idx) const noexcept {
    if (!pivot) return pair_idx;
    const auto below = pivot - 1;
    return (pair_idx & below) | ((pair_idx & ~below) << 1);
  }

  int executor(std::uint64_t group) const noexcept {
    const std::uint64_t base = pair ? pair_index(group) : group;
    return static_cast<int>((base + static_cast<std::uint64_t>(shift)) %
                            static_cast<std::uint64_t>(ranks));
  }

  // 访问序第 visit 个物理组。配对:chunk=[cR,(c+1)R) 的代表依次、配对依次。
  std::uint64_t group_at(std::uint64_t visit) const {
    if (visit >= group_count)
      throw std::out_of_range("compqsim: stage schedule visit is outside the stage");
    if (!pair) return visit;
    const auto chunk_pairs = static_cast<std::uint64_t>(ranks);
    const auto npairs = pairs();
    const auto chunk = visit / (2 * chunk_pairs);
    const auto offset = visit - 2 * chunk * chunk_pairs;
    const auto len = std::min(chunk_pairs, npairs - chunk * chunk_pairs);
    const auto pair_idx = chunk * chunk_pairs + (offset < len ? offset : offset - len);
    const auto rep = rep_group(pair_idx);
    return offset < len ? rep : (rep ^ group_xor);
  }

  // group_at 的 O(1) 逆映射:物理组号 → 访问序位置。
  std::uint64_t visit_index(std::uint64_t group) const {
    if (group >= group_count)
      throw std::out_of_range("compqsim: stage schedule group is outside the stage");
    if (!pair) return group;
    const auto chunk_pairs = static_cast<std::uint64_t>(ranks);
    const auto npairs = pairs();
    const auto pair_idx = pair_index(group);
    const auto chunk = pair_idx / chunk_pairs;
    const auto len = std::min(chunk_pairs, npairs - chunk * chunk_pairs);
    const auto pos = pair_idx - chunk * chunk_pairs;
    return 2 * chunk * chunk_pairs + pos + (is_mate(group) ? len : 0);
  }

  // 自 cursor 起至当前阶段(代表/配对)边界的剩余组数。
  std::uint64_t phase_remaining(std::uint64_t cursor) const noexcept {
    if (cursor >= group_count) return 0;
    if (!pair) return group_count - cursor;
    const auto chunk_pairs = static_cast<std::uint64_t>(ranks);
    const auto npairs = pairs();
    const auto chunk = cursor / (2 * chunk_pairs);
    const auto offset = cursor - 2 * chunk * chunk_pairs;
    const auto len = std::min(chunk_pairs, npairs - chunk * chunk_pairs);
    return offset < len ? (len - offset) : (2 * len - offset);
  }

  std::uint64_t candidate_count(std::uint64_t cursor) const noexcept {
    return std::min<std::uint64_t>(static_cast<std::uint64_t>(ranks),
                                   phase_remaining(cursor));
  }

  // 本 rank 持有组数(非块数)。
  std::uint64_t held_groups(int rank) const noexcept {
    if (rank < 0 || rank >= ranks) return 0;
    const auto r = static_cast<std::uint64_t>(ranks);
    const auto residue = (static_cast<std::uint64_t>(rank) + r -
                          static_cast<std::uint64_t>(shift) % r) %
                         r;
    if (!pair) {
      return group_count / r + (residue < group_count % r ? 1 : 0);
    }
    const auto npairs = pairs();
    return 2 * (npairs / r + (residue < npairs % r ? 1 : 0));
  }

  // 所有 rank 持有组数的上界:普通调度为 ceil(group_count / R);
  // 配对调度为 2 * ceil(pairs / R)(与 held_groups(rank) 上界一致)。
  std::uint64_t max_held_groups() const noexcept {
    if (ranks < 1 || group_count == 0) return 0;
    const auto r = static_cast<std::uint64_t>(ranks);
    if (!pair) return (group_count + r - 1) / r;
    const auto npairs = pairs();
    return 2 * ((npairs + r - 1) / r);
  }

  // 本 rank 的先行组序号(质量切片下标基数):普通为同残差类先行数=floor(g/R)
  // (与 shift 无关);配对为 2*(已完成先行 chunk 数)+phase。
  std::uint64_t local_ordinal(std::uint64_t group) const noexcept {
    if (pair) {
      return 2 * (pair_index(group) / static_cast<std::uint64_t>(ranks)) +
             (is_mate(group) ? 1 : 0);
    }
    return group / static_cast<std::uint64_t>(ranks);
  }
};

inline StageSchedule ordinary_stage_schedule(std::uint64_t group_count, int ranks,
                                             ExecutorPolicy policy) noexcept {
  StageSchedule schedule;
  schedule.group_count = group_count;
  schedule.ranks = ranks;
  schedule.shift = policy == ExecutorPolicy::kRoundRobinShifted ? 1 : 0;
  return schedule;
}

}  // namespace compqsim
