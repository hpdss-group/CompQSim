#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/layout.hpp"
#include "core/schedule_math.hpp"
#include "frontend/gate_catalog.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim::pauli_orbit {

// Operator convention: i^phase X^flip Z^parity, with the +1 sector selected.
struct Mask {
  std::uint64_t flip = 0;
  std::uint64_t parity = 0;
  unsigned phase = 0;
  bool known = false;
};

inline bool transport(Mask& mask, const GateOp& gate) {
  const auto bit = std::uint64_t{1} << gate.qubits[0];
  const bool x = (mask.flip & bit) != 0;
  const bool z = (mask.parity & bit) != 0;
  const auto hadamard = [&](std::uint64_t qbit) {
    const bool qx = (mask.flip & qbit) != 0;
    const bool qz = (mask.parity & qbit) != 0;
    if (qx && qz) mask.phase ^= 2;
    if (qx != qz) {
      mask.flip ^= qbit;
      mask.parity ^= qbit;
    }
  };
  switch (gate.type) {
    case GateType::H:
      hadamard(bit);
      return true;
    case GateType::CX: {
      const auto target = std::uint64_t{1} << gate.qubits[1];
      if (x) mask.flip ^= target;
      if (mask.parity & target) mask.parity ^= bit;
      return true;
    }
    case GateType::CZ: {
      // CZ == H(b) CX(a,b) H(b) by definition; composing the three
      // transports gives the closed form (flip unchanged, parity_a ^= x_b,
      // parity_b ^= x_a) plus the H-bracket phase terms, which a direct
      // generator rule would have to reproduce sector by sector.
      const auto target = std::uint64_t{1} << gate.qubits[1];
      hadamard(target);
      if (mask.flip & bit) mask.flip ^= target;
      if (mask.parity & target) mask.parity ^= bit;
      hadamard(target);
      return true;
    }
    case GateType::SWAP: {
      // A permutation: flip/parity bits simply exchange places.
      const auto target = std::uint64_t{1} << gate.qubits[1];
      if (x != ((mask.flip & target) != 0)) mask.flip ^= bit | target;
      if (z != ((mask.parity & target) != 0)) mask.parity ^= bit | target;
      return true;
    }
    case GateType::X:
      if (z) mask.phase ^= 2;
      return true;
    case GateType::Y:
      if (x != z) mask.phase ^= 2;
      return true;
    case GateType::Z:
      if (x) mask.phase ^= 2;
      return true;
    case GateType::I:
      return true;
    case GateType::RX:
      return !z || gate.params[0] == 0.;
    case GateType::RY:
      return x == z || gate.params[0] == 0.;
    case GateType::RZ:
    case GateType::P:
      return !x || gate.params[0] == 0.;
    case GateType::U3: {
      if (gate.params[0] == frontend::kPi / 2 && gate.params[1] == 0. &&
          gate.params[2] == frontend::kPi) {
        hadamard(bit);
        return true;
      }
      return false;
    }
    default:
      return false;
  }
}

inline std::vector<Mask> stage_masks(const Circuit& circuit, const ExecutionPlan& plan) {
  if (!circuit.num_qubits || circuit.num_qubits > kMaxQubits || circuit.num_qubits != plan.layout.num_qubits)
    throw std::invalid_argument("Pauli orbit probe requires valid qubits and matching plan geometry");
  Mask mask{0, (std::uint64_t{1} << circuit.num_qubits) - 1, 0, true};
  std::vector<Mask> result;
  result.reserve(plan.stages.size());
  std::size_t gate = 0;
  for (const Stage& stage : plan.stages) {
    if (stage.last_op < gate || stage.last_op > circuit.ops.size())
      throw std::logic_error("Pauli orbit probe received invalid native gate cuts");
    for (; gate < stage.last_op && mask.known; ++gate) mask.known = transport(mask, circuit.ops[gate]);
    result.push_back(mask);
  }
  return result;
}

// Stage-local orbit decomposition (group/slot/in-block XOR plus the highest
// group XOR bit). Shared by execution scheduling and workspace estimation so
// both see exactly the same partner geometry.
struct OrbitXorLocation {
  std::uint64_t group_xor = 0;
  std::uint64_t slot_xor = 0;
  std::uint64_t local_xor = 0;
  std::uint64_t group_pivot = 0;
};

inline OrbitXorLocation locate_orbit_xor(const BlockGroupIterator& groups,
                                         std::uint64_t amplitude_flip) {
  const auto& layout = groups.layout();
  if (amplitude_flip >= (std::uint64_t{1} << layout.num_qubits))
    throw std::invalid_argument("compqsim: orbit flip is outside the stage layout");
  const auto location = groups.locate(amplitude_flip >> layout.block_qubits);
  OrbitXorLocation result;
  result.group_xor = location.group;
  result.slot_xor = location.slot;
  result.local_xor = amplitude_flip & (layout.block_amplitudes() - 1);
  for (auto bits = result.group_xor; bits; bits >>= 1)
    result.group_pivot = result.group_pivot ? result.group_pivot << 1 : 1;
  return result;
}

inline OrbitXorLocation locate_orbit_xor(const StateLayout& layout,
                                         const std::vector<std::uint32_t>& inner,
                                         std::uint64_t amplitude_flip) {
  const BlockGroupIterator groups(layout, inner);
  return locate_orbit_xor(groups, amplitude_flip);
}

// 一阶段的调度决策:StageSchedule(执行几何)与 Trial 参数(slot/local/block
// XOR)。唯一资格谓词由驱动(实际执行)、上下文规划(预留)与后端 Trial 共用:
// pair_allowed 表示本阶段允许有损 Trial(驱动传 NativeLossy;规划传保守真)。
// 配对资格:跨组分量非零、配对数不少于 rank 数(否则必有 rank 全程闲置);
// 不受 ceil(groups/R) 普通界限制,stage_block_bound 按配对实际持有上界
// 2 * ceil(pairs / R) * blocks_per_group 给出数值证书 Bmax。
// 不合格时 schedule 为普通调度且本阶段不建跨组 Alias;组内 partner
// (group_xor==0、slot_xor!=0)走普通窗口 + Trial,不需跨组重排。
// 提交后于非末阶段同样成立:后续阶段按既有 Alias 解码路径消费(本地读由
// SourceRetirement 门限、远端 owner 阶段起始取包并缓存),无需阶段位置门。
struct StageScheduleDecision {
  StageSchedule schedule;
  std::uint64_t slot_xor = 0;
  std::uint64_t local_xor = 0;
  std::uint64_t block_xor = 0;  // flip >> b(块级 XOR,定位 owner 块)
  bool trial_active = false;
};

inline StageScheduleDecision decide_stage_schedule(
    const StateLayout& layout, const std::vector<std::uint32_t>& inner,
    const Mask& mask, int rank_count, ExecutorPolicy policy, bool pair_allowed,
    const std::shared_ptr<const ClusterTopology>& topology = nullptr,
    bool allow_hierarchical = false,
    PlacementMode placement = PlacementMode::kFlat) {
  if (rank_count < 1)
    throw std::invalid_argument("compqsim: stage schedule ranks < 1");
  const BlockGroupIterator groups(layout, inner);
  StageScheduleDecision result;
  result.schedule.group_count = groups.group_count();
  result.schedule.ranks = rank_count;
  result.schedule.shift = policy == ExecutorPolicy::kRoundRobinShifted ? 1 : 0;
  if (mask.known && mask.flip &&
      inner.size() < std::numeric_limits<unsigned>::digits) {
    const auto location = locate_orbit_xor(groups, mask.flip);
    result.slot_xor = location.slot_xor;
    result.local_xor = location.local_xor;
    result.block_xor = mask.flip >> layout.block_qubits;
    const auto groups_count = groups.group_count();
    const auto pairs = groups_count / 2;
    const auto ranks = static_cast<std::uint64_t>(rank_count);
    const bool pair = pair_allowed && location.group_xor != 0 && pairs >= ranks;
    result.schedule.pair = pair;
    if (pair) {
      result.schedule.group_xor = location.group_xor;
      result.schedule.pivot = location.group_pivot;
    }
    result.trial_active =
        pair_allowed && (pair || (location.group_xor == 0 && location.slot_xor != 0));
  }
  const std::uint64_t units =
      result.schedule.pair ? result.schedule.pairs() : result.schedule.group_count;
  const PlacementMode requested =
      placement != PlacementMode::kFlat
          ? placement
          : (allow_hierarchical ? PlacementMode::kNodeContiguous : PlacementMode::kFlat);
  if (units >= static_cast<std::uint64_t>(rank_count) && rank_count > 1) {
    if (requested == PlacementMode::kRankContiguous) {
      result.schedule.placement = PlacementMode::kRankContiguous;
      result.schedule.hierarchical = true;
      if (topology && topology->ranks == rank_count) result.schedule.topology = topology;
    } else if (requested == PlacementMode::kNodeContiguous && topology &&
               topology->multi_node() && topology->ranks == rank_count) {
      result.schedule.placement = PlacementMode::kNodeContiguous;
      result.schedule.hierarchical = true;
      result.schedule.topology = topology;
    }
  }
  return result;
}

// HIP-free alias workspace requirement shared by schedule_cost and context_planning.
struct AliasWorkspaceRequirement {
  std::size_t slots = 0;           // max trial group slots (metadata/reduction)
  std::size_t storage_blocks = 0;  // owner decode/snapshot buffer blocks
  bool owner_snapshot = false;
  std::size_t reload_blocks = 0;
};

inline AliasWorkspaceRequirement alias_workspace_requirement(
    const ExecutionPlan& plan, const WorkspaceShape& workspace, std::size_t rank_count,
    const std::vector<Mask>* orbit_masks, std::size_t scratch_blocks = 1) {
  AliasWorkspaceRequirement requirement;
  const auto b = plan.layout.block_qubits;
  const std::size_t max_slots = std::size_t{1} << (workspace.qubits - b);
  if (orbit_masks == nullptr) {
    requirement.slots = max_slots;
    requirement.owner_snapshot = rank_count >= 1 && workspace.max_groups / 2 >= rank_count;
    requirement.storage_blocks = requirement.owner_snapshot ? max_slots : 0;
    requirement.reload_blocks = max_slots;
    return requirement;
  }
  std::size_t first_alias_stage = plan.stages.size();
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const Mask mask = si < orbit_masks->size() ? (*orbit_masks)[si] : Mask{};
    const auto decision = decide_stage_schedule(
        plan.layout, plan.stages[si].inner, mask, static_cast<int>(rank_count),
        ExecutorPolicy::kRoundRobin, true);
    const std::size_t blocks_per_group = std::size_t{1} << plan.stages[si].inner.size();
    if (decision.trial_active) {
      requirement.slots = std::max(requirement.slots, blocks_per_group);
      const bool full = decision.schedule.pair;
      requirement.storage_blocks = std::max(
          requirement.storage_blocks,
          full ? blocks_per_group : std::min(blocks_per_group, scratch_blocks));
      requirement.owner_snapshot = requirement.owner_snapshot || full;
      first_alias_stage = std::min(first_alias_stage, si);
    }
  }
  if (first_alias_stage < plan.stages.size()) {
    for (std::size_t si = first_alias_stage + 1; si < plan.stages.size(); ++si) {
      requirement.reload_blocks = std::max(
          requirement.reload_blocks, std::size_t{1} << plan.stages[si].inner.size());
    }
  }
  return requirement;
}

}  // namespace compqsim::pauli_orbit
