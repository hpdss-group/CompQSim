#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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
// XOR)。StageScheduleDecision 定义在公共契约层(execution_plan.hpp),由
// ExecutionPlan 直接持有,规划/成本/预留/摘要/驱动共享同一份决策。
using ::compqsim::AliasMode;
using ::compqsim::StageScheduleDecision;

inline StageScheduleDecision decide_stage_schedule(
    const StateLayout& layout, const std::vector<std::uint32_t>& inner,
    const Mask& mask, int rank_count, ExecutorPolicy policy,
    AliasMode mode, const std::shared_ptr<const ClusterTopology>& topology = nullptr,
    PlacementMode placement = PlacementMode::kFlat) {
  if (rank_count < 1)
    throw std::invalid_argument("compqsim: stage schedule ranks < 1");
  const BlockGroupIterator groups(layout, inner);
  StageScheduleDecision result;
  result.schedule.group_count = groups.group_count();
  result.schedule.ranks = rank_count;
  result.schedule.shift = policy == ExecutorPolicy::kRoundRobinShifted ? 1 : 0;
  const bool alias_allowed = mode != AliasMode::kOff;
  if (mask.known && mask.flip &&
      inner.size() < std::numeric_limits<unsigned>::digits) {
    const auto location = locate_orbit_xor(groups, mask.flip);
    result.slot_xor = location.slot_xor;
    result.local_xor = location.local_xor;
    result.block_xor = mask.flip >> layout.block_qubits;
    const auto groups_count = groups.group_count();
    const auto pairs = groups_count / 2;
    const auto ranks = static_cast<std::uint64_t>(rank_count);
    const bool pair = alias_allowed && mode == AliasMode::kFull &&
                      location.group_xor != 0 && pairs >= ranks;
    result.schedule.pair = pair;
    if (pair) {
      result.schedule.group_xor = location.group_xor;
      result.schedule.pivot = location.group_pivot;
    }
    result.trial_active =
        alias_allowed &&
        (pair || (location.group_xor == 0 && location.slot_xor != 0));
  }
  const std::uint64_t units =
      result.schedule.pair ? result.schedule.pairs() : result.schedule.group_count;
  if (units >= static_cast<std::uint64_t>(rank_count) && rank_count > 1) {
    if (placement == PlacementMode::kRankContiguous) {
      result.schedule.placement = PlacementMode::kRankContiguous;
      if (topology && topology->ranks == rank_count) result.schedule.topology = topology;
    } else if (placement == PlacementMode::kNodeContiguous && topology &&
               topology->multi_node() && topology->ranks == rank_count) {
      result.schedule.placement = PlacementMode::kNodeContiguous;
      result.schedule.topology = topology;
    }
  }
  return result;
}

namespace detail {

inline unsigned ceil_log2_u(unsigned value) noexcept {
  unsigned k = 0;
  for (unsigned n = value > 1 ? value - 1 : 0; n > 0; n >>= 1) ++k;
  return k;
}

inline bool is_power_of_two_u(unsigned value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

// Stable physical-bit placement: canonical group/pair coordinate bit p maps to
// a physical outer qubit. For pair schedules pair_index introduces the XOR
// with the pivot bit (x ^ pivot); each coordinate bit is therefore represented
// by a GF(2) mask over physical qubit bits.
struct PlacementHistory {
  std::vector<std::uint64_t> slot_expr;     // MSB rank slot -> physical XOR mask
  std::vector<std::uint32_t> slot_primary;  // MSB rank slot -> primary physical bit
};

inline std::uint64_t outer_physical_mask(const StateLayout& layout,
                                         const std::vector<std::uint32_t>& inner) {
  const unsigned n = static_cast<unsigned>(layout.num_qubits);
  const unsigned b = layout.block_qubits;
  const std::uint64_t all = n >= 64 ? ~std::uint64_t{0}
                                    : (std::uint64_t{1} << n) - 1;
  const std::uint64_t low = b >= 64 ? ~std::uint64_t{0}
                                    : (std::uint64_t{1} << b) - 1;
  std::uint64_t inner_mask = 0;
  for (const auto q : inner) inner_mask |= std::uint64_t{1} << q;
  return all & ~low & ~inner_mask;
}

inline std::vector<std::uint32_t> physical_bits(std::uint64_t mask) {
  std::vector<std::uint32_t> bits;
  while (mask) {
    const unsigned bit = static_cast<unsigned>(__builtin_ctzll(mask));
    bits.push_back(bit);
    mask &= mask - 1;
  }
  return bits;
}

// Ordered placed-unit bit positions that determine the canonical rank/slot
// index. Node-contiguous homogeneous power-of-two layouts split the rank into
// node bits (MSB of slot index) and local-rank bits (low bits of placed unit);
// every other layout uses the top k unit bits (LPT/balanced chunk index).
inline std::vector<std::size_t> rank_slot_positions(
    std::size_t u, int rank_count, PlacementMode mode,
    const ClusterTopology* topology) {
  std::vector<std::size_t> positions;
  const unsigned k = ceil_log2_u(static_cast<unsigned>(rank_count));
  if (u < k) return positions;
  if (mode == PlacementMode::kNodeContiguous && topology && topology->valid() &&
      topology->homogeneous() && is_power_of_two_u(static_cast<unsigned>(rank_count)) &&
      is_power_of_two_u(static_cast<unsigned>(topology->node_count)) &&
      is_power_of_two_u(static_cast<unsigned>(topology->local_size(0)))) {
    const unsigned node_bits =
        ceil_log2_u(static_cast<unsigned>(topology->node_count));
    const unsigned local_bits =
        ceil_log2_u(static_cast<unsigned>(topology->local_size(0)));
    if (node_bits + local_bits == k && u >= k) {
      for (unsigned j = 0; j < node_bits; ++j)
        positions.push_back(u - 1 - j);
      for (unsigned j = 0; j < local_bits; ++j)
        positions.push_back(local_bits - 1 - j);
      return positions;
    }
  }
  for (unsigned j = 0; j < k; ++j) positions.push_back(u - 1 - j);
  return positions;
}

// Canonical unit-coordinate expressions over physical outer qubits: entry p
// is the GF(2) mask of the placed-unit coordinate bit p (pair_index bits
// carry the x^pivot term), primary[p] its primary physical bit. Returns
// false when a pair schedule's pivot does not address an outer bit.
inline bool unit_coordinate_expressions(
    const std::vector<std::uint32_t>& outer, const StageSchedule& schedule,
    std::vector<std::uint64_t>& expr, std::vector<std::uint32_t>& primary) {
  const std::size_t m = outer.size();
  const std::size_t u = schedule.pair ? (m == 0 ? 0 : m - 1) : m;
  expr.assign(u, 0);
  primary.assign(u, 0);
  if (!schedule.pair) {
    for (std::size_t p = 0; p < u; ++p) {
      primary[p] = outer[p];
      expr[p] = std::uint64_t{1} << outer[p];
    }
    return true;
  }
  if (!schedule.pivot) return false;
  const std::size_t pivot_pos = static_cast<std::size_t>(__builtin_ctzll(schedule.pivot));
  if (pivot_pos >= m) return false;
  const std::uint32_t pivot_physical = outer[pivot_pos];
  for (std::size_t p = 0; p < u; ++p) {
    const std::size_t c = p < pivot_pos ? p : p + 1;
    primary[p] = outer[c];
    expr[p] = std::uint64_t{1} << outer[c];
    if ((schedule.group_xor >> c) & 1u)
      expr[p] ^= std::uint64_t{1} << pivot_physical;
  }
  return true;
}

}  // namespace detail

// Ordered normalized rank-slot expressions (MSB slot first) for a stage
// schedule, or an empty vector when the schedule has no provable slot
// geometry (flat placement, non-power-of-two ranks, too few unit bits, or
// an invalid placement permutation). For node-contiguous homogeneous
// power-of-two topologies the leading node-bit slots come first, matching
// rank_slot_positions; every other hierarchical layout uses the top k
// placed-unit bits in descending order.
inline std::vector<std::uint64_t> rank_slot_expressions(
    const StateLayout& layout, const std::vector<std::uint32_t>& inner,
    const StageSchedule& schedule, int rank_count,
    const ClusterTopology* topology = nullptr) {
  std::vector<std::uint64_t> out;
  if (rank_count <= 1 ||
      !detail::is_power_of_two_u(static_cast<unsigned>(rank_count)) ||
      schedule.effective_placement() == PlacementMode::kFlat ||
      schedule.ranks != rank_count)
    return out;
  const unsigned k = detail::ceil_log2_u(static_cast<unsigned>(rank_count));
  const auto outer =
      detail::physical_bits(detail::outer_physical_mask(layout, inner));
  const std::size_t m = outer.size();
  const std::size_t u = schedule.pair ? (m == 0 ? 0 : m - 1) : m;
  if (schedule.unit_count() != (std::uint64_t{1} << u) || u < k) return out;
  if (schedule.placement_bit_count != 0 && schedule.placement_bit_count != u)
    return out;
  std::vector<std::uint64_t> expr;
  std::vector<std::uint32_t> primary;
  if (!detail::unit_coordinate_expressions(outer, schedule, expr, primary))
    return out;
  const auto slot_positions =
      detail::rank_slot_positions(u, rank_count, schedule.effective_placement(),
                                  schedule.topology ? schedule.topology.get()
                                                     : topology);
  if (slot_positions.size() != k) return out;
  out.assign(k, 0);
  for (unsigned j = 0; j < k; ++j) {
    const std::size_t pos = slot_positions[j];
    const std::size_t source =
        schedule.placement_bit_count == 0 ? pos : schedule.placement_bits[pos];
    if (source >= u) return {};
    out[j] = expr[source];
  }
  return out;
}

// Build all stage decisions for a plan in one pass. The physical-bit placement
// is carried across stages so rank-determining slot expressions remain stable
// whenever possible. Normal stages use Group units, cross-group alias stages
// Pair units; unit-space balanced contiguous splitting keeps owners and mates
// on one card and adjacent. Power-of-two ranks with unchanged normalized slot
// expressions can directly prove global residency; non-power-of-two and
// heterogeneous-rank layouts retain stable non-slot ordering as a migration
// heuristic and stay conservative on residency proof.
inline std::vector<StageScheduleDecision> build_stage_decisions(
    const ExecutionPlan& plan, const std::vector<Mask>& masks, int rank_count,
    ExecutorPolicy policy, AliasMode mode,
    const std::shared_ptr<const ClusterTopology>& topology = nullptr) {
  if (rank_count < 1)
    throw std::invalid_argument("compqsim: stage schedule ranks < 1");
  std::vector<std::uint64_t> outer_masks(plan.stages.size(), 0);
  for (std::size_t si = 0; si < plan.stages.size(); ++si)
    outer_masks[si] = detail::outer_physical_mask(plan.layout, plan.stages[si].inner);

  std::vector<StageScheduleDecision> result;
  result.reserve(plan.stages.size());
  detail::PlacementHistory history;
  // Cumulative inner bits of all previous stages: the genuinely activated
  // outer qubits. Contiguous placement is only enabled once the rank/node
  // determining top bits of the current unit space are activated, so the
  // sparse |0...0> prefix keeps flat round-robin instead of piling every
  // active block onto rank 0 (select_stage_placement is the single guard).
  std::uint64_t prior_inner_mask = 0;
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const Stage& stage = plan.stages[si];
    const Mask mask = si < masks.size() ? masks[si] : Mask{};
    auto decision = decide_stage_schedule(
        plan.layout, stage.inner, mask, rank_count, policy, mode, topology,
        PlacementMode::kFlat);
    const auto outer = detail::physical_bits(outer_masks[si]);
    const std::size_t m = outer.size();
    const std::uint64_t units = decision.schedule.unit_count();
    std::uint64_t inner_mask = 0;
    for (const auto q : stage.inner) inner_mask |= std::uint64_t{1} << q;
    const std::size_t u = decision.schedule.pair ? (m == 0 ? 0 : m - 1) : m;
    std::uint64_t unit_outer_mask = outer_masks[si];
    if (decision.schedule.pair && m > 0) {
      const std::size_t pivot_pos =
          static_cast<std::size_t>(__builtin_ctzll(decision.schedule.pivot));
      if (pivot_pos < m)
        unit_outer_mask &= ~(std::uint64_t{1} << outer[pivot_pos]);
    }
    const PlacementMode guard = select_stage_placement(
        unit_outer_mask, prior_inner_mask, rank_count,
        topology && topology->ranks == rank_count ? topology.get() : nullptr);
    const bool contiguous = rank_count > 1 &&
                            units >= static_cast<std::uint64_t>(rank_count) &&
                            guard != PlacementMode::kFlat && u > 0;
    if (!contiguous) {
      decision.schedule.placement = PlacementMode::kFlat;
      decision.schedule.placement_bit_count = 0;
      history = {};
      prior_inner_mask |= inner_mask;
      result.push_back(std::move(decision));
      continue;
    }
    const bool node_place = topology && topology->multi_node() &&
                            topology->ranks == rank_count;
    decision.schedule.placement =
        node_place ? PlacementMode::kNodeContiguous : PlacementMode::kRankContiguous;
    if (topology && topology->valid() && topology->ranks == rank_count)
      decision.schedule.topology = topology;
    else
      decision.schedule.topology.reset();

    std::vector<std::uint64_t> expr;
    std::vector<std::uint32_t> primary;
    if (!detail::unit_coordinate_expressions(outer, decision.schedule, expr, primary))
      throw std::logic_error("compqsim: pair pivot outside stage outer bits");
    const auto slot_positions =
        detail::rank_slot_positions(u, rank_count, decision.schedule.placement,
                                    decision.schedule.topology.get());
    const std::size_t slots = slot_positions.size();
    const auto next_leave_distance = [&](std::uint32_t physical) {
      for (std::size_t sj = si + 1; sj < plan.stages.size(); ++sj) {
        if (((outer_masks[sj] >> physical) & 1u) == 0)
          return static_cast<std::size_t>(sj - si);
      }
      return plan.stages.size() + 1;
    };
    const auto is_active = [&](std::uint32_t physical) {
      return ((prior_inner_mask >> physical) & 1u) != 0;
    };

    std::vector<std::uint8_t> assign(u, 0xFF);
    std::vector<char> used(u, 0);
    const auto assign_position = [&](std::size_t placed_pos, std::size_t p) {
      assign[placed_pos] = static_cast<std::uint8_t>(p);
      used[p] = 1;
    };
    // Rank-determining slots (node-level slots first for multi-node layouts).
    // Priorities: (1) unchanged normalized rank expression, (2) same physical
    // bit, (3) activated bit first, then Belady farthest-leaving. Activation
    // outranks distance: the placement guard only guarantees the top bits
    // are activated, so a far-leaving but still-|0> bit must never win a
    // rank slot over an activated one (it would pile every active block
    // onto the bit=0 half of the ranks/nodes).
    const auto choose_belady = [&]() -> std::size_t {
      std::size_t best = 0;
      bool have = false;
      std::size_t best_dist = 0;
      bool best_active = false;
      for (std::size_t p = 0; p < u; ++p) {
        if (used[p]) continue;
        const std::size_t dist = next_leave_distance(primary[p]);
        const bool active = is_active(primary[p]);
        if (!have || (active != best_active ? active
                                            : (dist != best_dist ? dist > best_dist
                                                                 : p > best))) {
          have = true;
          best = p;
          best_dist = dist;
          best_active = active;
        }
      }
      return best;
    };
    std::vector<char> slot_done(slots, 0);
    // Priority 1: preserve every slot whose normalized rank boolean
    // expression is unchanged before considering replacements.
    for (std::size_t j = 0; j < slots; ++j) {
      if (j >= history.slot_expr.size()) continue;
      std::size_t chosen = u;
      for (std::size_t p = 0; p < u; ++p) {
        if (used[p] || expr[p] != history.slot_expr[j]) continue;
        if (chosen == u || (j < history.slot_primary.size() &&
                            primary[p] == history.slot_primary[j] &&
                            primary[chosen] != history.slot_primary[j]))
          chosen = p;
      }
      if (chosen != u) {
        assign_position(slot_positions[j], chosen);
        slot_done[j] = 1;
      }
    }
    // Priority 2: preserve the physical bit in the same slot even if the
    // normalized expression changed (e.g. pair pivot x^pivot term).
    for (std::size_t j = 0; j < slots; ++j) {
      if (slot_done[j]) continue;
      if (j >= history.slot_primary.size()) continue;
      for (std::size_t p = 0; p < u; ++p) {
        if (!used[p] && primary[p] == history.slot_primary[j]) {
          assign_position(slot_positions[j], p);
          slot_done[j] = 1;
          break;
        }
      }
    }
    // Priority 3: Belady farthest-leaving unit coordinate, borrowing newly
    // activated bits when previously active bits are insufficient.
    for (std::size_t j = 0; j < slots; ++j) {
      if (slot_done[j]) continue;
      assign_position(slot_positions[j], choose_belady());
      slot_done[j] = 1;
    }
    // Non-slot coordinates keep canonical ascending order in every layout:
    // for power-of-two ranks they cannot affect rank ownership once the
    // slot expressions above are stable, and for other ranks low-bit
    // reordering could cross balanced chunk boundaries (R=3, N=16 units
    // 5<->6 cross rank 0/1).
    std::vector<std::size_t> remaining;
    for (std::size_t p = 0; p < u; ++p)
      if (!used[p]) remaining.push_back(p);
    std::size_t next = 0;
    for (std::size_t pos = 0; pos < u; ++pos)
      if (assign[pos] == 0xFF)
        assign[pos] = static_cast<std::uint8_t>(remaining[next++]);
    decision.schedule.placement_bit_count = 0;
    bool identity = true;
    for (std::size_t pos = 0; pos < u; ++pos)
      if (assign[pos] != pos) identity = false;
    if (!identity) {
      for (std::size_t pos = 0; pos < u; ++pos)
        decision.schedule.placement_bits[pos] = assign[pos];
      decision.schedule.placement_bit_count = static_cast<std::uint8_t>(u);
    }
    // Update history for the next stage in canonical slot order.
    history.slot_expr.assign(slots, 0);
    history.slot_primary.assign(slots, 0);
    for (std::size_t j = 0; j < slots; ++j) {
      const std::size_t p = assign[slot_positions[j]];
      history.slot_expr[j] = expr[p];
      history.slot_primary[j] = primary[p];
    }
    prior_inner_mask |= inner_mask;
    result.push_back(std::move(decision));
  }
  return result;
}

// Direct proof that two consecutive stages keep every block on its current
// rank: for power-of-two ranks with homogeneous/single-node topology, the
// ordered top-k normalized rank-slot boolean expressions over physical qubits
// must be identical (pair_index's x ^ pivot term included). Non-power-of-two
// and heterogeneous-rank layouts are conservatively unprovable.
inline bool proves_global_residency(
    const StateLayout& layout,
    const std::vector<std::uint32_t>& prev_inner, const StageSchedule& prev,
    const std::vector<std::uint32_t>& next_inner, const StageSchedule& next,
    int rank_count, const ClusterTopology* topology = nullptr) {
  if (rank_count <= 1) return true;
  if (!detail::is_power_of_two_u(static_cast<unsigned>(rank_count))) return false;
  if (topology && topology->valid() && topology->multi_node() &&
      !topology->homogeneous())
    return false;
  if (prev.ranks != rank_count || next.ranks != rank_count ||
      prev.shift != next.shift)
    return false;
  if (prev.effective_placement() == PlacementMode::kFlat ||
      next.effective_placement() == PlacementMode::kFlat)
    return false;
  if (prev.effective_placement() != next.effective_placement()) return false;
  if (prev.use_topology_slots() != next.use_topology_slots()) return false;
  if (prev.use_topology_slots()) {
    const auto& a = *prev.topology;
    const auto& b = *next.topology;
    if (a.ranks != b.ranks || a.node_count != b.node_count ||
        a.node_offsets != b.node_offsets || a.slot_to_rank != b.slot_to_rank ||
        a.rank_to_slot != b.rank_to_slot)
      return false;
  }
  const auto a = rank_slot_expressions(layout, prev_inner, prev, rank_count, topology);
  const auto b = rank_slot_expressions(layout, next_inner, next, rank_count, topology);
  return !a.empty() && a == b;
}

// HIP-free alias workspace requirement shared by schedule_cost and context_planning.
struct AliasWorkspaceRequirement {
  std::size_t slots = 0;           // max trial group slots (metadata/reduction)
  std::size_t storage_blocks = 0;  // owner decode/snapshot buffer blocks
  bool owner_snapshot = false;
  std::size_t reload_blocks = 0;
};

// The stage decisions are the single source for trial geometry; callers pass
// plan.stage_decisions (plans from plan()/select() always carry them; cost
// probes pass their locally derived copy). An empty-stage plan reserves 0.
inline AliasWorkspaceRequirement alias_workspace_requirement(
    const ExecutionPlan& plan,
    const std::vector<StageScheduleDecision>& decisions,
    const WorkspaceShape& workspace, std::size_t scratch_blocks = 1) {
  (void)workspace;
  AliasWorkspaceRequirement requirement;
  if (plan.config.alias_mode == AliasMode::kOff) return requirement;
  if (decisions.size() != plan.stages.size())
    throw std::invalid_argument(
        "compqsim: alias workspace requirement needs plan stage_decisions");
  std::size_t first_alias_stage = plan.stages.size();
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const StageScheduleDecision& decision = decisions[si];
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
