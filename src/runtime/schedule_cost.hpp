#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/pauli_orbit_plan.hpp"
#include "compression/envelope_format.hpp"
#include "compression/stage_fidelity.hpp"
#include "planner/gate_semantics.hpp"
#include "planner/planner.hpp"
#include "runtime/distribution.hpp"
#include "runtime/packet_forecast.hpp"

namespace compqsim::schedule_cost {

// Units are full read/write passes over a 32-block group. With two banks,
// a resident successor decodes while we publish the previous output.
// A streamed/aliased successor has to load before the producer can start.
inline double pipeline_cost(double count, double load, double gate, double store, bool resident) {
  const double single = load + gate + store;
  if (count <= 1.) return count * single;
  const double period = resident ? std::max(load + gate, store) : load + std::max(gate, store);
  // Both queues compete for memory bandwidth. Rank plans by the midpoint
  // between completely independent queues and a saturated shared bus.
  return single + (count - 1.) * (period + single) * .5;
}

struct Cost {
  double work = 0;
  std::array<double, 2> movement{};  // estimated local host spill traffic, in batches
  double gate_passes = 0.;  // unhidden volume, before overlap discounts
  WorkspaceMode workspace = WorkspaceMode::kAuto;
  std::array<double, 2> exchange{};  // weighted inter-rank MPI traffic, in batches
};

// A zero successor breaks prefetch. The low consecutive variable Outer
// bits determine run length. Orbit order visits the flip pivot first.
inline double active_run(std::uint64_t outer, std::uint64_t prior, std::uint64_t flip) {
  double run = 1.;
  if (flip) {
    if (flip & ~prior) return 1.;
    std::uint64_t pivot = 1;
    while (flip >>= 1) pivot <<= 1;
    outer &= ~pivot;
    run = 2.;
  }
  for (; outer && ((outer & -outer) & prior); outer &= outer - 1) run *= 2;
  return run;
}

// Offline BW150 calibration, in units of a large streaming gate pass per
// 16 MiB. Shared by all ranks; never profile or select by circuit identity.
// A pinned upload/download takes ~570/440 us against ~25 us for a pass.
// Weight nominal and stressed packet densities equally, only on spill or exchange.
inline double price(const Cost& cost) {
  return cost.work +
         20. * ((cost.movement[0] + cost.movement[1]) +
                (cost.exchange[0] + cost.exchange[1])) / 2.;
}

// A wider workspace may eliminate codec passes while doing more gate
// work on previously skipped groups. Rank it against the streamed plan
// under both nominal prices and a stress case that charges one extra
// pass per additional gate pass. This is a heuristic, not admission.
inline double wide_price(const Cost& trial, const Cost& streamed) {
  // Use the same nominal/stress mix as packet movement. When expanding
  // would force host traffic, keep the full gate margin as well.
  const double margin = (trial.movement[1] > 0. || trial.exchange[1] > 0.) ? 1. : .5;
  return price(trial) + margin * std::max(0., trial.gate_passes - streamed.gate_passes);
}

// Persistent host packets are uploaded into scratch, never counted twice
// as old resident data. Only a later stage pays the reload.
struct Residency {
  double resident = 0, on_host = 0;
  double advance(double output, double group, double room, double temporary) {
    const double peak = std::min(resident + output, std::max(resident, output) + group);
    const double upload = on_host;
    const double discarded = std::clamp(peak + temporary - room, 0., temporary);
    on_host = std::clamp(peak - room, 0., output);
    resident = output - on_host;
    return upload + on_host + discarded;
  }
};

// Round-robin ownership uses the low group bits. For 2^k ranks, matching
// these k ordered bit positions gives one independent equality per change
// (a missing high group bit is zero). Model payload as uniform over block
// addresses. For other rank counts use the uniform mixing approximation.
inline double moved_fraction(std::uint64_t before, std::uint64_t after, unsigned ranks) {
  if (before == after || ranks == 1) return 0.;
  if (ranks & (ranks - 1)) return 1. - 1. / ranks;
  unsigned changes = 0;
  for (; ranks > 1; ranks >>= 1) {
    if ((before & -before) != (after & -after)) ++changes;
    before &= before - 1;
    after &= after - 1;
  }
  return 1. - std::ldexp(1., -int(changes));
}

struct MovedFractions {
  double intra = 0.;
  double inter = 0.;
};

namespace detail {

inline bool is_power_of_two_u32(unsigned v) noexcept {
  return v != 0 && (v & (v - 1)) == 0;
}

inline unsigned floor_log2_u32(unsigned v) noexcept {
  unsigned k = 0;
  while (v > 1) {
    v >>= 1;
    ++k;
  }
  return k;
}

inline unsigned ceil_log2_u32(unsigned v) noexcept {
  unsigned k = 0;
  for (unsigned n = v > 0 ? v - 1 : 0; n > 0; n >>= 1) ++k;
  return k;
}

inline unsigned differing_low_bits(std::uint64_t a, std::uint64_t b, unsigned count) noexcept {
  unsigned changes = 0;
  for (unsigned i = 0; i < count; ++i) {
    if ((a & -a) != (b & -b)) ++changes;
    a &= a - 1;
    b &= b - 1;
  }
  return changes;
}

inline std::uint64_t drop_low_bits(std::uint64_t x, unsigned count) noexcept {
  for (unsigned i = 0; i < count && x != 0; ++i) x &= x - 1;
  return x;
}

inline unsigned differing_high_bits(std::uint64_t a, std::uint64_t b, unsigned count) noexcept {
  const auto next_high = [](std::uint64_t& mask) noexcept -> std::uint64_t {
    if (!mask) return 0;
    for (int bit = 63; bit >= 0; --bit) {
      const std::uint64_t v = std::uint64_t{1} << static_cast<unsigned>(bit);
      if (mask & v) {
        mask &= ~v;
        return v;
      }
    }
    return 0;
  };
  unsigned changes = 0;
  for (unsigned i = 0; i < count; ++i) {
    if (next_high(a) != next_high(b)) ++changes;
  }
  return changes;
}

inline std::uint64_t drop_high_bits(std::uint64_t x, unsigned count) noexcept {
  for (unsigned i = 0; i < count && x != 0; ++i) {
    for (int bit = 63; bit >= 0; --bit) {
      const std::uint64_t v = std::uint64_t{1} << static_cast<unsigned>(bit);
      if (x & v) {
        x &= ~v;
        break;
      }
    }
  }
  return x;
}

}  // namespace detail

inline MovedFractions moved_fractions(std::uint64_t before, std::uint64_t after,
                                      PlacementMode before_mode,
                                      PlacementMode after_mode,
                                      unsigned ranks,
                                      const ClusterTopology* topology) {
  if (ranks <= 1 || (before == after && before_mode == after_mode)) return {};
  if (!topology || !topology->multi_node()) {
    // On a single node, kNodeContiguous degenerates to kFlat (round-robin).
    const bool before_rc = before_mode == PlacementMode::kRankContiguous;
    const bool after_rc = after_mode == PlacementMode::kRankContiguous;
    if (before_rc && after_rc) {
      if (detail::is_power_of_two_u32(ranks)) {
        const unsigned d =
            detail::differing_high_bits(before, after, detail::floor_log2_u32(ranks));
        return {1. - std::ldexp(1., -static_cast<int>(d)), 0.};
      }
      // For non-power-of-two ranks, chunk boundaries do not align with top
      // ceil(log2(r)) bits, so any outer-mask change crosses rank boundaries.
      return {1. - 1. / static_cast<double>(ranks), 0.};
    }
    if (!before_rc && !after_rc) {
      return {moved_fraction(before, after, ranks), 0.};
    }
    return {1. - 1. / static_cast<double>(ranks), 0.};
  }

  const unsigned nodes = static_cast<unsigned>(topology->node_count);
  const unsigned per_node = static_cast<unsigned>(topology->local_size(0));
  if (topology->homogeneous() &&
      detail::is_power_of_two_u32(nodes) &&
      detail::is_power_of_two_u32(per_node)) {
    const unsigned m = detail::floor_log2_u32(nodes);
    const unsigned l = detail::floor_log2_u32(per_node);
    const bool before_hier = before_mode != PlacementMode::kFlat;
    const bool after_hier = after_mode != PlacementMode::kFlat;
    if (before_hier != after_hier) {
      const double total = 1. - 1. / static_cast<double>(ranks);
      const double inter = 1. - 1. / static_cast<double>(nodes);
      return {std::max(0., total - inter), inter};
    }
    if (!before_hier && !after_hier) {
      const std::uint64_t before_hi = detail::drop_low_bits(before, l);
      const std::uint64_t after_hi = detail::drop_low_bits(after, l);
      const unsigned d_node = detail::differing_low_bits(before_hi, after_hi, m);
      const unsigned d_local = detail::differing_low_bits(before, after, l);
      const double inter = 1. - std::ldexp(1., -static_cast<int>(d_node));
      const double total = 1. - std::ldexp(1., -static_cast<int>(d_node + d_local));
      return {std::max(0., total - inter), inter};
    }
    if (before_mode == PlacementMode::kRankContiguous &&
        after_mode == PlacementMode::kRankContiguous) {
      const unsigned d_node = detail::differing_high_bits(before, after, m);
      const unsigned d_local = detail::differing_high_bits(
          detail::drop_high_bits(before, m), detail::drop_high_bits(after, m), l);
      const double inter = 1. - std::ldexp(1., -static_cast<int>(d_node));
      const double total =
          1. - std::ldexp(1., -static_cast<int>(std::min(m + l, d_node + d_local)));
      return {std::max(0., total - inter), inter};
    }
    if (before_mode == PlacementMode::kNodeContiguous &&
        after_mode == PlacementMode::kNodeContiguous) {
      const unsigned d_node = detail::differing_high_bits(before, after, m);
      const unsigned d_local = detail::differing_low_bits(before, after, l);
      const double inter = 1. - std::ldexp(1., -static_cast<int>(d_node));
      const double total =
          1. - std::ldexp(1., -static_cast<int>(std::min(m + l, d_node + d_local)));
      return {std::max(0., total - inter), inter};
    }
    // kNodeContiguous <-> kRankContiguous on homogeneous power-of-two cluster:
    // both partition nodes by the same top m bits.
    const unsigned d_node = detail::differing_high_bits(before, after, m);
    const double inter = 1. - std::ldexp(1., -static_cast<int>(d_node));
    if (d_node == 0) {
      if (before == after && static_cast<unsigned>(__builtin_popcountll(before)) <= m + l) {
        return {0., 0.};
      }
      return {1. - 1. / static_cast<double>(per_node), 0.};
    }
    const double total = 1. - 1. / static_cast<double>(ranks);
    return {std::max(0., total - inter), inter};
  }

  // Non-power-of-two or heterogeneous multi-node cluster.
  const unsigned m = detail::ceil_log2_u32(nodes);
  const bool before_hier = before_mode != PlacementMode::kFlat;
  const bool after_hier = after_mode != PlacementMode::kFlat;
  const double avg_local = std::max(1., static_cast<double>(ranks) / nodes);
  if (before_hier && after_hier) {
    const bool same_node_partition =
        topology->homogeneous() && detail::is_power_of_two_u32(nodes) &&
        detail::differing_high_bits(before, after, m) == 0;
    if (same_node_partition ||
        (before == after && before_mode != after_mode)) {
      return {1. - 1. / avg_local, 0.};
    }
    if (before_mode == PlacementMode::kNodeContiguous &&
        after_mode == PlacementMode::kNodeContiguous &&
        detail::differing_high_bits(before, after, m) == 0) {
      return {1. - 1. / avg_local, 0.};
    }
  }
  const double total = (before_mode != after_mode)
                           ? (1. - 1. / static_cast<double>(ranks))
                           : moved_fraction(before, after, ranks);
  const double inter = std::min(total, 1. - 1. / static_cast<double>(nodes));
  return {std::max(0., total - inter), inter};
}

inline MovedFractions moved_fractions(std::uint64_t before, std::uint64_t after,
                                      bool before_hier, bool after_hier,
                                      unsigned ranks,
                                      const ClusterTopology* topology) {
  return moved_fractions(before, after,
                         before_hier ? PlacementMode::kNodeContiguous : PlacementMode::kFlat,
                         after_hier ? PlacementMode::kNodeContiguous : PlacementMode::kFlat,
                         ranks, topology);
}

// A span determines both its minimal inner mask and the preceding mixing
// mask. Cache fusion quotes only during planning of this one circuit.
struct TrafficKey {
  std::size_t first_op = 0;
  std::size_t last_op = 0;
  std::uint64_t inner = 0;
  std::uint64_t prior_outer = 0;
  bool operator<(const TrafficKey& o) const noexcept {
    return std::tie(first_op, last_op, inner, prior_outer) <
           std::tie(o.first_op, o.last_op, o.inner, o.prior_outer);
  }
};

struct TrafficCache {
  static constexpr std::size_t kMaskStride = 64;
  static constexpr std::size_t kSupportStride = 256;

  mutable std::map<TrafficKey, double> quotes;
  mutable const GateOp* ops_ptr = nullptr;
  mutable std::size_t op_count = 0;
  mutable std::size_t num_qubits = 0;
  mutable std::vector<pauli_orbit::Mask> mask_checkpoints;
  mutable std::vector<Support> support_checkpoints;

  void ensure_masks(const Circuit& circuit) const {
    if (same_trace(circuit) && !mask_checkpoints.empty()) return;
    if (!same_trace(circuit)) reset_trace(circuit);
    mask_checkpoints.clear();
    mask_checkpoints.reserve(op_count / kMaskStride + 1);
    const std::uint64_t all_bits = num_qubits == 64 ? ~std::uint64_t{0}
                                                    : (std::uint64_t{1} << num_qubits) - 1;
    pauli_orbit::Mask mask{0, all_bits, 0, true};
    mask_checkpoints.push_back(mask);
    for (std::size_t i = 0; i < op_count; ++i) {
      if (mask.known) mask.known = pauli_orbit::transport(mask, circuit.ops[i]);
      const std::size_t next = i + 1;
      if (next % kMaskStride == 0) mask_checkpoints.push_back(mask);
    }
  }

  void ensure_supports(const Circuit& circuit) const {
    if (same_trace(circuit) && !support_checkpoints.empty()) return;
    if (!same_trace(circuit)) reset_trace(circuit);
    support_checkpoints.clear();
    support_checkpoints.reserve(op_count / kSupportStride + 1);
    Support support(static_cast<unsigned>(num_qubits));
    support_checkpoints.push_back(support);
    for (std::size_t i = 0; i < op_count; ++i) {
      support.apply(circuit.ops[i]);
      const std::size_t next = i + 1;
      if (next % kSupportStride == 0) support_checkpoints.push_back(support);
    }
  }

  pauli_orbit::Mask mask_at(const Circuit& circuit, std::size_t gate) const {
    ensure_masks(circuit);
    const std::size_t cp = gate / kMaskStride;
    pauli_orbit::Mask mask = mask_checkpoints[cp];
    for (std::size_t i = cp * kMaskStride; i < gate && mask.known; ++i) {
      mask.known = pauli_orbit::transport(mask, circuit.ops[i]);
    }
    return mask;
  }

  Support support_at(const Circuit& circuit, std::size_t gate) const {
    ensure_supports(circuit);
    const std::size_t cp = gate / kSupportStride;
    Support sup = support_checkpoints[cp];
    for (std::size_t i = cp * kSupportStride; i < gate; ++i) {
      sup.apply(circuit.ops[i]);
    }
    return sup;
  }

  std::vector<pauli_orbit::Mask> stage_masks(const Circuit& circuit,
                                             const ExecutionPlan& plan) {
    if (!circuit.num_qubits || circuit.num_qubits > kMaxQubits ||
        circuit.num_qubits != plan.layout.num_qubits)
      throw std::invalid_argument(
          "Pauli orbit probe requires valid qubits and matching plan geometry");
    ensure_masks(circuit);
    std::vector<pauli_orbit::Mask> result;
    result.reserve(plan.stages.size());
    std::size_t prev = 0;
    for (const Stage& stage : plan.stages) {
      if (stage.last_op < prev || stage.last_op > circuit.ops.size())
        throw std::logic_error("Pauli orbit probe received invalid native gate cuts");
      prev = stage.last_op;
      result.push_back(mask_at(circuit, stage.last_op));
    }
    return result;
  }

 private:
  bool same_trace(const Circuit& circuit) const noexcept {
    return ops_ptr == circuit.ops.data() && op_count == circuit.ops.size() &&
           num_qubits == circuit.num_qubits;
  }

  void reset_trace(const Circuit& circuit) const {
    quotes.clear();
    mask_checkpoints.clear();
    support_checkpoints.clear();
    ops_ptr = circuit.ops.data();
    op_count = circuit.ops.size();
    num_qubits = circuit.num_qubits;
  }
};
inline Cost estimate(const Circuit& circuit, const ExecutionPlan& p, const NativePlanLimits& limits,
                     const Options& options, unsigned ranks, TrafficCache& quotes) {
  const auto masks = quotes.stage_masks(circuit, p);
  const auto workspace = workspace_shape(p);
  const unsigned b = p.layout.block_qubits;
  const std::uint64_t block_amplitudes = std::uint64_t{1} << b;
  const std::uint64_t chunk_count = (block_amplitudes + (std::uint64_t{1} << 16) - 1) >> 16;
  const std::size_t alias_batch_blocks = std::max<std::size_t>(1, 32 / chunk_count);
  constexpr double kUnitBytes = double(16ull << 20);
  constexpr double kTrafficScale = 32.;
  const bool lossy = options.fidelity_error_budget > 0.;
  const auto alias = lossy ? pauli_orbit::alias_workspace_requirement(p, workspace, ranks, &masks, alias_batch_blocks)
                           : pauli_orbit::AliasWorkspaceRequirement{};
  // Subtract the mandatory footprint before ranking. Packet storage may
  // spill, but a workspace or a pinned orbit owner cannot.
  auto room_bytes = limits.usable;
  const auto reserve = [&](std::uint64_t count, std::uint64_t bytes) {
    if (count && bytes > room_bytes / count) return false;
    room_bytes -= count * bytes;
    return true;
  };
  if (workspace.qubits >= std::numeric_limits<std::uint64_t>::digits - 3 ||
      !reserve(alias.slots, limits.metadata_per_block) ||
      !reserve(alias.storage_blocks, std::uint64_t{8} << b) ||
      !reserve(std::min(alias.reload_blocks, alias_batch_blocks), limits.reload_per_block) ||
      !reserve(1, std::uint64_t{8} << workspace.qubits)) {
    // The full scratch estimate may be unaffordable while a smaller
    // batch still fits. Leave final admission to the allocator, but do
    // not let individual ranks spend their spare room on a second bank.
    return {std::numeric_limits<double>::infinity(), {}, 0., WorkspaceMode::kSingle};
  }
  const auto bank = std::uint64_t{8} << workspace.qubits;
  // Extrapolate the first offer. If it cannot certify a lossy window,
  // budget for Raw until the real stage controller has better information.
  const compression::ErrorController controller(options.fidelity_error_budget, p.stages.size(),
                                                options.fidelity_strategy);
  const auto first = controller.proposal();
  std::optional<stage_fidelity::StageOffers> offers;
  if (!first.exact && !p.stages.empty()) {
    std::uint64_t first_inner = 0;
    for (auto bit : p.stages.front().inner) first_inner |= std::uint64_t{1} << bit;
    const std::uint64_t first_outer =
        ((std::uint64_t{1} << p.layout.num_qubits) - (std::uint64_t{1} << b)) &
        ~first_inner;
    const auto first_mode =
        select_stage_placement(first_outer, 0, static_cast<int>(ranks), limits.topology.get());
    const auto first_decision = pauli_orbit::decide_stage_schedule(
        p.layout, p.stages.front().inner,
        !masks.empty() ? masks.front() : pauli_orbit::Mask{},
        static_cast<int>(ranks), ExecutorPolicy::kRoundRobin, true,
        limits.topology, first_mode);
    offers = stage_fidelity::make_stage_offers(
        options.fidelity_error_budget, controller, first, p.stages.size(),
        compression::numeric_bound(
            b, stage_block_bound(p.layout, p.stages.front().inner, first_decision.schedule),
            ranks));
  }
  const bool raw = first.exact || (!p.stages.empty() && !offers.has_value());
  const PacketModel packets{raw || !offers ? 0. : offers->window.direction};
  std::uint64_t prior = 0;
  // A full-state pass is the degenerate one-bank case with one group.
  // Walk the gates once. The second workspace changes both overlap and
  // how much of the previous stage can stay resident.
  struct Path {
    Cost cost;
    Residency pool[2];
    bool direct = false;
  } paths[2]{};
  paths[0].cost.workspace = WorkspaceMode::kSingle;
  paths[1].cost.workspace = WorkspaceMode::kPipeline;
  const unsigned count = !raw && lossy && workspace.max_groups > ranks &&
                         bank <= room_bytes ? 2 : 1;
  double tail = 0.;
  std::uint64_t previous_outer = 0;
  PlacementMode previous_mode = PlacementMode::kFlat;
  std::array<double, 2> previous_payload{};
  const double headers = std::ldexp(double(compression::kEnvelopePrefixSize), p.layout.num_qubits - b);
  double reload_passes = 0.;
  for (std::size_t i = 0; i < p.stages.size(); ++i) {
    const auto& s = p.stages[i];
    const unsigned w = b + s.inner.size();
    std::uint64_t inner = 0;
    for (auto bit : s.inner) inner |= std::uint64_t{1} << bit;
    const double all_groups = std::ldexp(1., p.layout.num_qubits - w);
    const auto outer = ((std::uint64_t{1} << p.layout.num_qubits) - (std::uint64_t{1} << b)) & ~inner;
    const auto stage_mode =
        select_stage_placement(outer, prior, static_cast<int>(ranks), limits.topology.get());
    const auto decision = pauli_orbit::decide_stage_schedule(
        p.layout, s.inner, masks[i], static_cast<int>(ranks),
        ExecutorPolicy::kRoundRobin, !raw, limits.topology, stage_mode);
    const PlacementMode actual_mode = decision.schedule.effective_placement();
    const double groups = static_cast<double>(decision.schedule.max_held_groups());
    const double share = groups / all_groups;
    const bool paired = decision.trial_active;
    const bool cross_group = decision.schedule.pair;
    const auto flip = cross_group ? masks[i].flip & outer : 0;
    double active = groups;
    Support stage_support(p.layout.num_qubits);
    if (!raw) {
      const auto hidden = inner | ((std::uint64_t{1} << b) - 1);
      stage_support = quotes.support_at(circuit, s.first_op);
      active = std::ceil(std::ldexp(1., stage_support.projected_bits(hidden)) * share);
      if (s.last_op - s.first_op <= (s.last_op % TrafficCache::kSupportStride)) {
        for (auto j = s.first_op; j < s.last_op; ++j) stage_support.apply(circuit.ops[j]);
      } else {
        stage_support = quotes.support_at(circuit, s.last_op);
      }
    }
    const double consecutive = count == 1 ? 1. :
        std::min(active, active_run(outer, prior, paired ? flip : 0));
    const std::uint64_t unit_outer =
        (cross_group && flip)
            ? (outer & ~(std::uint64_t{1} << (63 - __builtin_clzll(flip))))
            : outer;
    const auto moved =
        i ? moved_fractions(previous_outer, unit_outer, previous_mode, actual_mode, ranks,
                            limits.topology.get())
          : MovedFractions{};
    const double moved_total = moved.intra + moved.inter;
    previous_outer = unit_outer;
    previous_mode = actual_mode;
    const double bytes = std::ldexp(8., w);
    const double batches = std::max(1., bytes / kUnitBytes);
    const auto quote =
        quotes.quotes.try_emplace(TrafficKey{s.first_op, s.last_op, inner, prior & outer}, 0.);
    if (quote.second) quote.first->second = native_stage_traffic(s, p.layout, prior) / kTrafficScale;
    const double passes = quote.first->second;
    prior |= inner;

    // Exact persistence visits every block, including zeros.
    const auto shape = raw ? Shape{static_cast<unsigned>(p.layout.num_qubits - b), b, false}
                           : stage_support.shape(b);
    // A small output is not necessarily cheap to produce. A dense
    // constant needs a full template fit. At saturation, per 16 MiB:
    // dense 145 us, real 100 us, dense constant 460 us. A single
    // 16 MiB gate takes ~30 us; the launch component amortizes with width.
    const bool sparse = packets.direction > 0. && shape.within_bits < 64 &&
                        (std::uint64_t{1} << shape.within_bits) <= compression::template_wire::kMaxSparseEntries;
    const bool constant = packets.direction > 0. && shape.constant;
    const bool real = shape.real;
    // Orbit compression still compares the two live halves. A group
    // pair additionally snapshots the owner before its workspace is reused.
    const double store = (raw ? 1. : sparse ? 3. : constant ? 18. : real ? 4. : 6.) +
                         (paired ? .5 : 0.) + (cross_group ? .5 : 0.);
    const double gate = passes * (batches + .2);
    // Skipped groups visit the block directory but launch no device work.
    // Account for one late full producer group: all windows must finish
    // before the next stage may publish, even when average costs tie.
    // A rank with only one group already pays the full drain in pipeline_cost.
    if (groups > 1.) tail = std::max(tail, batches * store);
    const bool contiguous = !raw && !paired && !real && !sparse && !constant &&
                            shape.block_bits == p.layout.num_qubits - b;
    for (unsigned m = 0; m < count; ++m) {
      auto& path = paths[m];
      const double run = m ? consecutive : 1.;
      path.cost.gate_passes += active * gate;
      path.cost.work += groups + 2. * active + groups * batches +
          active / run * pipeline_cost(run, reload_passes * batches, gate,
                                       store * batches, path.direct && moved_total == 0.);
    }
    // Decode prices describe the previous representation, even if the
    // next stage changes its group width or storage representation.
    // Alias reconstruction permutes the mate half after decoding.
    reload_passes = ((raw || sparse || constant) ? 1. : real ? 2.6 : 3.6) + (paired ? .5 : 0.);
    const double intra_mult = std::max(0., limits.exchange_multiplier);
    const double inter_mult = std::max(0., limits.inter_node_exchange_multiplier);
    const double weighted_moved = intra_mult * moved.intra + inter_mult * moved.inter;
    for (unsigned k = 0; k < 2; ++k) {
      const auto packet = packets.estimate(shape, w, paired, cross_group, k, b);
      const double exchange = weighted_moved * (previous_payload[k] + headers) / ranks;
      for (unsigned m = 0; m < count; ++m) {
        auto& path = paths[m];
        const double room = m && i < workspace.narrow_begin ? room_bytes - bank : room_bytes;
        const double spill = path.pool[k].advance(share * packet.resident, packet.group, room,
                                                  packet.temporary);
        path.cost.movement[k] += spill / kUnitBytes;
        path.cost.exchange[k] += exchange / kUnitBytes;
        if (m && !k) path.direct = contiguous && path.pool[k].on_host == 0.;
      }
      previous_payload[k] = packet.payload;
    }
  }
  auto best = paths[0].cost;
  if (count == 2 && price(paths[1].cost) < price(best)) best = paths[1].cost;
  best.work += tail;
  return best;
}

inline ExecutionPlan select(const Circuit& circuit, const Options& options, int ranks,
                            const NativePlanLimits& limits) {
  TrafficCache quotes;
  const auto score = [&](const ExecutionPlan& p) {
    return p.stages.empty() ? 0. : price(estimate(circuit, p, limits, options, ranks, quotes));
  };
  const auto ceiling = limits.group_cap();
  const auto resolved_b = resolve_plan_config(options, circuit.num_qubits).block_qubits;
  unsigned min_gate_width = resolved_b;
  for (const GateOp& op : circuit.ops) {
    if (op.type == GateType::I) continue;
    unsigned high = 0;
    for (std::uint32_t q : mixing_qubits(op)) {
      if (q >= resolved_b) ++high;
    }
    min_gate_width = std::max(min_gate_width, resolved_b + high);
  }
  // Search balanced cuts where two banks, an orbit snapshot and a packet
  // group can coexist. Never cap below a single gate's required width when
  // ceiling admits it (e.g. wide native b=21..28 with automatic group_qubits).
  const auto streamed = std::min<unsigned>(
      ceiling,
      std::max({static_cast<unsigned>(kDefaultGroupQubits),
                ceiling > 2 ? ceiling - 2 : 0u, min_gate_width}));
  auto best = plan(circuit, options, ranks, score, streamed);
  if (best.stages.empty()) return best;
  const auto baseline = estimate(circuit, best, limits, options, ranks, quotes);
  best.config.workspace = baseline.workspace;
  if (options.group_qubits || best.config.group_qubits < streamed) return best;

  double minimum = price(baseline);
  for (unsigned cap = std::max(streamed, best.config.group_qubits) + 1; cap <= std::min<unsigned>(ceiling, circuit.num_qubits); ++cap) {
    auto trial = plan(circuit, options, ranks, {}, cap);
    if (trial.config.group_qubits < cap) break;  // rank parallelism limit
    const auto cost = estimate(circuit, trial, limits, options, ranks, quotes);
    const double value = wide_price(cost, baseline);
    if (value < minimum) {
      minimum = value;
      trial.config.workspace = cost.workspace;
      best = std::move(trial);
    }
  }
  return best;
}

}  // namespace compqsim::schedule_cost
