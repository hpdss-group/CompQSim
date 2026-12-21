#include "runtime/schedule_cost.hpp"

namespace compqsim::schedule_cost {

double pipeline_cost(double count, double load, double gate, double store, bool resident) {
  const double single = load + gate + store;
  if (count <= 1.) return count * single;
  const double period = resident ? std::max(load + gate, store) : load + std::max(gate, store);
  // Both queues compete for memory bandwidth. Rank plans by the midpoint
  // between completely independent queues and a saturated shared bus.
  return single + (count - 1.) * (period + single) * .5;
}

double active_run(std::uint64_t outer, std::uint64_t prior, std::uint64_t flip) {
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

double price(const Cost& cost) {
  return cost.work +
         kTransferPassesPerUnit * ((cost.movement[0] + cost.movement[1]) +
                (cost.exchange[0] + cost.exchange[1])) / 2.;
}

double wide_price(const Cost& trial, const Cost& streamed) {
  // Use the same nominal/stress mix as packet movement. When expanding
  // would force host traffic, keep the full gate margin as well.
  const double margin = (trial.movement[1] > 0. || trial.exchange[1] > 0.) ? 1. : .5;
  return price(trial) + margin * std::max(0., trial.gate_passes - streamed.gate_passes);
}

double moved_fraction(std::uint64_t before, std::uint64_t after, unsigned ranks) {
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

MovedFractions moved_fractions(std::uint64_t before, std::uint64_t after,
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

MovedFractions moved_fractions(std::uint64_t before, std::uint64_t after,
                                      bool before_hier, bool after_hier,
                                      unsigned ranks,
                                      const ClusterTopology* topology) {
  return moved_fractions(before, after,
                         before_hier ? PlacementMode::kNodeContiguous : PlacementMode::kFlat,
                         after_hier ? PlacementMode::kNodeContiguous : PlacementMode::kFlat,
                         ranks, topology);
}

namespace {
std::uint64_t unit_outer_mask(const StateLayout& layout,
                              const std::vector<std::uint32_t>& inner,
                              const StageSchedule& schedule) {
  const auto outer = pauli_orbit::detail::outer_physical_mask(layout, inner);
  if (!schedule.pair) return outer;
  const auto bits = pauli_orbit::detail::physical_bits(outer);
  if (!schedule.pivot || bits.empty()) return outer;
  const std::size_t pivot_pos =
      static_cast<std::size_t>(__builtin_ctzll(schedule.pivot));
  if (pivot_pos >= bits.size()) return outer;
  return outer & ~(std::uint64_t{1} << bits[pivot_pos]);
}

double moved_from_differing(unsigned differing) noexcept {
  return 1. - std::ldexp(1., -static_cast<int>(differing));
}
}  // namespace

MovedFractions moved_fractions_for_schedules(
    const StateLayout& layout, const std::vector<std::uint32_t>& before_inner,
    const StageSchedule& before, const std::vector<std::uint32_t>& after_inner,
    const StageSchedule& after, unsigned ranks, const ClusterTopology* topology) {
  if (ranks <= 1) return {};
  const auto fallback = [&] {
    return moved_fractions(unit_outer_mask(layout, before_inner, before),
                           unit_outer_mask(layout, after_inner, after),
                           before.effective_placement(), after.effective_placement(),
                           ranks, topology);
  };
  if (before.shift != after.shift) return fallback();
  const auto a = pauli_orbit::rank_slot_expressions(layout, before_inner, before,
                                                    static_cast<int>(ranks), topology);
  const auto b = pauli_orbit::rank_slot_expressions(layout, after_inner, after,
                                                    static_cast<int>(ranks), topology);
  if (a.empty() || a.size() != b.size()) return fallback();
  // Leading slots determine the node on homogeneous power-of-two clusters
  // (node bits first in both hierarchical modes); single-node layouts have
  // no inter-node part.
  unsigned node_slots = 0;
  if (topology && topology->valid() && topology->multi_node() &&
      topology->homogeneous() && detail::is_power_of_two_u32(
                                       static_cast<unsigned>(topology->node_count)))
    node_slots = detail::floor_log2_u32(static_cast<unsigned>(topology->node_count));
  unsigned d_node = 0, d_local = 0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    if (a[j] == b[j]) continue;
    if (j < node_slots)
      ++d_node;
    else
      ++d_local;
  }
  const double inter = moved_from_differing(d_node);
  const double total = moved_from_differing(d_node + d_local);
  return {std::max(0., total - inter), inter};
}

}  // namespace compqsim::schedule_cost
