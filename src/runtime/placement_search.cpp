#include "runtime/placement_search.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace compqsim::schedule_cost {
namespace {

using Bits = std::uint64_t;
using Slots = std::vector<Bits>;

Slots coordinates(const ExecutionPlan& p, std::size_t i, const StageSchedule& s) {
  const auto outer = pauli_orbit::detail::physical_bits(
      pauli_orbit::detail::outer_physical_mask(p.layout, p.stages[i].inner));
  Slots expr;
  std::vector<std::uint32_t> primary;
  if (!pauli_orbit::detail::unit_coordinate_expressions(outer, s, expr, primary)) return {};
  return expr;
}

struct Choice {
  StageSchedule schedule;
  Slots slots;
  double cost = std::numeric_limits<double>::infinity();
  std::size_t parent = 0;
};

using Layer = std::vector<Choice>;

// First distribute independent coordinates across ranks, then keep as
// many of the neighbor's node and local slot expressions as possible.
// Paired coordinates include their XOR pivot. The physical group and
// pairing rules never change, only the permutation of scheduling units.
const Slots& extend(Layer& layer, const Slots& expr, const SupportImage& image,
                    const Slots& neighbor, const NativePlanLimits& limits) {
  auto s = layer.front().schedule;
  const auto& topology = limits.topology;
  const auto width = expr.size();
  const auto k = detail::floor_log2_u32(s.ranks);
  if (width < k || !k) return layer.front().slots;
  s.topology = topology;
  s.placement = topology && topology->multi_node() ? PlacementMode::kNodeContiguous
                                                   : PlacementMode::kRankContiguous;
  const auto positions =
      pauli_orbit::detail::rank_slot_positions(width, s.ranks, s.placement, topology.get());
  if (positions.size() != k) return layer.front().slots;

  Slots slot;
  SupportImage::Basis basis;
  Bits used = 0, assigned = 0;
  for (unsigned j = 0; j < k; ++j) {
    int best = -1;
    std::size_t pick = 0;
    for (std::size_t q = 0; q < width; ++q) {
      if ((used >> q) & 1u) continue;
      const bool independent = !basis.contains(image.project(expr[q]));
      const bool match = j < neighbor.size() && neighbor[j] == expr[q];
      const bool stays = j < layer.front().slots.size() && layer.front().slots[j] == expr[q];
      const int score = 4 * independent + 2 * match + stays;
      if (score > best) {
        pick = q;
        best = score;
      }
    }
    // Each of the k slots must add a dimension to distribute across all ranks.
    if (!basis.add(image.project(expr[pick]))) return layer.front().slots;
    assigned |= Bits{1} << positions[j];
    used |= Bits{1} << pick;
    s.placement_bits[positions[j]] = static_cast<std::uint8_t>(pick);
    slot.push_back(expr[pick]);
  }
  for (const auto& c : layer)
    if (c.slots == slot) return c.slots;
  std::size_t next = 0;
  for (std::size_t pos = 0; pos < width; ++pos) {
    if ((assigned >> pos) & 1u) continue;
    while ((used >> next) & 1u)
      ++next;
    s.placement_bits[pos] = static_cast<std::uint8_t>(next++);
  }
  s.placement_bit_count = static_cast<std::uint8_t>(width);
  layer.push_back({std::move(s), std::move(slot)});
  return layer.back().slots;
}

}  // namespace

std::vector<std::uint64_t> owner_bits(const ExecutionPlan& p, std::size_t i,
                                      const StageSchedule& s) {
  if (s.ranks < 2 || !detail::is_power_of_two_u32(s.ranks) ||
      s.unit_count() < static_cast<std::uint64_t>(s.ranks))
    return {};
  if (s.is_hierarchical())
    return pauli_orbit::rank_slot_expressions(p.layout, p.stages[i].inner, s, s.ranks,
                                              s.topology.get());
  const auto expr = coordinates(p, i, s);
  Slots slot;
  for (unsigned j = detail::floor_log2_u32(s.ranks); j > 0; --j) {
    const std::size_t pos = s.placement_bit_count ? s.placement_bits[j - 1] : j - 1;
    if (pos >= expr.size()) return {};
    slot.push_back(expr[pos]);
  }
  return slot;
}

double busiest_rank(const StageSchedule& s, const PlacementLoad& load, const Slots& bits) {
  const auto groups = static_cast<double>(s.max_held_groups());
  const auto ranks =
      bits.empty() ? double(s.group_count) / groups : std::ldexp(1., load.image.dimensions(bits));
  return std::min(groups, std::ceil(load.active_groups / ranks));
}

std::vector<StageSchedule> placement_path(const ExecutionPlan& p,
                                          const std::vector<PlacementLoad>& loads,
                                          const NativePlanLimits& limits) {
  const auto n = p.stages.size();
  if (n < 2 || loads.size() != n) return {};
  const auto ranks = p.stage_decisions.front().schedule.ranks;
  if (ranks <= 1 || !detail::is_power_of_two_u32(ranks)) return {};
  const auto* topo = limits.topology.get();
  if (topo && (!topo->valid() || !topo->homogeneous() || topo->ranks != ranks)) return {};

  std::vector<Layer> layers(n);
  std::vector<Slots> units(n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& s = p.stage_decisions[i].schedule;
    layers[i].push_back({s, owner_bits(p, i, s)});
    units[i] = coordinates(p, i, s);
  }
  // Opposite sweeps offer both early and late changes of ownership.
  // The original assignment and the two sweeps form a small layered DAG.
  for (bool backward : {false, true}) {
    Slots neighbor;
    for (std::size_t step = 0; step < n; ++step) {
      const auto i = backward ? n - 1 - step : step;
      neighbor = extend(layers[i], units[i], loads[i].image, neighbor, limits);
    }
  }
  // Try up to two common node bits on boundaries with a paired schedule.
  if (topo && topo->multi_node()) {
    for (std::size_t i = 1; i < n; ++i) {
      if (!p.stage_decisions[i].schedule.pair && !p.stage_decisions[i - 1].schedule.pair) continue;
      const auto& previous = units[i - 1];
      int tried = 0;
      for (auto bit : units[i]) {
        if (!loads[i - 1].image.project(bit) || !loads[i].image.project(bit) ||
            std::find(previous.begin(), previous.end(), bit) == previous.end()) {
          continue;
        }
        for (auto j : {i - 1, i}) {
          extend(layers[j], units[j], loads[j].image, Slots{bit}, limits);
        }
        if (++tried == 2) break;
      }
    }
  }
  if (std::all_of(layers.begin(), layers.end(), [](const Layer& l) { return l.size() == 1; }))
    return {};

  for (std::size_t i = 0; i < n; ++i) {
    for (auto& dst : layers[i]) {
      const auto& load = loads[i];
      const auto work = load.group_work * busiest_rank(dst.schedule, load, dst.slots);
      if (!i) {
        dst.cost = work;
        continue;
      }
      for (std::size_t j = 0; j < layers[i - 1].size(); ++j) {
        const auto& src = layers[i - 1][j];
        const auto moved =
            moved_fractions_for_schedules(p.layout, p.stages[i - 1].inner, src.schedule,
                                          p.stages[i].inner, dst.schedule, ranks, topo);
        const auto price = src.cost + work +
                           load.input_units * kTransferPassesPerUnit *
                               (moved.intra * limits.exchange_multiplier +
                                moved.inter * limits.inter_node_exchange_multiplier);
        if (price < dst.cost) {
          dst.cost = price;
          dst.parent = j;
        }
      }
    }
  }
  const auto& last = layers.back();
  const auto best = std::min_element(
      last.begin(), last.end(), [](const Choice& a, const Choice& b) { return a.cost < b.cost; });
  std::size_t chosen = best - last.begin();
  std::vector<StageSchedule> path(n);
  bool changed = false;
  for (std::size_t i = n; i-- > 0;) {
    changed |= chosen != 0;
    path[i] = layers[i][chosen].schedule;
    chosen = layers[i][chosen].parent;
  }
  if (!changed) return {};
  return path;
}

}  // namespace compqsim::schedule_cost
