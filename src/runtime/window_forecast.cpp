#include "runtime/window_forecast.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>

#include "runtime/stage_route.hpp"

namespace compqsim::schedule_cost {

double window_time(const std::vector<WindowWork>& windows, bool dual) {
  if (windows.empty()) return 0.;
  // The host can issue one successor exchange as soon as it submits gates.
  // A single workspace cannot decode again until its own encode retires.
  double submit = 0., done = 0.;
  for (const auto& w : windows) {
    submit = std::max(done, submit + w.exchange) + w.decode;
    done = submit + w.gate + w.encode;
  }
  if (!dual) return done;
  // The second bank can decode behind gates but shares codec scratch.
  // Account for concurrent bandwidth pressure as in pipeline_cost().
  double gate = windows.front().exchange + windows.front().decode;
  double codec = 0.;
  for (std::size_t i = 0; i < windows.size(); ++i) {
    const double finish = gate + windows[i].gate;
    if (i + 1 < windows.size()) {
      const auto& next = windows[i + 1];
      const auto decoded = std::max(codec, gate + next.exchange) + next.decode;
      gate = std::max(finish, decoded);
    } else {
      gate = std::max(finish, codec);
    }
    codec = gate + windows[i].encode;
  }
  return .5 * (done + std::min(done, codec));
}

namespace {
using Bits = std::uint64_t;

// Project the varying support columns onto group coordinates. The origin
// is a representative offset, not an assertion about nonzero amplitudes.
struct Projection {
  std::array<Bits, kMaxQubits> pivots{};

  Projection(const SupportImage& image, const std::vector<std::uint32_t>& outer) {
    std::array<Bits, kMaxQubits> columns{};
    for (std::size_t i = 0; i < outer.size(); ++i) {
      for (Bits row = image.rows[outer[i]]; row; row &= row - 1)
        columns[__builtin_ctzll(row)] |= Bits{1} << i;
    }
    for (auto col : columns) {
      while (col) {
        auto& pivot = pivots[__builtin_ctzll(col)];
        if (!pivot) {
          pivot = col;
          break;
        }
        col ^= pivot;
      }
    }
  }

  bool contains(Bits group) const {
    while (group) {
      const auto pivot = pivots[__builtin_ctzll(group)];
      if (!pivot) return false;
      group ^= pivot;
    }
    return true;
  }
};

// A power-of-two schedule has disjoint window and owner fields. Permute
// only the former. Fast-changing free coordinates cluster useful groups
// into runs, the reverse order spreads transfer and compute bursts out.
bool reorder(StageSchedule& s, const Projection& projection, unsigned width, bool cluster) {
  std::vector<std::size_t> fixed;
  if (s.is_hierarchical()) {
    fixed = pauli_orbit::detail::rank_slot_positions(width, s.ranks, s.effective_placement(),
                                                     s.topology.get());
  } else {
    fixed.resize(detail::floor_log2_u32(s.ranks));
    std::iota(fixed.begin(), fixed.end(), 0);
  }
  std::vector<unsigned> positions, bits;
  for (unsigned pos = 0; pos < width; ++pos) {
    if (!s.placement_bit_count) s.placement_bits[pos] = static_cast<std::uint8_t>(pos);
    if (std::find(fixed.begin(), fixed.end(), pos) == fixed.end()) {
      positions.push_back(pos);
      bits.push_back(s.placement_bits[pos]);
    }
  }
  std::stable_partition(bits.begin(), bits.end(),
                        [&](unsigned q) { return projection.contains(Bits{1} << q) == cluster; });
  bool changed = false;
  for (std::size_t j = 0; j < bits.size(); ++j) {
    changed |= s.placement_bits[positions[j]] != bits[j];
    s.placement_bits[positions[j]] = static_cast<std::uint8_t>(bits[j]);
  }
  s.placement_bit_count = static_cast<std::uint8_t>(width);
  return changed;
}

double window_price(const StageSchedule& s, const StageRoute& route, const Projection& projected,
                    const PlacementLoad& load, const NativePlanLimits& limits, bool dual,
                    double slots) {
  const auto ranks = static_cast<unsigned>(s.ranks);
  const auto windows = s.group_count / ranks;
  const auto* t = limits.topology.get();
  std::vector<std::vector<WindowWork>> rank_work(ranks, std::vector<WindowWork>(windows));
  std::vector<double> sending(ranks);
  double estimate = 0.;
  for (double payload : load.payload) {
    const auto bytes = payload / load.active_groups;
    const auto headers = load.headers / s.group_count;
    for (std::uint64_t w = 0; w < windows; ++w) {
      std::fill(sending.begin(), sending.end(), 0.);
      for (unsigned j = 0; j < ranks; ++j) {
        const auto g = s.group_at(w * ranks + j);
        const int dst = s.executor(g);
        const bool active = projected.contains(g);
        auto& item = rank_work[dst][w];
        item = active ? load.work : WindowWork{};
        route.for_sources(g, [&](int src, std::uint64_t count) {
          if (src == dst) return;
          const bool remote = t && t->node_of_rank(src) != t->node_of_rank(dst);
          const double weight =
              remote ? limits.inter_node_exchange_multiplier : limits.exchange_multiplier;
          const auto wire = kTransferPassesPerUnit * std::max(0., weight) *
                            (headers + (active ? bytes : 0.)) * count / slots;
          sending[src] += wire;
          item.exchange += wire;
        });
      }
      for (unsigned r = 0; r < ranks; ++r) {
        auto& time = rank_work[r][w].exchange;
        time = std::max(time, sending[r]);
      }
    }
    double slowest = 0.;
    for (const auto& rank : rank_work)
      slowest = std::max(slowest, window_time(rank, dual));
    estimate += slowest * .5;
  }
  return estimate;
}
}  // namespace

double refine_windows(ExecutionPlan& p, const std::vector<PlacementLoad>& loads,
                      const NativePlanLimits& limits, const Cost& aggregate) {
  double result = price(aggregate);
  if (loads.size() != p.stages.size() || !std::isfinite(result)) return result;
  const bool dual = aggregate.execution_workspace() == WorkspaceMode::kPipeline;
  const auto* topo = limits.topology.get();
  if (topo && (!topo->valid() || !topo->homogeneous())) return result;
  // Cap work per finalist independently of the state size. Retain the
  // aggregate model for very large stages, bounded and dynamic schedules.
  std::size_t budget = 32768;
  for (std::size_t i = 1; i < p.stages.size(); ++i) {
    const auto& prev = p.stage_decisions[i - 1];
    auto& current = p.stage_decisions[i];
    auto& s = current.schedule;
    const auto& load = loads[i];
    if (!load.active_groups || !load.workspace_priced || s.pair || prev.trial_active ||
        current.trial_active || s.ranks < 2 || !detail::is_power_of_two_u32(s.ranks) ||
        s.group_count < static_cast<unsigned>(s.ranks) || (topo && topo->ranks != s.ranks) ||
        s.group_count > budget / s.ranks)
      continue;
    budget -= s.group_count * s.ranks;
    const BlockGroupIterator target(p.layout, p.stages[i].inner);
    const auto route = StageRoute::compile(
        StageDistribution(p.layout, p.stages[i - 1].inner, prev.schedule), target);
    if (!route) continue;
    const auto outer = pauli_orbit::detail::physical_bits(
        pauli_orbit::detail::outer_physical_mask(p.layout, p.stages[i].inner));
    const Projection projected(load.image, outer);
    const auto score = [&](const StageSchedule& proposal) {
      return window_price(proposal, *route, projected, load, limits, dual,
                          static_cast<double>(target.blocks_per_group()));
    };
    auto chosen = s;
    double best = score(s);
    if (load.active_groups < s.group_count && s.max_held_groups() > 2) {
      for (bool packed : {true, false}) {
        auto proposed = s;
        if (!reorder(proposed, projected, outer.size(), packed)) continue;
        const double price = score(proposed);
        if (price < best) {
          best = price;
          chosen = std::move(proposed);
        }
      }
    }
    s = std::move(chosen);
    // Replace only the matching compute/transfer terms. Preserve the
    // allocator forecast, alias cache, release cost and stage drain.
    const double difference = best - load.aggregate[dual];
    // Charge imbalances in full. Discount the optimistic overlap by the
    // midpoint between a fully exposed and a fully concurrent transfer.
    result += difference > 0. ? difference : .5 * difference;
  }
  return result;
}

}  // namespace compqsim::schedule_cost
