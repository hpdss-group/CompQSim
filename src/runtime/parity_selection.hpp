#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>

#include "planner/layer_schedule.hpp"
#include "planner/parity_orientation.hpp"
#include "runtime/schedule_cost.hpp"

namespace compqsim::schedule_cost {

// Compare the plan we can actually run, including the single-bank fallback.
inline bool no_more_traffic(const Cost& trial, const Cost& original) {
  for (std::size_t i = 0; i < original.movement.size(); ++i) {
    if (trial.movement[i] > original.movement[i] ||
        trial.exchange[i] > original.exchange[i]) return false;
  }
  return true;
}

inline double scratch_units(const ExecutionPlan& p) {
  return std::ldexp(p.config.workspace == WorkspaceMode::kPipeline ? 2. : 1.,
                    static_cast<int>(workspace_shape(p).qubits) - 21);
}

inline double price_with_scratch(const Cost& cost, const ExecutionPlan& plan) {
  return price(cost) + kReleasePassesPerUnit * scratch_units(plan);
}

// A single wide span can dictate the scratch size of every stage. Probe
// just below the actual peak, not below the configured (often loose) cap.
inline bool probe_narrower(const ExecutionPlan& p) {
  const unsigned peak = workspace_shape(p).qubits;
  const unsigned b = p.layout.block_qubits;
  if (peak <= kDefaultGroupQubits || peak <= b + 2 || p.stages.size() < 2) return false;
  return std::any_of(p.stages.begin(), p.stages.end(),
                     [=](const Stage& s) { return b + s.inner.size() + 1 < peak; });
}

inline bool prefer_narrower(const ExecutionPlan& trial, const Cost& next,
                            const ExecutionPlan& current, const Cost& prev) {
  if (trial.stages.size() != current.stages.size() || !no_more_traffic(next, prev))
    return false;
  const auto saved = scratch_units(current) - scratch_units(trial);
  // Require a near tie before using the per-bank allocation/release charge.
  // Keep the same headroom on gate work to avoid unnecessary dense passes.
  return saved > 0. && next.gate_passes <= 1.02 * prev.gate_passes &&
         price(next) <= 1.02 * price(prev) && price(next) < price(prev) + kReleasePassesPerUnit * saved;
}

inline bool prefer_orientation(const ExecutionPlan& trial, const Cost& next,
                               const ExecutionPlan& current, const Cost& prev) {
  // A shorter partition can still do more work. Require a margin after
  // charging additional gate traffic, and never add scratch or transfers.
  return trial.stages.size() < current.stages.size() &&
         workspace_shape(trial).qubits <= workspace_shape(current).qubits &&
         scratch_units(trial) <= scratch_units(current) && no_more_traffic(next, prev) &&
         wide_price(next, prev) < .97 * price(prev);
}

inline bool prefer_split(const ExecutionPlan& trial, const Cost& next,
                         const ExecutionPlan& current, const Cost& prev) {
  if (!no_more_traffic(next, prev) || next.gate_passes >= prev.gate_passes) return false;
  return price_with_scratch(next, trial) < .90 * price_with_scratch(prev, current);
}

inline bool automatic_layout(const Options& options) {
  return !options.group_qubits && !options.block_qubits &&
         options.fidelity_error_budget > 0. &&
         !options.host_memory_budget_mb && !options.window_host_budget_mb &&
         options.codec == "native";
}

// Both searches guard compute, host spills and cross-node traffic. Only
// the balanced cut may trade nominal local traffic for lower stress cost.
inline bool safe_cut_cost(const Cost& next, const Cost& base) {
  if (!(next.gate_passes <= base.gate_passes)) return false;
  for (std::size_t i = 0; i < next.remote.size(); ++i)
    if (!(next.movement[i] <= base.movement[i] && next.remote[i] <= base.remote[i]))
      return false;
  return next.exchange[1] <= base.exchange[1];
}

inline bool safe_block_cost(const Cost& next, const Cost& base) {
  return safe_cut_cost(next, base) && next.exchange[0] <= base.exchange[0];
}

inline bool cheaper_block(const Cost& next, double value, const Cost& base, double original) {
  return std::isfinite(value) && std::isfinite(original) && value > 0. &&
         value <= .90 * original && safe_block_cost(next, base);
}

// Rebuild stage decisions, including alias mode and placement, for each
// candidate. Only a winning reorientation replaces the execution circuit.
inline ExecutionPlan select_native_layout(const Circuit& circuit, const Options& options, int ranks,
                                   const NativePlanLimits& limits,
                                   std::optional<Circuit>& replacement) {
  auto best = select(circuit, options, ranks, limits);
  if (!automatic_layout(options) || best.stages.empty()) return best;
  TrafficCache circuit_cache(circuit);
  const auto quote = [&](const Circuit& c, const ExecutionPlan& p) {
    if (&c == &circuit) return estimate(c, p, limits, options, ranks, circuit_cache, true);
    TrafficCache alt_cache(c);
    return estimate(c, p, limits, options, ranks, alt_cache, true);
  };
  // A full state may fit and still lose to streaming: peak scratch is
  // released once per simulation, regardless of how few passes use it.
  // Keep the fast full state unless a split wins by a conservative margin
  // after charging the actual number of banks and all extra traffic.
  if (best.stages.size() == 1) {
    const auto shape = workspace_shape(best);
    if (shape.max_groups != 1 || shape.qubits <= kDefaultGroupQubits + 2 ||
        shape.qubits <= best.layout.block_qubits + 3) return best;
    Options split = options;
    split.group_qubits = shape.qubits - 2;
    auto trial = select(circuit, split, ranks, limits);
    const auto prev = quote(circuit, best);
    const auto next = quote(circuit, trial);
    if (prefer_split(trial, next, best, prev)) return trial;
    return best;
  }
  std::optional<Cost> cost;
  if (probe_narrower(best)) {
    Options narrow = options;
    narrow.group_qubits = workspace_shape(best).qubits - 1;
    auto trial = select(circuit, narrow, ranks, limits);
    if (trial.stages.size() == best.stages.size()) {
      cost = quote(circuit, best);
      const auto next = quote(circuit, trial);
      if (prefer_narrower(trial, next, best, *cost)) {
        best = std::move(trial);
        cost = next;
      }
    }
  }
  if (auto alt = orient_parity_phases(circuit, best.layout.block_qubits)) {
    // At a fixed peak the greedy longest-prefix cut gives a lower bound:
    // a shorter prefix can never leave fewer gates for the next cut.
    // Reject futile alternatives before asking for a second fusion search.
    const auto peak = workspace_shape(best).qubits;
    if (plan(*alt, options, ranks, {}, peak, limits.topology).stages.size() >= best.stages.size()) return best;
    auto trial = select(*alt, options, ranks, limits);
    if (trial.stages.size() < best.stages.size()) {
      if (!cost) cost = quote(circuit, best);
      if (prefer_orientation(trial, quote(*alt, trial), best, *cost)) {
        replacement = std::move(*alt);
        return trial;
      }
    }
  }
  return best;
}

struct PricedPlan {
  ExecutionPlan plan;
  Cost cost;
};

// Quotes depend on gate order. Rebuild alias, placement and memory decisions
// together, using a fresh cache for each candidate.
inline std::optional<PricedPlan> price_order(const Circuit& circuit, const Options& options,
                                             int ranks, const NativePlanLimits& limits,
                                             unsigned width, const std::vector<std::size_t>& ends) {
  auto trial = plan(circuit, options, ranks, {}, width, limits.topology, ends);
  TrafficCache cache(circuit);
  trial = select_alias_mode(circuit, trial, limits, options, ranks, cache);
  const auto cost = estimate(circuit, trial, limits, options, ranks, cache, true);
  if (!std::isfinite(price(cost))) return std::nullopt;
  trial.config.workspace = cost.execution_workspace();
  trial.config.codec_batch_cap = cost.codec_batch_cap;
  return PricedPlan{std::move(trial), cost};
}

inline unsigned balanced_width(unsigned qubits, unsigned block) {
  return block + (qubits - block + 1) / 2;
}

inline void consider_layers(const Circuit& circuit, const Options& options, int ranks,
                            const NativePlanLimits& limits, ExecutionPlan& best,
                            std::optional<Circuit>& replacement) {
  if (!automatic_layout(options) || best.stages.size() < 2) return;
  const unsigned b = best.layout.block_qubits;
  const unsigned peak = workspace_shape(best).qubits;
  const auto rank_bits = detail::ceil_log2_u32(ranks);
  const auto ceiling = std::min<unsigned>(limits.group_cap(),
      circuit.num_qubits > rank_bits ? circuit.num_qubits - rank_bits : 0);
  if (peak <= b || ceiling < peak) return;

  // Keep the search budget independent of candidate enumeration order.
  const auto baseline_stages = best.stages.size();
  struct Candidate {
    ExecutionPlan plan;
    Circuit circuit;
    double estimate;
    Cost cost;
  };
  std::vector<Candidate> finalists;
  const bool detail = ranks > 1 && schedule_cost::detail::is_power_of_two_u32(ranks);
  const auto& original = replacement ? *replacement : circuit;
  TrafficCache base_quotes(original);
  const auto baseline_cost = estimate(original, best, limits, options, ranks, base_quotes, true);
  const double baseline = price_with_scratch(baseline_cost, best);
  const std::size_t capacity = detail ? 3 : 1;
  const auto consider = [&](LayeredOrder& order, unsigned width, bool coarse = false) {
    if (order.ends.size() > baseline_stages + 1) return;
    auto& c = order.circuit;
    auto candidate = price_order(c, options, ranks, limits, width, order.ends);
    if (!candidate) return;
    auto& [trial, cost] = *candidate;
    const auto value = price_with_scratch(cost, trial);
    if (coarse && (trial.stages.size() > baseline_stages ||
                   !cheaper_block(cost, value, baseline_cost, baseline))) return;
    if (value >= .95 * baseline ||
        (finalists.size() == capacity && value >= finalists.back().estimate)) return;
    // Keep distinct frontiers even when their aggregate costs are close.
    // Only deduplicate the same slices and gate order, including orientation.
    for (const auto& f : finalists) {
      if (f.plan.source_indices == order.source_indices &&
          f.plan.config.group_qubits == trial.config.group_qubits &&
          f.plan.stages.size() == trial.stages.size() &&
          std::equal(f.plan.stages.begin(), f.plan.stages.end(), trial.stages.begin(),
                     [](const Stage& a, const Stage& b) { return a.last_op == b.last_op; }) &&
          std::equal(c.ops.begin(), c.ops.end(), f.circuit.ops.begin(),
                     [](const GateOp& a, const GateOp& b) { return a.qubits == b.qubits; }))
        return;
    }
    trial.source_indices = std::move(order.source_indices);
    const auto where = std::upper_bound(finalists.begin(), finalists.end(), value,
        [](double x, const Candidate& y) { return x < y.estimate; });
    finalists.insert(where, Candidate{std::move(trial), std::move(c), value, cost});
    if (finalists.size() > capacity) finalists.pop_back();
  };

  const auto consider_width = [&](unsigned width, unsigned pivot) {
    for (const auto& sets : layer_candidates(circuit, pivot, width, rank_bits))
      if (auto order = schedule_layers(circuit, pivot, sets)) consider(*order, width, pivot != b);
  };
  const auto upper = std::min(ceiling, peak + 1);
  for (auto w = std::max(b + 1, peak - 1); w <= upper; ++w) consider_width(w, b);

  // A fixed-order cut can hide a shorter schedule beyond the initial width
  // range. Extend a promising upper edge once when crossing nodes is costly.
  const bool deep = baseline_stages >= 4 && best.config.alias_mode == AliasMode::kOff;
  if (deep && upper < ceiling && limits.topology && limits.topology->multi_node() &&
      !finalists.empty() && workspace_shape(finalists.front().plan).qubits == upper)
    consider_width(upper + 1, b);

  // Two equally sized inner sets can cover the high bits at this width.
  // A narrow fixed-order winner can put this cut one bit above peak.
  const unsigned balanced = balanced_width(circuit.num_qubits, b);
  const auto consider_beam = [&](unsigned width) {
    for (auto& order : beam_orders(circuit, b, width, rank_bits, baseline_stages + 1))
      consider(order, width);
  };
  // Try a coarser low-bit partition when the current workspace is wider
  // than a balanced two-stage cut. Rebuild its order at the original block
  // size so dense inputs keep batched decode and writeback.
  if (detail && b == 16 && baseline_stages <= 3 && best.config.alias_mode == AliasMode::kOff &&
      balanced >= NativePlanLimits::kWideBlock && peak > balanced) {
    constexpr unsigned pivot = NativePlanLimits::kWideBlock;
    const unsigned width = balanced + 1;
    consider_width(width, pivot);
    for (auto& order : beam_orders(circuit, pivot, width, rank_bits, baseline_stages))
      consider(order, width, true);
  }
  consider_beam(peak);
  if (deep && balanced != peak && balanced <= upper) consider_beam(balanced);
  if (baseline_stages >= 3) {
    // Preserve a useful prefix when early orbit trials have a different
    // traffic profile from the last interaction layer.
    std::vector<std::size_t> prefix;
    if (!replacement && !circuit.barriers.empty()) {
      std::size_t last_coupling = circuit.ops.size();
      while (last_coupling && circuit.ops[last_coupling - 1].qubits.size() < 2) --last_coupling;
      std::size_t start = 0;
      for (const auto& edge : circuit.barriers)
        if (edge.before_op_index < last_coupling) start = edge.before_op_index;
      for (const auto& stage : best.stages)
        if (stage.last_op <= start) prefix.push_back(stage.last_op);
    }
    if (!prefix.empty())
      if (auto order = pack_ready(circuit, b, peak, baseline_stages, prefix))
        consider(*order, peak);
    if (auto order = pack_ready(circuit, b, peak, baseline_stages, {}))
      consider(*order, peak);
  }

  const auto refine = [&](ExecutionPlan& p, const Circuit& c) {
    const double cost = refine_candidate(c, p, limits, options, ranks);
    return cost + kReleasePassesPerUnit * scratch_units(p);
  };
  if (finalists.empty()) {
    if (detail) refine(best, original);
    return;
  }
  // The aggregate winner already passed the admission margin. Use window
  // overlap to break near ties without trading away its worst-case traffic.
  // Only a part of an exchange can hide behind gates (packing, staging and
  // completion are host work). Do not compare a speculative overlap credit
  // against a dynamic route that has no such credit.
  auto* winner = &finalists.front();
  if (detail) {
    double minimum = refine(winner->plan, winner->circuit);
    for (auto& f : finalists) {
      if (&f == winner || f.estimate > 1.02 * finalists.front().estimate ||
          !no_more_traffic(f.cost, winner->cost) ||
          f.cost.remote[1] > winner->cost.remote[1]) continue;
      const double value = refine(f.plan, f.circuit);
      if (value < .98 * minimum) {
        winner = &f;
        minimum = value;
      }
    }
  }
  best = std::move(winner->plan);
  replacement = std::move(winner->circuit);
}

inline bool can_search_pairs(const Options& options, int ranks, const NativePlanLimits& limits,
                             const ExecutionPlan& p) {
  const auto& topology = limits.topology;
  return ranks > 1 && detail::is_power_of_two_u32(ranks) && topology &&
         topology->multi_node() && topology->homogeneous() && topology->ranks == ranks &&
         automatic_layout(options) && p.stages.size() >= 2;
}

inline bool has_pair_trial(const ExecutionPlan& p) {
  return std::any_of(p.stage_decisions.begin(), p.stage_decisions.end(),
                     [](const auto& d) { return d.trial_active && d.schedule.pair; });
}

// One less inner bit doubles the number of schedulable units. Only try
// this at the rank limit, where an otherwise valid orbit pair would leave
// ranks idle. Rebuild the order from the original DAG, never from an
// already reordered circuit with a different source-index map.
inline void consider_pairable_width(const Circuit& circuit, const Options& options, int ranks,
                                    const NativePlanLimits& limits, ExecutionPlan& best,
                                    std::optional<Circuit>& replacement) {
  if (!can_search_pairs(options, ranks, limits, best)) return;
  const unsigned peak = workspace_shape(best).qubits;
  const unsigned b = best.layout.block_qubits;
  if (peak <= b + 1 || peak + detail::ceil_log2_u32(ranks) != circuit.num_qubits) return;
  const auto& current = replacement ? *replacement : circuit;
  TrafficCache quotes(current);
  const auto masks = quotes.stage_masks(current, best);
  bool blocked = false;
  for (std::size_t i = 0; i < best.stages.size(); ++i) {
    const auto& inner = best.stages[i].inner;
    if (inner.size() + b == peak && masks[i].known &&
        (masks[i].flip & pauli_orbit::detail::outer_physical_mask(best.layout, inner))) {
      blocked = true;
      break;
    }
  }
  if (!blocked) return;
  // The bound is exclusive. Permit at most one additional stage.
  auto order = pack_ready(circuit, b, peak - 1, best.stages.size() + 2, {});
  if (!order) return;
  const auto prev = estimate(current, best, limits, options, ranks, quotes, true);
  if (!std::isfinite(price(prev)) || prev.remote[0] <= 1.) return;
  auto& c = order->circuit;
  auto trial = plan(c, options, ranks, {}, peak - 1, limits.topology, order->ends);
  TrafficCache cache(c);
  trial.config.alias_mode = AliasMode::kFull;
  trial.stage_decisions = pauli_orbit::build_stage_decisions(
      trial, cache.stage_masks(c, trial), ranks, ExecutorPolicy::kRoundRobin,
      trial.config.alias_mode, limits.topology);
  // Reordering can invalidate a symmetry. An actual cross-group pair
  // must be available in the rebuilt schedule, with all ranks covered.
  if (!has_pair_trial(trial)) return;
  const auto next = estimate(c, trial, limits, options, ranks, cache, true);
  // Require a meaningful saving (at least one transfer unit per rank)
  // without increasing spill or the remote cost if compression disappoints.
  if (!std::isfinite(price(next)) || next.remote[0] + 1. > prev.remote[0] ||
      next.remote[1] > prev.remote[1] || next.movement[0] > prev.movement[0] ||
      next.movement[1] > prev.movement[1]) return;
  trial.config.workspace = next.execution_workspace();
  trial.config.codec_batch_cap = next.codec_batch_cap;
  if (price_with_scratch(next, trial) >= price_with_scratch(prev, best)) return;
  trial.source_indices = std::move(order->source_indices);
  if (!std::isfinite(refine_candidate(c, trial, limits, options, ranks))) return;
  best = std::move(trial);
  replacement = std::move(c);
}

void consider_first_touch(const Circuit& circuit, const Options& options, int ranks,
                          const NativePlanLimits& limits, ExecutionPlan& best,
                          std::optional<Circuit>& replacement);

// Fraction of one full state visited by each stage, summed over the plan.
// Only a cost estimate. Execution still needs certified zero inputs to skip.
inline double active_state_passes(const Circuit& c, const ExecutionPlan& p) {
  const unsigned b = p.layout.block_qubits;
  Support support(p.layout.num_qubits);
  std::size_t pos = 0;
  double total = 0.;
  for (const auto& s : p.stages) {
    while (pos < s.first_op) support.apply(c.ops[pos++]);
    auto hidden = (std::uint64_t{1} << b) - 1;
    for (unsigned bit : s.inner) hidden |= std::uint64_t{1} << bit;
    const int outer = p.layout.num_qubits - b - s.inner.size();
    total += std::ldexp(1., static_cast<int>(support.projected_bits(hidden)) - outer);
  }
  return total;
}

// Compare a smaller workspace with the existing two-stage schedule. A
// little more local traffic at the nominal compression ratio is acceptable
// only when the two-scenario total falls and stress traffic does not rise.
inline bool prefer_balanced(const Cost& next, double value, const Cost& base, double original) {
  return std::isfinite(value) && std::isfinite(original) && value > 0. &&
         value <= .95 * original && safe_cut_cost(next, base) &&
         next.exchange[0] + next.exchange[1] <= base.exchange[0] + base.exchange[1];
}

// The two-stage winner can sit well above the local width search. Splitting
// the high bits evenly can add a short middle stage while keeping most work
// in the last stage, with a smaller allocation even after adding a bank.
inline void consider_balanced_cut(const Circuit& circuit, const Options& options, int ranks,
                                  const NativePlanLimits& limits, ExecutionPlan& best,
                                  std::optional<Circuit>& replacement) {
  if (!automatic_layout(options) || best.stages.size() != 2 ||
      best.config.alias_mode != AliasMode::kOff || ranks < 1 ||
      !detail::is_power_of_two_u32(ranks)) return;
  const auto b = best.layout.block_qubits;
  const unsigned width = balanced_width(circuit.num_qubits, b);
  if (width + 1 >= workspace_shape(best).qubits) return;
  const auto& current = replacement ? *replacement : circuit;
  if (16. * active_state_passes(current, best) <= best.stages.size()) return;

  TrafficCache cache(current);
  const auto base = estimate(current, best, limits, options, ranks, cache, true);
  const double baseline = price_with_scratch(base, best);
  double minimum = baseline;
  for (const auto& sets : layer_candidates(circuit, b, width, detail::ceil_log2_u32(ranks))) {
    auto order = schedule_layers(circuit, b, sets);
    if (!order || order->ends.size() > 3) continue;
    auto& c = order->circuit;
    auto priced = price_order(c, options, ranks, limits, width, order->ends);
    if (!priced) continue;
    auto& p = priced->plan;
    if (p.config.alias_mode != AliasMode::kOff) continue;
    p.source_indices = std::move(order->source_indices);
    // Only a placement change can invalidate the execution quote from price_order.
    auto& next = priced->cost;
    if (ranks > 1) {
      if (!std::isfinite(refine_candidate(c, p, limits, options, ranks))) continue;
      TrafficCache quotes(c);
      next = estimate(c, p, limits, options, ranks, quotes, true);
    }
    const auto value = price_with_scratch(next, p);
    if (value >= minimum || !prefer_balanced(next, value, base, baseline)) continue;
    if (ranks > 1 && p.config.workspace == WorkspaceMode::kPipeline &&
        !pipeline_fits_handoffs(c, p, limits, options, ranks)) continue;
    minimum = value;
    best = std::move(p);
    replacement = std::move(c);
  }
}

inline bool allow_block_search(const Options& options, int ranks, const ExecutionPlan& base) {
  return automatic_layout(options) && options.fidelity_layout == FidelityLayout::kInterleaved &&
         ranks >= 1 && detail::is_power_of_two_u32(ranks) && base.stages.size() >= 2 &&
         base.layout.block_qubits == 16 && base.layout.num_blocks() >= (1ULL << 20) &&
         base.config.alias_mode == AliasMode::kOff;
}

void consider_wide_blocks(const Circuit& active, const Options& options, int ranks,
                          const NativePlanLimits& limits, ExecutionPlan& best);

// Only reconsider the final bank count, after cuts, aliasing, placement
// and any circuit rewrite are settled. Admission still checks the result.
inline ExecutionPlan select_native(const Circuit& circuit, const Options& options, int ranks,
                                   const NativePlanLimits& limits,
                                   std::optional<Circuit>& replacement) {
  auto best = select_native_layout(circuit, options, ranks, limits, replacement);
  consider_layers(circuit, options, ranks, limits, best, replacement);
  consider_balanced_cut(circuit, options, ranks, limits, best, replacement);
  consider_pairable_width(circuit, options, ranks, limits, best, replacement);
  consider_first_touch(circuit, options, ranks, limits, best, replacement);
  if (allow_block_search(options, ranks, best))
    consider_wide_blocks(replacement ? *replacement : circuit, options, ranks, limits, best);
  if (ranks > 1 && best.config.workspace == WorkspaceMode::kPipeline &&
      !pipeline_fits_handoffs(replacement ? *replacement : circuit, best, limits, options, ranks))
    best.config.workspace = WorkspaceMode::kSingle;
  return best;
}

}  // namespace compqsim::schedule_cost
