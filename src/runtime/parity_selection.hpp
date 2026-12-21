#pragma once

#include <optional>
#include <utility>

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
  const auto total = [](const Cost& cost, const ExecutionPlan& p) {
    return price(cost) + kReleasePassesPerUnit * scratch_units(p);
  };
  return total(next, trial) < .90 * total(prev, current);
}

// Rebuild stage decisions, including alias mode and placement, for each
// candidate. Only a winning reorientation replaces the execution circuit.
inline ExecutionPlan select_native_layout(const Circuit& circuit, const Options& options, int ranks,
                                   const NativePlanLimits& limits,
                                   std::optional<Circuit>& replacement) {
  auto best = select(circuit, options, ranks, limits);
  if (options.group_qubits || options.block_qubits || best.stages.empty() ||
      options.fidelity_error_budget <= 0. || !options.template_hints_path.empty() ||
      options.host_memory_budget_mb || options.window_host_budget_mb ||
      options.codec != "native") return best;
  const auto quote = [&](const Circuit& c, const ExecutionPlan& p) {
    TrafficCache cache;
    return estimate(c, p, limits, options, ranks, cache, true);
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

// Only reconsider the final bank count, after cuts, aliasing, placement
// and any circuit rewrite are settled. Admission still checks the result.
inline ExecutionPlan select_native(const Circuit& circuit, const Options& options, int ranks,
                                   const NativePlanLimits& limits,
                                   std::optional<Circuit>& replacement) {
  auto best = select_native_layout(circuit, options, ranks, limits, replacement);
  if (ranks > 1 && best.config.workspace == WorkspaceMode::kPipeline &&
      !pipeline_fits_handoffs(replacement ? *replacement : circuit, best, limits, options, ranks))
    best.config.workspace = WorkspaceMode::kSingle;
  return best;
}

}  // namespace compqsim::schedule_cost
