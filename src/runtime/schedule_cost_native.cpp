#include "runtime/parity_selection.hpp"
#include "runtime/schedule_cost.hpp"
#include "runtime/placement_search.hpp"
#include "runtime/window_forecast.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

#include "compression/error_control.hpp"
#include "compression/stage_fidelity.hpp"
#include "backend/native_plan_limits.hpp"
#include "planner/pauli_orbit_plan.hpp"
#include "planner/planner.hpp"

namespace compqsim::schedule_cost {

enum class Quote { Search, Execution, FinalHandoff };

static Cost evaluate(const Circuit& circuit, const ExecutionPlan& p, const NativePlanLimits& limits,
                     const Options& options, unsigned ranks, TrafficCache& quotes, Quote use,
                     std::vector<PlacementLoad>* placement = nullptr) {
  const auto masks = quotes.stage_masks(circuit, p);
  // Single decision source: the plan's stage_decisions. Cost probes inside
  // plan() carry transient stage cuts without decisions; derive those once
  // through the same builder (with the limits topology) and use them here.
  const std::vector<pauli_orbit::StageScheduleDecision> derived_decisions =
      p.stage_decisions.size() == p.stages.size()
          ? std::vector<pauli_orbit::StageScheduleDecision>{}
          : pauli_orbit::build_stage_decisions(
                p, masks, static_cast<int>(ranks), ExecutorPolicy::kRoundRobin,
                p.config.alias_mode, limits.topology);
  const std::vector<pauli_orbit::StageScheduleDecision>& decisions =
      derived_decisions.empty() ? p.stage_decisions : derived_decisions;
  const auto workspace = workspace_shape(p);
  const unsigned b = p.layout.block_qubits;
  const std::uint64_t block_amplitudes = std::uint64_t{1} << b;
  const std::uint64_t chunk_count = (block_amplitudes + (std::uint64_t{1} << 16) - 1) >> 16;
  const std::size_t alias_batch_blocks = std::max<std::size_t>(1, 32 / chunk_count);
  constexpr double kUnitBytes = double(16ull << 20);
  constexpr double kTrafficScale = 32.;
  const bool lossy = options.fidelity_error_budget > 0.;
  const auto alias =
      lossy ? pauli_orbit::alias_workspace_requirement(p, decisions, workspace,
                                                       alias_batch_blocks)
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
    const auto& first_decision = decisions.front();
    offers = stage_fidelity::make_stage_offers(
        options.fidelity_error_budget, controller, first, p.stages.size(),
        compression::numeric_bound(
            b, stage_block_bound(p.layout, p.stages.front().inner, first_decision.schedule),
            ranks));
  }
  const bool raw = first.exact || (!p.stages.empty() && !offers.has_value());
  const PacketModel packets{raw || !offers ? 0. : offers->window.direction};
  // Bound the predicted support at every storage boundary. A sparse final
  // state alone says nothing about earlier encode/reload work.
  constexpr unsigned compact_bits = 3;
  bool compact = !raw && lossy && options.codec == "native" && !p.stages.empty();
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
  PipelineReuse reuse;
  double tail = 0.;
  std::vector<std::uint32_t> previous_inner;
  StageSchedule previous_schedule;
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
    const pauli_orbit::StageScheduleDecision& decision = decisions[i];
    const double groups = static_cast<double>(decision.schedule.max_held_groups());
    const double share = groups / all_groups;
    // Geometry (pairing for ownership) always follows the decision; the
    // trial payload saving only applies when this stage actually runs lossy.
    const bool paired = decision.trial_active && !raw;
    const bool cross_group = decision.schedule.pair;
    const auto flip = cross_group ? masks[i].flip & outer : 0;
    double active = groups;
    PlacementLoad load;
    load.active_groups = all_groups;
    Support stage_support(p.layout.num_qubits);
    if (!raw) {
      const auto hidden = inner | ((std::uint64_t{1} << b) - 1);
      stage_support = quotes.support_at(circuit, s.first_op);
      load.active_groups = std::ldexp(1., stage_support.projected_bits(hidden));
      active = std::ceil(load.active_groups * share);
      // During detailed scoring use the affine image of the actual rank
      // coordinates. Equal group counts do not imply equal useful work.
      if (placement || (use != Quote::Search && ranks > 1 && active < groups)) {
        load.image = stage_support.image();
        active = busiest_rank(decision.schedule, load, owner_bits(p, i, decision.schedule));
      }
      if (s.last_op - s.first_op <= (s.last_op % TrafficCache::kSupportStride)) {
        for (auto j = s.first_op; j < s.last_op; ++j) stage_support.apply(circuit.ops[j]);
      } else {
        stage_support = quotes.support_at(circuit, s.last_op);
      }
    }
    const double consecutive = count == 1 ? 1. :
        std::min(active, active_run(outer, prior, paired ? flip : 0));
    const auto moved =
        i ? moved_fractions_for_schedules(p.layout, previous_inner, previous_schedule,
                                          s.inner, decision.schedule, ranks,
                                          limits.topology.get())
          : MovedFractions{};
    const double moved_total = moved.intra + moved.inter;
    previous_inner = s.inner;
    previous_schedule = decision.schedule;
    const double bytes = std::ldexp(8., w);
    const double batches = std::max(1., bytes / kUnitBytes);
    reuse.observe(active, consecutive, batches);
    const auto quote =
        quotes.quotes.try_emplace(TrafficKey{s.first_op, s.last_op, inner, prior & outer}, 0.);
    if (quote.second) quote.first->second = native_stage_traffic(s, p.layout, prior) / kTrafficScale;
    const double passes = quote.first->second;
    prior |= inner;

    // Exact persistence visits every block, including zeros.
    const auto shape = raw ? Shape{static_cast<unsigned>(p.layout.num_qubits - b), b, false}
                           : stage_support.shape(b);
    compact = compact && shape.block_bits + shape.within_bits <= compact_bits;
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
    if (placement) {
      load.group_work = (reload_passes + store) * batches + gate + 2.;
      load.input_units = ((previous_payload[0] + previous_payload[1]) * .5 + headers) /
                         ranks / kUnitBytes;
      load.work = {0., reload_passes * batches, gate, store * batches};
      load.workspace_priced = !raw && !options.host_memory_budget_mb &&
                              !options.window_host_budget_mb;
      load.headers = headers / kUnitBytes;
      for (unsigned k = 0; k < 2; ++k) load.payload[k] = previous_payload[k] / kUnitBytes;
      placement->push_back(load);
    }
    double serial = 0.;
    for (unsigned m = 0; m < count; ++m) {
      auto& path = paths[m];
      const double run = m ? consecutive : 1.;
      path.cost.gate_passes += active * gate;
      // No alias work credit here: the packet model already halves the
      // resident payload of paired groups, and encoding still performs the
      // full compare/decode work (store/reload passes above). First-touch
      // owner traffic is charged through the placement-aware exchange term
      // below via moved_fractions_for_schedules.
      const double work = active / run * pipeline_cost(
          run, reload_passes * batches, gate, store * batches, path.direct && moved_total == 0.);
      if (placement) placement->back().aggregate[m] = work;
      path.cost.work += groups + 2. * active + groups * batches + work;
      if (m == 0) serial = work;
      else if (use == Quote::FinalHandoff)
        path.cost.work += exposed_overlap(serial, work, moved_total);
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
        if (placement)
          placement->back().aggregate[m] += .5 * kTransferPassesPerUnit * exchange / kUnitBytes;
        path.cost.remote[k] += moved.inter * (previous_payload[k] + headers) / ranks / kUnitBytes;
        if (m && !k) path.direct = contiguous && path.pool[k].on_host == 0.;
      }
      previous_payload[k] = packet.payload;
    }
  }
  if (use == Quote::FinalHandoff && count == 2) {
    // Stress the earlier receive: require the remaining overlap to cover
    // one nominal exchange becoming exposed on the critical path. This
    // reserve is used only for bank admission, never to price a cut.
    paths[1].cost.work += kTransferPassesPerUnit * paths[1].cost.exchange[0];
  }
  auto best = paths[0].cost;
  if (count == 2 && price(paths[1].cost) < price(best)) {
    best = paths[1].cost;
    best.pipeline_amortized = reuse.worthwhile(paths[0].cost, best, bank / kUnitBytes);
    if (use != Quote::Search && !best.pipeline_amortized) best = paths[0].cost;
  }
  if (compact && best.execution_workspace() == WorkspaceMode::kSingle)
    best.codec_batch_cap = 1u << compact_bits;
  best.work += tail;
  return best;
}

Cost estimate(const Circuit& circuit, const ExecutionPlan& p, const NativePlanLimits& limits,
              const Options& options, unsigned ranks, TrafficCache& quotes, bool execution_price) {
  return evaluate(circuit, p, limits, options, ranks, quotes,
                  execution_price ? Quote::Execution : Quote::Search);
}

double refine_candidate(const Circuit& circuit, ExecutionPlan& p, const NativePlanLimits& limits,
                        const Options& options, unsigned ranks) {
  std::vector<PlacementLoad> loads;
  loads.reserve(p.stages.size());
  TrafficCache quotes;
  const auto before = evaluate(circuit, p, limits, options, ranks, quotes, Quote::Execution, &loads);
  if (!std::isfinite(price(before)) || loads.size() != p.stages.size()) return price(before);
  auto proposed = placement_path(p, loads, limits);
  const auto original_score = refine_windows(p, loads, limits, before);
  if (proposed.empty()) return original_score;
  auto original = p.stage_decisions;
  for (std::size_t i = 0; i < proposed.size(); ++i)
    p.stage_decisions[i].schedule = std::move(proposed[i]);
  loads.clear();
  const auto after = evaluate(circuit, p, limits, options, ranks, quotes, Quote::Execution, &loads);
  const auto score = refine_windows(p, loads, limits, after);
  const bool cheaper = price(after) < .98 * price(before) ||
                       (score < .98 * original_score && price(after) <= price(before));
  if (cheaper &&
      after.movement[1] <= before.movement[1] && after.remote[1] <= before.remote[1]) {
    p.config.workspace = after.execution_workspace();
    p.config.codec_batch_cap = after.codec_batch_cap;
    return score;
  }
  p.stage_decisions = std::move(original);
  return original_score;
}

bool pipeline_fits_handoffs(const Circuit& circuit, const ExecutionPlan& plan,
                            const NativePlanLimits& limits, const Options& options,
                            unsigned ranks) {
  TrafficCache quotes;
  return evaluate(circuit, plan, limits, options, ranks, quotes,
                  Quote::FinalHandoff).execution_workspace() == WorkspaceMode::kPipeline;
}

ExecutionPlan select_alias_mode(const Circuit& circuit, const ExecutionPlan& base,
                                       const NativePlanLimits& limits, const Options& options,
                                       unsigned ranks, TrafficCache& quotes) {
  if (base.stages.empty()) return base;
  const bool lossy = options.codec == "native" && options.fidelity_error_budget > 0.0;
  const auto select_off = [&] {
    ExecutionPlan off = base;
    off.config.alias_mode = AliasMode::kOff;
    off.stage_decisions = pauli_orbit::build_stage_decisions(
        off, {}, static_cast<int>(ranks), ExecutorPolicy::kRoundRobin, AliasMode::kOff,
        limits.topology);
    return off;
  };
  if (!lossy) return select_off();
  const auto masks = quotes.stage_masks(circuit, base);
  const AliasMode modes[] = {AliasMode::kOff, AliasMode::kWithinGroupOnly, AliasMode::kFull};
  bool have = false;
  Cost best_cost;
  const auto resident = [&](const ExecutionPlan& p, std::size_t i) {
    return pauli_orbit::proves_global_residency(
        p.layout, p.stages[i - 1].inner, p.stage_decisions[i - 1].schedule,
        p.stages[i].inner, p.stage_decisions[i].schedule, ranks, limits.topology.get());
  };
  ExecutionPlan best = base;
  for (const AliasMode mode : modes) {
    ExecutionPlan trial = base;
    trial.config.alias_mode = mode;
    trial.stage_decisions = pauli_orbit::build_stage_decisions(
        trial, masks, static_cast<int>(ranks), ExecutorPolicy::kRoundRobin, mode,
        limits.topology);
    // Compare alias layouts on the banks they can actually use. The
    // placement and owner storage can differ even with the same cuts.
    const auto cost = estimate(circuit, trial, limits, options, ranks, quotes, true);
    if (!std::isfinite(price(cost))) continue;
    if (have && price(cost) >= price(best_cost)) {
      if (mode != AliasMode::kFull || !limits.topology || !limits.topology->multi_node() ||
          !prefer_remote_savings(cost, best_cost)) continue;
      // Never sacrifice an exchange-free boundary for this tie-break.
      bool loses_residency = false;
      for (std::size_t i = 1; i < trial.stages.size(); ++i) {
        if (resident(best, i) && !resident(trial, i)) {
          loses_residency = true;
          break;
        }
      }
      if (loses_residency) continue;
    }
    have = true;
    best_cost = cost;
    best = std::move(trial);
  }
  return have ? best : select_off();
}

ExecutionPlan select(const Circuit& circuit, const Options& options, int ranks,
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
  auto best = plan(circuit, options, ranks, score, streamed, limits.topology);
  if (best.stages.empty()) return best;
  best = select_alias_mode(circuit, best, limits, options, ranks, quotes);
  const auto baseline = estimate(circuit, best, limits, options, ranks, quotes);
  best.config.workspace = baseline.execution_workspace();
  best.config.codec_batch_cap = baseline.codec_batch_cap;
  if (!options.group_qubits && best.config.group_qubits >= streamed) {
    double minimum = price(baseline);
    for (unsigned cap = std::max(streamed, best.config.group_qubits) + 1;
         cap <= std::min<unsigned>(ceiling, circuit.num_qubits); ++cap) {
      auto trial = plan(circuit, options, ranks, {}, cap, limits.topology);
      if (trial.config.group_qubits < cap) break;  // rank parallelism limit
      trial = select_alias_mode(circuit, trial, limits, options, ranks, quotes);
      const auto cost = estimate(circuit, trial, limits, options, ranks, quotes);
      const double value = wide_price(cost, baseline);
      if (value < minimum) {
        minimum = value;
        trial.config.workspace = cost.execution_workspace();
        trial.config.codec_batch_cap = cost.codec_batch_cap;
        best = std::move(trial);
      }
    }
  }
  if (!options.group_qubits && limits.topology && limits.topology->multi_node()) {
    unsigned actual_peak = resolved_b;
    bool has_single_window_exchange = false;
    for (std::size_t i = 0; i < best.stages.size(); ++i) {
      const unsigned width = resolved_b + static_cast<unsigned>(best.stages[i].inner.size());
      actual_peak = std::max(actual_peak, width);
      const std::uint64_t groups = std::uint64_t{1} << (circuit.num_qubits - width);
      if (i > 0 && groups <= static_cast<std::uint64_t>(ranks)) {
        has_single_window_exchange = true;
      }
    }
    if (has_single_window_exchange && actual_peak > min_gate_width) {
      auto narrow = plan(circuit, options, ranks, score, actual_peak - 1, limits.topology);
      if (!narrow.stages.empty() && narrow.stages.size() != best.stages.size()) {
        narrow = select_alias_mode(circuit, narrow, limits, options, ranks, quotes);
        const auto cur_cost = estimate(circuit, best, limits, options, ranks, quotes, true);
        const auto alt_cost = estimate(circuit, narrow, limits, options, ranks, quotes, true);
        if (price(alt_cost) < price(cur_cost)) {
          narrow.config.workspace = alt_cost.execution_workspace();
          narrow.config.codec_batch_cap = alt_cost.codec_batch_cap;
          best = std::move(narrow);
        }
      }
    }
  }
  return best;
}

// A wide logical block still has four codec chunks. It earns its keep
// when most of the logical directory is empty, not from fewer device calls.
void consider_wide_blocks(const Circuit& active, const Options& options, int ranks,
                          const NativePlanLimits& limits, ExecutionPlan& best) {
  if (limits.usable <= limits.wide_surcharge) return;
  const double passes = active_state_passes(active, best);
  if (16. * passes > best.stages.size()) return;

  auto wide = limits;
  wide.usable -= limits.wide_surcharge;
  Options probe = options;
  probe.block_qubits = NativePlanLimits::kWideBlock;
  // Keep the winning gate order and independently re-search stage cuts,
  // workspace width, alias decisions, placement and bank count at this b.
  auto trial = select(active, probe, ranks, wide);
  if (trial.stages.empty() || trial.stages.size() > best.stages.size() ||
      trial.config.alias_mode != AliasMode::kOff ||
      workspace_shape(trial).qubits > workspace_shape(best).qubits ||
      active_state_passes(active, trial) > passes) return;
  // The incumbent has already had its rank placement refined.
  if (ranks > 1 && !std::isfinite(refine_candidate(active, trial, wide, probe, ranks))) return;
  if (scratch_units(trial) > scratch_units(best)) return;

  TrafficCache current_cache, trial_cache;
  const auto before = estimate(active, best, limits, options, ranks, current_cache, true);
  const auto after = estimate(active, trial, wide, probe, ranks, trial_cache, true);
  if (!std::isfinite(price(before)) || !std::isfinite(price(after)) ||
      !(price_with_scratch(after, trial) <= price_with_scratch(before, best)) ||
      !safe_block_cost(after, before)) return;
  if (ranks > 1 && trial.config.workspace == WorkspaceMode::kPipeline &&
      !pipeline_fits_handoffs(active, trial, wide, probe, ranks)) return;
  trial.source_indices = best.source_indices;
  best = std::move(trial);
}

namespace {
// Only charge each nominal alias on the first window that needs its owner.
// This is a cost estimate. Runtime delivery still uses certified alias records.
struct TouchScore {
  Cost cost;
  double score = 0., first = 0.;
  std::vector<double> boundary;
};

TouchScore touch_score(const Circuit& circuit, const ExecutionPlan& p,
                       const NativePlanLimits& limits, const Options& options, unsigned ranks) {
  TouchScore result;
  TrafficCache cache;
  std::vector<PlacementLoad> loads;
  result.cost = evaluate(circuit, p, limits, options, ranks, cache, Quote::Execution, &loads);
  result.score = price_with_scratch(result.cost, p);
  result.boundary.resize(p.stages.size());
  if (!std::isfinite(result.score) || loads.size() != p.stages.size()) return result;
  const bool dual = p.config.workspace == WorkspaceMode::kPipeline;
  for (std::size_t i = 1; i < loads.size(); ++i) {
    const auto& prev = p.stage_decisions[i - 1];
    const auto& schedule = p.stage_decisions[i].schedule;
    const auto& load = loads[i];
    const auto moved =
        moved_fractions_for_schedules(p.layout, p.stages[i - 1].inner, prev.schedule,
                                      p.stages[i].inner, schedule, ranks, limits.topology.get());
    if (!moved.inter || !load.active_groups) continue;
    const auto windows = schedule.group_count / ranks;
    // Bound detailed replay. For partial occupancy keep the aggregate time
    // and estimate only the first window's remote payload.
    const bool full = load.workspace_priced && load.active_groups == schedule.group_count &&
                      windows && windows <= 128 && windows * ranks == schedule.group_count;
    bool pairs = false;
    if (full && prev.trial_active && schedule.pair && prev.block_xor && windows % 2 == 0) {
      const BlockGroupIterator target(p.layout, p.stages[i].inner);
      pairs = target.locate(prev.block_xor).group == schedule.group_xor;
    }
    const double weight =
        kTransferPassesPerUnit * (moved.intra * limits.exchange_multiplier +
                                  moved.inter * limits.inter_node_exchange_multiplier);
    const double count =
        full ? static_cast<double>(windows) : std::max(1., std::ceil(load.active_groups / ranks));
    const double headers = load.headers / schedule.group_count;
    std::vector<WindowWork> work(full ? windows : 0, load.work);
    double elapsed = 0.;
    for (unsigned k = 0; k < 2; ++k) {
      // The stress scenario charges both visits at full payload.
      const bool reuse = pairs && k == 0;
      const double per = load.payload[k] / (ranks * count);
      const double first = moved.inter * per * (reuse ? 2. : 1.);
      result.first += .5 * first;
      result.boundary[i] += .5 * first;
      if (!full) continue;
      for (std::size_t w = 0; w < windows; ++w) {
        const double factor = reuse ? (w % 2 ? 0. : 2.) : 1.;
        work[w].exchange = weight * (per * factor + headers);
      }
      elapsed += .5 * window_time(work, dual);
    }
    // Replace the matching term only. Retain half the nominal overlap
    // credit for host-side packing and imperfect progress.
    if (full) {
      const double delta = elapsed - load.aggregate[dual];
      result.score += delta < 0. ? .5 * delta : delta;
    }
  }
  return result;
}
}  // namespace

void consider_first_touch(const Circuit& circuit, const Options& options, int ranks,
                          const NativePlanLimits& limits, ExecutionPlan& best,
                          std::optional<Circuit>& replacement) {
  const auto n = best.stages.size();
  if (!can_search_pairs(options, ranks, limits, best) || n > 32 ||
      best.stage_decisions.size() != n || !has_pair_trial(best))
    return;
  const auto& current = replacement ? *replacement : circuit;
  const auto b = best.layout.block_qubits;
  const auto peak = workspace_shape(best).qubits;
  const auto original = touch_score(current, best, limits, options, ranks);
  if (!std::isfinite(original.score) || original.first < 1.) return;
  auto minimum = original.score;
  std::optional<ExecutionPlan> selected;
  std::optional<Circuit> revised;
  // A narrowed group is only useful when the whole plan survives both
  // memory forecasts and does not increase pessimistic remote volume.
  auto consider = [&](const Circuit& c, const std::vector<std::size_t>& ends,
                      const std::vector<std::size_t>& indices, unsigned limit, bool changed) {
    auto candidate = price_order(c, options, ranks, limits, limit, ends);
    if (!candidate) return;
    auto& trial = candidate->plan;
    trial.source_indices = indices;
    if (!std::isfinite(refine_candidate(c, trial, limits, options, ranks))) return;
    const auto next = touch_score(c, trial, limits, options, ranks);
    const bool safe = next.cost.movement[0] <= original.cost.movement[0] &&
                      next.cost.movement[1] <= original.cost.movement[1] &&
                      next.cost.remote[1] <= original.cost.remote[1] + 1e-8 &&
                      next.cost.remote[0] <= original.cost.remote[0] * 1.01 + 1e-8;
    if (!safe || !(next.score < minimum)) return;
    if (next.score > .995 * original.score && next.first > .90 * original.first) return;
    minimum = next.score;
    selected = std::move(trial);
    if (changed)
      revised = c;
    else
      revised.reset();
  };
  std::vector<std::size_t> ends;
  for (const auto& st : best.stages) ends.push_back(st.last_op);
  if (auto order = pack_ready(circuit, b, peak, n + 1, {}))
    consider(order->circuit, order->ends, order->source_indices, peak, true);
  if (peak > b + 2) {
    if (auto narrow = pack_ready(circuit, b, peak - 1, n + 2, {}))
      consider(narrow->circuit, narrow->ends, narrow->source_indices, peak - 1, true);
  }
  // Probe at most three boundaries. In each direction try the nearest
  // legal cut that changes either working set without reordering gates.
  auto pressure = original.boundary;
  for (int pass = 0; pass < 3; pass++) {
    const auto it = std::max_element(pressure.begin(), pressure.end());
    if (!(*it > 0)) break;
    const std::size_t i = it - pressure.begin();
    *it = 0.;
    const auto a = best.stages[i - 1].first_op, mid = ends[i - 1], z = ends[i];
    std::vector<std::uint64_t> left(z - a + 1), right(z - a + 1);
    for (auto j = a; j < z; ++j) {
      std::uint64_t mask = 0;
      for (auto bit : mixing_qubits(current.ops[j]))
        if (bit >= b) mask |= std::uint64_t{1} << bit;
      left[j + 1 - a] = left[j - a] | mask;
      right[j - a] = mask;
    }
    for (auto j = z; j > a; --j) right[j - 1 - a] |= right[j - a];
    for (int dir : {-1, 1}) {
      for (auto j = mid; dir < 0 ? j > a + 1 : j + 1 < z;) {
        if (dir < 0)
          --j;
        else
          ++j;
        const auto l = left[j - a], r = right[j - a];
        if (b + std::max(__builtin_popcountll(l), __builtin_popcountll(r)) > peak) break;
        if (l == left[mid - a] && r == right[mid - a]) continue;
        auto trial_ends = ends;
        trial_ends[i - 1] = j;
        consider(current, trial_ends, best.source_indices, peak, false);
        break;
      }
    }
  }
  if (selected) {
    best = std::move(*selected);
    if (revised) replacement = std::move(revised);
  }
}

}  // namespace compqsim::schedule_cost
