#pragma once

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/pauli_orbit_plan.hpp"
#include "compression/envelope_format.hpp"
#include "compression/stage_fidelity.hpp"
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

// A span determines both its minimal inner mask and the preceding mixing
// mask. Cache fusion quotes only during planning of this one circuit.
using TrafficCache = std::map<std::pair<std::size_t, std::size_t>, double>;
inline Cost estimate(const Circuit& circuit, const ExecutionPlan& p, const NativePlanLimits& limits,
                     const Options& options, unsigned ranks, TrafficCache& quotes) {
  const auto masks = pauli_orbit::stage_masks(circuit, p);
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
    const auto first_decision = pauli_orbit::decide_stage_schedule(
        p.layout, p.stages.front().inner,
        !masks.empty() ? masks.front() : pauli_orbit::Mask{},
        static_cast<int>(ranks), ExecutorPolicy::kRoundRobin, true);
    offers = stage_fidelity::make_stage_offers(
        options.fidelity_error_budget, controller, first, p.stages.size(),
        compression::numeric_bound(
            b, stage_block_bound(p.layout, p.stages.front().inner, first_decision.schedule),
            ranks));
  }
  const bool raw = first.exact || (!p.stages.empty() && !offers.has_value());
  const PacketModel packets{raw || !offers ? 0. : offers->window.direction};
  Support support(p.layout.num_qubits);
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
  std::array<double, 2> previous_payload{};
  const double headers = std::ldexp(double(compression::kEnvelopePrefixSize), p.layout.num_qubits - b);
  double reload_passes = 0.;
  for (std::size_t i = 0; i < p.stages.size(); ++i) {
    const auto& s = p.stages[i];
    const unsigned w = b + s.inner.size();
    std::uint64_t inner = 0;
    for (auto bit : s.inner) inner |= std::uint64_t{1} << bit;
    const double all_groups = std::ldexp(1., p.layout.num_qubits - w);
    const auto decision = pauli_orbit::decide_stage_schedule(
        p.layout, s.inner, masks[i], static_cast<int>(ranks),
        ExecutorPolicy::kRoundRobin, !raw);
    const double groups = static_cast<double>(decision.schedule.max_held_groups());
    const double share = groups / all_groups;
    const auto outer = ((std::uint64_t{1} << p.layout.num_qubits) - (std::uint64_t{1} << b)) & ~inner;
    const bool paired = decision.trial_active;
    const bool cross_group = decision.schedule.pair;
    const auto flip = cross_group ? masks[i].flip & outer : 0;
    double active = groups;
    if (!raw) {
      const auto hidden = inner | ((std::uint64_t{1} << b) - 1);
      active = std::ceil(std::ldexp(1., support.projected_bits(hidden)) * share);
      for (auto j = s.first_op; j < s.last_op; ++j) support.apply(circuit.ops[j]);
    }
    const double consecutive = count == 1 ? 1. :
        std::min(active, active_run(outer, prior, paired ? flip : 0));
    const double moved = i ? moved_fraction(previous_outer, outer, ranks) : 0.;
    previous_outer = outer;
    const double bytes = std::ldexp(8., w);
    const double batches = std::max(1., bytes / kUnitBytes);
    const auto quote = quotes.try_emplace({s.first_op, s.last_op}, 0.);
    if (quote.second) quote.first->second = native_stage_traffic(s, p.layout, prior) / kTrafficScale;
    const double passes = quote.first->second;
    prior |= inner;

    // Exact persistence visits every block, including zeros.
    const auto shape = raw ? Shape{static_cast<unsigned>(p.layout.num_qubits - b), b, false}
                           : support.shape(b);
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
                                       store * batches, path.direct && moved == 0.);
    }
    // Decode prices describe the previous representation, even if the
    // next stage changes its group width or storage representation.
    // Alias reconstruction permutes the mate half after decoding.
    reload_passes = ((raw || sparse || constant) ? 1. : real ? 2.6 : 3.6) + (paired ? .5 : 0.);
    const double exchange_mult = std::max(0., limits.exchange_multiplier);
    for (unsigned k = 0; k < 2; ++k) {
      const auto packet = packets.estimate(shape, w, paired, cross_group, k, b);
      const double exchange = moved * (previous_payload[k] + headers) / ranks;
      for (unsigned m = 0; m < count; ++m) {
        auto& path = paths[m];
        const double room = m && i < workspace.narrow_begin ? room_bytes - bank : room_bytes;
        const double spill = path.pool[k].advance(share * packet.resident, packet.group, room,
                                                  packet.temporary);
        path.cost.movement[k] += spill / kUnitBytes;
        path.cost.exchange[k] += exchange_mult * exchange / kUnitBytes;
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
  // Search balanced cuts where two banks, an orbit snapshot and a packet
  // group can coexist. A one-pass candidate must not prune this search.
  const auto streamed = std::max<unsigned>(kDefaultGroupQubits, ceiling > 2 ? ceiling - 2 : 0);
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
