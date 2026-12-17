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
#include "planner/planner.hpp"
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
  std::array<double, 2> movement{};  // estimated host traffic, in batches
  double gate_passes = 0.;  // unhidden volume, before overlap discounts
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

// Express transfers in native batch passes. Give nominal and stress scenarios equal
// weight at 16 device passes per transferred batch. This is a ranking proxy, never an admission cap.
inline double price(const Cost& cost) {
  return cost.work + 16. * (cost.movement[0] + cost.movement[1]) / 2.;
}

// A wider workspace may eliminate codec passes while doing more gate
// work on previously skipped groups. Rank it against the streamed plan
// under both nominal prices and a stress case that charges one extra
// pass per additional gate pass. This is a heuristic, not admission.
inline double wide_price(const Cost& trial, const Cost& streamed) {
  return price(trial) + std::max(0., trial.gate_passes - streamed.gate_passes);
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
  constexpr std::size_t batch_blocks = 32;
  const double block = std::ldexp(8., b);
  const double batch = block * batch_blocks;
  const bool lossy = options.fidelity_error_budget > 0.;
  const auto alias = lossy ? pauli_orbit::alias_workspace_requirement(p, workspace, ranks, &masks)
                           : pauli_orbit::AliasWorkspaceRequirement{};
  Cost cost;
  // Subtract the mandatory footprint before ranking. Packet storage may
  // spill, but a workspace or a pinned orbit owner cannot.
  auto room_bytes = limits.usable;
  const auto reserve = [&](std::uint64_t count, std::uint64_t bytes) {
    if (count && bytes > room_bytes / count) return false;
    room_bytes -= count * bytes;
    return true;
  };
  if (workspace.qubits >= std::numeric_limits<std::uint64_t>::digits - 3 ||
      !reserve(alias.blocks, limits.metadata_per_block) ||
      !reserve(alias.owner_blocks, std::uint64_t{8} << b) ||
      !reserve(std::min(alias.reload_blocks, batch_blocks), limits.reload_per_block) ||
      !reserve(1, std::uint64_t{8} << workspace.qubits)) {
    cost.work = std::numeric_limits<double>::infinity();
    return cost;
  }
  const auto bank = std::uint64_t{8} << workspace.qubits;
  const bool overlap = lossy && workspace.max_groups > ranks && bank <= room_bytes;

  const auto first = compression::ErrorController(options.fidelity_error_budget, p.stages.size(),
                                                  options.fidelity_strategy).proposal();
  const PacketModel packets{first.exact ? 0. : first.window.direction};
  Support support(p.layout.num_qubits);
  std::uint64_t prior = 0;
  Residency pool[2];
  double tail = 0.;
  std::uint64_t previous_outer = 0;
  std::array<double, 2> previous_payload{};
  const double headers = std::ldexp(double(compression::kEnvelopePrefixSize), p.layout.num_qubits - b);
  bool direct = false;
  double reload_passes = 0.;
  for (std::size_t i = 0; i < p.stages.size(); ++i) {
    const auto& s = p.stages[i];
    const unsigned w = b + s.inner.size();
    std::uint64_t inner = 0;
    for (auto bit : s.inner) inner |= std::uint64_t{1} << bit;
    const double all_groups = std::ldexp(1., p.layout.num_qubits - w);
    const double groups = std::ceil(all_groups / ranks);
    const double share = groups / all_groups;
    const auto outer = ((std::uint64_t{1} << p.layout.num_qubits) - (std::uint64_t{1} << b)) & ~inner;
    const auto schedule = !first.exact
        ? pauli_orbit::stage_alias_schedule(p.layout, s.inner, masks[i], i, p.stages.size(),
                                            static_cast<int>(ranks), true)
        : pauli_orbit::StageAliasSchedule{};
    const bool paired = schedule.local_pairs() || schedule.cross_card;
    const auto flip = schedule.group_xor ? masks[i].flip & outer : 0;
    const double live = std::ldexp(1., support.projected_bits(inner | ((std::uint64_t{1} << b) - 1)));
    const double active = std::ceil(live * share);
    // Without a second bank every group must drain before the next reload.
    const auto run = overlap ? std::min(active, active_run(outer, prior, schedule.group_order ? flip : 0))
                             : 1.;
    const double moved = i ? moved_fraction(previous_outer, outer, ranks) : 0.;
    previous_outer = outer;
    const double bytes = std::ldexp(8., w);
    const double batches = std::max(1., bytes / batch);
    const auto quote = quotes.try_emplace({s.first_op, s.last_op}, 0.);
    if (quote.second) quote.first->second = native_stage_traffic(s, p.layout, prior) / double(batch_blocks);
    const double passes = quote.first->second;
    cost.gate_passes += active * batches * passes;
    prior |= inner;

    const double room = overlap && i < workspace.narrow_begin ? room_bytes - bank : room_bytes;
    for (auto j = s.first_op; j < s.last_op; ++j) support.apply(circuit.ops[j]);
    const auto shape = support.shape(b);
    // A sparse/constant template bypasses the quantizer. Dense input needs
    // the screen, quantization, packing, moments and packet management.
    const bool simple = packets.direction > 0. &&
                        (shape.constant || (1u << shape.within_bits) <=
                                               compression::template_wire::kMaxSparseEntries);
    const bool real = shape.real;
    const double store = simple ? 3. : real ? 11. : 12.;
    // Skipped groups visit the block directory but launch no device work.
    // Account for one late full producer group: all windows must finish
    // before the next stage may publish, even when average costs tie.
    // A rank with only one group already pays the full drain in pipeline_cost.
    if (groups > 1.) tail = std::max(tail, batches * store);
    cost.work += groups + 2. * active + groups * batches +
                 active / run *
                     pipeline_cost(run, reload_passes * batches, passes * batches, store * batches,
                                   direct && moved == 0.);
    direct = !paired && !real && !simple &&
             shape.block_bits == p.layout.num_qubits - b;
    reload_passes = direct ? 2. : simple ? 1. : 4.;
    for (unsigned k = 0; k < 2; ++k) {
      const auto packet = packets.estimate(shape, w, paired, schedule.group_xor != 0, k);
      const double exchange = moved * (previous_payload[k] + headers) / ranks;
      const double spill = pool[k].advance(share * packet.resident, packet.group, room,
                                           packet.temporary);
      cost.movement[k] += (spill + exchange) / batch;
      previous_payload[k] = packet.payload;
    }
    direct = direct && pool[0].on_host == 0.;
  }
  cost.work += tail;
  return cost;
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
  const auto streamed = std::max<unsigned>(kDefaultGroupQubits, ceiling - 2);
  auto best = plan(circuit, options, ranks, score, streamed);
  if (options.group_qubits || best.config.group_qubits < streamed ||
      circuit.num_qubits <= streamed || best.stages.empty()) return best;

  const auto baseline = estimate(circuit, best, limits, options, ranks, quotes);
  double minimum = price(baseline);
  for (unsigned cap = streamed + 1; cap <= std::min<unsigned>(ceiling, circuit.num_qubits); ++cap) {
    auto trial = plan(circuit, options, ranks, {}, cap);
    if (trial.config.group_qubits < cap) break;  // rank parallelism limit
    const auto cost = estimate(circuit, trial, limits, options, ranks, quotes);
    const double value = wide_price(cost, baseline);
    if (value < minimum) {
      minimum = value;
      best = std::move(trial);
    }
  }
  return best;
}

}  // namespace compqsim::schedule_cost
