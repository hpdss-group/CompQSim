#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

#include "planner/gate_semantics.hpp"
#include "planner/layer_schedule.hpp"
#include "planner/parity_orientation.hpp"

namespace compqsim {
namespace {

using Mask = std::uint64_t;
constexpr std::size_t kBeamWidth = 8;
constexpr std::size_t kDepth = 16;
unsigned count(Mask x) { return __builtin_popcountll(x); }

struct Atom {
  std::size_t begin, size, region;
  Mask wires, mixing, alternate;
};

// Implicit edges connect consecutive users of each wire. A phase sandwich
// never straddles a barrier or exposes an intermediate state to another gate.
std::vector<Atom> dependencies(const Circuit& c) {
  std::vector<Atom> out;
  std::size_t region = 0;
  for (std::size_t i = 0; i < c.ops.size();) {
    while (region < c.barriers.size() && c.barriers[region].before_op_index <= i)
      ++region;
    const auto end = region < c.barriers.size() ? c.barriers[region].before_op_index : c.ops.size();
    const auto& op = c.ops[i];
    Mask wires = 0, mixing = 0;
    for (auto q : op.qubits)
      wires |= Mask{1} << q;
    for (auto q : mixing_qubits(op))
      mixing |= Mask{1} << q;
    const std::size_t span = parity_at(c, i, end) ? 3 : 1;
    out.push_back({i, span, region, wires, mixing, span == 3 ? wires ^ mixing : mixing});
    i += span;
  }
  return out;
}

struct Path {
  std::vector<std::size_t> pending, order, flips, cuts;
  Mask inner = 0, active = 0;
  double cost = 0., priority = 0.;
};

struct Policy {
  Mask allowed;
  bool defer_low;
  bool reverse;
};

// Reserve already external coordinates, vary the first expansion and
// consider both ends of the interaction order. These are proposals only.
std::vector<Policy> policies(const Path& p, const std::vector<Atom>& atoms, Mask high,
                             unsigned capacity, unsigned rank_bits) {
  Mask first = 0, last = 0, reuse = p.inner;
  for (auto i : p.pending) {
    const auto bits = atoms[i].mixing & high;
    if (count(first | bits) <= capacity) first |= bits;
    if (count(reuse | bits) <= capacity) reuse |= bits;
  }
  for (auto i = p.pending.rbegin(); i != p.pending.rend() && count(last) < capacity; ++i) {
    const auto bits = atoms[*i].mixing & high;
    if (count(last | bits) <= capacity) last |= bits;
  }
  std::vector<Policy> policies{{high, false, false}, {high, false, true}, {last, false, false}};
  if (reuse != first) policies.push_back({reuse, false, false});
  if (p.cuts.empty()) {
    policies.push_back({first, true, false});
    policies.push_back({last, true, true});
    if (rank_bits && rank_bits < capacity) {
      Mask seed = 0;
      for (auto i : p.pending) {
        seed |= atoms[i].mixing & high;
        if (count(seed) >= rank_bits) break;
      }
      policies.push_back({seed, true, false});
    }
  }
  return policies;
}

Path advance(const Path& base, const std::vector<Atom>& atoms, Policy policy, unsigned b,
             unsigned capacity, unsigned rank_bits, Mask high, std::size_t total) {
  Path p = base;
  p.pending.clear();
  p.inner = 0;
  Mask blocked = 0;
  for (auto i : base.pending) {
    const auto& a = atoms[i];
    const bool barrier = !p.pending.empty() && a.region != atoms[p.pending.front()].region;
    auto fits = [&](Mask need) {
      need &= high;
      return !(need & ~policy.allowed) && count(p.inner | need) <= capacity;
    };
    const bool reverse =
        a.alternate != a.mixing && fits(a.alternate) &&
        (!fits(a.mixing) || (policy.reverse && count((a.alternate & high) | p.inner) <=
                                                   count((a.mixing & high) | p.inner)));
    const auto need = reverse ? a.alternate : a.mixing;
    // A skipped atom blocks all its wires, including control dependencies.
    // Unrelated operations still fit until the next barrier.
    if (barrier || (a.wires & blocked) || !fits(need) ||
        (policy.defer_low && (need & ~high) && count(a.wires) == 1)) {
      blocked |= a.wires;
      p.pending.push_back(i);
      continue;
    }
    if (reverse) p.flips.push_back(p.order.size());
    for (std::size_t j = 0; j < a.size; ++j)
      p.order.push_back(a.begin + j);
    p.inner |= need & high;
    if (a.size == 1) p.active |= need;
  }
  if (p.order.size() == base.order.size()) return p;
  p.cuts.push_back(p.order.size());

  // Cheap optimistic work and migration estimate for beam pruning only.
  // Exact support projections, packet forecasts, placement and workspace
  // checks are applied to the surviving schedules by the native planner.
  const auto outer_active = count(base.active & high & ~p.inner);
  const int group_bits = static_cast<int>(count(p.inner)) +
                         std::max(0, static_cast<int>(outer_active) - static_cast<int>(rank_bits));
  const double work = std::ldexp(1., group_bits);
  const auto resident = count(high & ~(base.inner | p.inner));
  const auto lost = rank_bits - std::min(rank_bits, resident);
  const double migration = (1. - std::ldexp(1., -static_cast<int>(lost))) *
                           std::ldexp(1., std::max(0, static_cast<int>(count(base.active)) -
                                                          static_cast<int>(b + rank_bits)));
  p.cost += work * (p.order.size() - base.order.size() + 2.) + migration;
  p.priority = p.cost + static_cast<double>(total - p.order.size()) *
                            std::ldexp(1., std::max(0, static_cast<int>(count(p.active)) -
                                                           static_cast<int>(b + rank_bits)));
  return p;
}

void retain(std::vector<Path>& paths) {
  std::stable_sort(paths.begin(), paths.end(),
                   [](const Path& a, const Path& b) { return a.priority < b.priority; });
  std::vector<Path> best;
  for (auto& p : paths) {
    // Only remove identical hypotheses. Distinct histories can change
    // compression and peak workspace even when the remaining DAG agrees.
    if (std::none_of(best.begin(), best.end(), [&](const Path& q) {
          return p.order == q.order && p.cuts == q.cuts && p.flips == q.flips;
        }))
      best.push_back(std::move(p));
    if (best.size() == kBeamWidth) break;
  }
  paths = std::move(best);
}

}  // namespace

std::vector<LayeredOrder> beam_orders(const Circuit& c, unsigned b, unsigned peak,
                                      unsigned rank_bits, std::size_t max_stages) {
  if (c.ops.empty() || peak <= b || peak > c.num_qubits || max_stages < 2) return {};
  const auto high = ((Mask{1} << c.num_qubits) - 1) & ~((Mask{1} << b) - 1);
  const auto atoms = dependencies(c);
  std::vector<Path> beam(1), complete;
  beam.front().pending.resize(atoms.size());
  std::iota(beam.front().pending.begin(), beam.front().pending.end(), 0);
  for (std::size_t step = 0; !beam.empty() && step < std::min(kDepth, max_stages); ++step) {
    std::vector<Path> next;
    for (const auto& path : beam) {
      for (auto policy : policies(path, atoms, high, peak - b, rank_bits)) {
        auto p = advance(path, atoms, policy, b, peak - b, rank_bits, high, c.ops.size());
        if (p.order.size() == path.order.size()) continue;
        (p.pending.empty() ? complete : next).push_back(std::move(p));
      }
    }
    retain(complete);
    retain(next);
    beam = std::move(next);
  }
  std::vector<LayeredOrder> result;
  for (auto& path : complete) {
    LayeredOrder order{c, std::move(path.cuts), std::move(path.order)};
    for (std::size_t j = 0; j < order.source_indices.size(); ++j)
      order.circuit.ops[j] = c.ops[order.source_indices[j]];
    for (auto i : path.flips)
      reverse_parity(order.circuit, i);
    result.push_back(std::move(order));
  }
  return result;
}

}  // namespace compqsim
