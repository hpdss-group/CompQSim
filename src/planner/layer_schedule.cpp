#include "planner/layer_schedule.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <utility>

#include "planner/gate_semantics.hpp"
#include "planner/parity_orientation.hpp"

namespace compqsim {
namespace {

using Bits = std::uint64_t;

Bits high_writes(const GateOp& gate, unsigned b) {
  Bits mask = 0;
  for (auto q : mixing_qubits(gate))
    if (q >= b) mask |= Bits{1} << q;
  return mask;
}

LayeredOrder materialize_order(const Circuit& circuit, const std::vector<std::size_t>& stage,
                               std::vector<std::size_t> counts) {
  LayeredOrder order{circuit, {}, std::vector<std::size_t>(stage.size())};
  std::size_t offset = 0;
  for (auto& count : counts) {
    const auto size = count;
    count = offset;
    offset += size;
    if (size) order.ends.push_back(offset);
  }
  for (std::size_t i = 0; i < stage.size(); ++i) {
    const auto dst = counts[stage[i]]++;
    order.circuit.ops[dst] = circuit.ops[i];
    order.source_indices[dst] = i;
  }
  return order;
}

}  // namespace

std::optional<LayeredOrder> schedule_layers(const Circuit& circuit, unsigned b,
                                            const std::vector<Bits>& sets) {
  if (sets.empty() || circuit.ops.empty()) return std::nullopt;
  const auto last = sets.size() - 1;
  std::vector<std::size_t> stage(circuit.ops.size());
  std::vector<std::size_t> next(circuit.num_qubits, last);

  // Backward deadlines on the per-wire dependency graph. Delaying a
  // mixing gate keeps its expanded state out of earlier packet exchanges.
  // A barrier bounds every wire, even if it names a subset.
  auto barrier = circuit.barriers.rbegin();
  auto earliest = last;
  auto ceiling = last;
  for (std::size_t i = circuit.ops.size(); i-- > 0;) {
    while (barrier != circuit.barriers.rend() && barrier->before_op_index >= i + 1) {
      ceiling = earliest;
      ++barrier;
    }
    const auto& op = circuit.ops[i];
    auto s = ceiling;
    for (auto q : op.qubits)
      s = std::min(s, next[q]);
    const auto needs = high_writes(op, b);
    while (needs & ~sets[s]) {
      if (s == 0) return std::nullopt;
      --s;
    }
    stage[i] = s;
    earliest = std::min(earliest, s);
    for (auto q : op.qubits)
      next[q] = s;
  }

  // Seed independent inputs early enough to expose parallel groups in
  // the next stage. Delay low-bit expansion until the penultimate stage
  // to keep early exchanges sparse. A single-qubit diagonal can follow
  // its predecessor without adding a mixing bit to the working set.
  std::vector<std::size_t> previous(circuit.num_qubits, 0);
  std::vector<bool> coupled(circuit.num_qubits);
  auto edge = circuit.barriers.begin();
  std::size_t floor = 0, latest = 0;
  std::vector<std::size_t> counts(sets.size());
  for (std::size_t i = 0; i < circuit.ops.size(); ++i) {
    while (edge != circuit.barriers.end() && edge->before_op_index <= i) {
      floor = latest;
      ++edge;
    }
    const auto& op = circuit.ops[i];
    auto& s = stage[i];
    if (op.qubits.size() == 1) {
      const auto q = op.qubits[0];
      const auto mask = high_writes(op, b);
      auto first = std::max(floor, previous[q]);
      if (!coupled[q]) {
        if (q < b && last) first = std::max(first, last - 1);
        while (first < s && (mask & ~sets[first]))
          ++first;
        s = std::min(first, s);
      } else if (!mask) {
        s = first;
      }
    }
    for (auto q : op.qubits) {
      previous[q] = s;
      if (op.qubits.size() > 1) coupled[q] = true;
    }
    ++counts[s];
    latest = std::max(latest, s);
  }

  return materialize_order(circuit, stage, std::move(counts));
}

std::vector<std::vector<Bits>> layer_candidates(const Circuit& circuit, unsigned b, unsigned peak,
                                                unsigned rank_bits) {
  Bits active = 0;
  for (const auto& op : circuit.ops)
    active |= high_writes(op, b);
  const unsigned n = std::bitset<64>(active).count();
  if (peak <= b || n <= peak - b || n > 3 * (peak - b)) return {};

  // Traverse the interaction graph in circuit order. Both orientations
  // of a chain are useful. Include independent wires in deterministic order.
  std::vector<Bits> order;
  const auto append = [&](unsigned q) {
    const auto bit = Bits{1} << q;
    if (bit & active) {
      order.push_back(bit);
      active &= ~bit;
    }
  };
  for (const auto& op : circuit.ops) {
    if (op.qubits.size() > 1)
      for (auto it = op.qubits.rbegin(); it != op.qubits.rend(); ++it)
        append(*it);
  }
  while (active)
    append(__builtin_ctzll(active));
  const auto range = [&](unsigned first, unsigned count) {
    Bits mask = 0;
    for (unsigned i = first; i < first + count; ++i)
      mask |= order[i];
    return mask;
  };
  std::vector<std::vector<Bits>> result;
  const unsigned k = peak - b;
  for (unsigned direction = 0; direction < 2; ++direction) {
    const auto high = range(0, k);
    const auto low = range(n - k, k);
    // The middle stage can retire a rank's worth of bits before the
    // final frontier. All proposals still compete on whole-plan cost.
    const auto shift = std::clamp(rank_bits, 1u, n - k);
    if (shift < k && shift < n - k) result.push_back({high, range(shift, k), low});
    if (n <= 2 * k) result.push_back({high, low});
    // Deeper interaction cones need more shared coordinates. Sweep a
    // narrower stride across the same interaction order. Stop when the
    // two halves already meet, or there are too many stages to be useful.
    for (unsigned stride : {std::max(1u, shift), std::max(1u, k / 4)}) {
      if (stride >= k || n - k <= stride * 2 || n - k > 8 * stride) continue;
      std::vector<Bits> path{high};
      for (auto pos = stride; pos < n - k; pos += stride)
        path.push_back(range(pos, k));
      path.push_back(low);
      if (result.empty() || path != result.back()) result.push_back(std::move(path));
    }
    std::reverse(order.begin(), order.end());
  }
  return result;
}

std::optional<LayeredOrder> pack_ready(const Circuit& circuit, unsigned b, unsigned peak,
                                       std::size_t stage_limit,
                                       const std::vector<std::size_t>& prefix) {
  if (peak <= b || stage_limit < 2 || prefix.size() + 1 >= stage_limit) return std::nullopt;
  const auto capacity = peak - b;
  const auto fits = [=](Bits mask) { return std::bitset<64>(mask).count() <= capacity; };
  std::vector<std::size_t> stage(circuit.ops.size()), counts;
  std::vector<std::size_t> wire(circuit.num_qubits, prefix.size());
  std::vector<Bits> masks;
  std::size_t start = 0;
  for (auto end : prefix) {
    if (end <= start || end >= stage.size()) return std::nullopt;
    std::fill(stage.begin() + start, stage.begin() + end, counts.size());
    counts.push_back(end - start);
    Bits mask = 0;
    for (auto i = start; i < end; ++i)
      mask |= high_writes(circuit.ops[i], b);
    if (!fits(mask)) return std::nullopt;
    masks.push_back(mask);
    start = end;
  }
  auto edge = circuit.barriers.begin();
  std::size_t last_coupling = circuit.ops.size();
  while (last_coupling && circuit.ops[last_coupling - 1].qubits.size() < 2)
    --last_coupling;
  auto floor = prefix.size();
  std::vector<std::size_t> reverse;
  for (auto i = start; i < circuit.ops.size();) {
    while (edge != circuit.barriers.end() && edge->before_op_index <= i) {
      if (counts.size() > prefix.size()) floor = counts.size() - 1;
      ++edge;
    }
    const auto end = edge == circuit.barriers.end() ? circuit.ops.size() : edge->before_op_index;
    const auto& op = circuit.ops[i];
    const bool parity = parity_at(circuit, i, end);
    const unsigned span = parity ? 3 : 1;
    auto s = floor;
    for (auto q : op.qubits)
      s = std::max(s, wire[q]);
    // Only look one open frontier back. This bounds probes per gate even
    // for a deep circuit with many mutually independent wires.
    if (masks.size() >= 2) s = std::max(s, masks.size() - 2);
    auto need = high_writes(op, b);
    const auto place = [&](std::size_t slot) {
      if (fits(masks[slot] | need)) return true;
      if (!parity) return false;
      const auto ctrl = op.qubits[0];
      const auto alternate = ctrl < b ? Bits{0} : Bits{1} << ctrl;
      if (!fits(masks[slot] | alternate)) return false;
      reverse.push_back(i);
      need = alternate;
      return true;
    };
    // Keep interacting gates together until the current stage fills.
    // For a final layer of independent rotations, drain older slots first.
    if (s + 1 < masks.size() && i < last_coupling) {
      if (place(s + 1))
        ++s;
      else if (!place(s))
        s += 2;
    } else {
      while (s < masks.size() && !place(s))
        ++s;
    }
    if (s == masks.size()) {
      if (s + 1 >= stage_limit || !fits(need)) return std::nullopt;
      masks.push_back(0);
      counts.push_back(0);
    }
    masks[s] |= need;
    counts[s] += span;
    for (auto q : op.qubits)
      wire[q] = s;
    for (unsigned j = 0; j < span; ++j)
      stage[i + j] = s;
    i += span;
  }

  auto out = materialize_order(circuit, stage, counts);
  // A triple is assigned atomically. Stable scatter keeps it contiguous.
  if (!reverse.empty()) {
    std::vector<std::size_t> offsets(counts.size());
    for (std::size_t i = 1; i < offsets.size(); ++i)
      offsets[i] = out.ends[i - 1];
    auto flip = reverse.begin();
    for (std::size_t i = start; i < stage.size() && flip != reverse.end(); ++i) {
      auto& where = offsets[stage[i]];
      if (i == *flip) {
        reverse_parity(out.circuit, where);
        ++flip;
      }
      ++where;
    }
  }
  // A narrow suffix turns into many tiny windows. Let it absorb adjacent
  // independent rotations without changing their order or crossing a cut
  // in the frozen prefix.
  if (counts.size() > prefix.size() + 1) {
    auto& cut = out.ends[out.ends.size() - 2];
    const auto begin = out.ends.size() < 3 ? 0 : out.ends[out.ends.size() - 3];
    auto mask = masks.back();
    while (cut > begin + 1 && std::bitset<64>(mask).count() < capacity) {
      const auto& last = out.circuit.ops[cut - 1];
      if (last.qubits.size() != 1) break;
      mask |= high_writes(last, b);
      --cut;
    }
  }
  return out;
}

}  // namespace compqsim
