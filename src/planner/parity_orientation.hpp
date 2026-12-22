#pragma once
#include <algorithm>
#include <cstddef>
#include <optional>

#include "compqsim/circuit.hpp"

namespace compqsim {

// The caller supplies the end of the barrier-free interval.
inline bool parity_at(const Circuit& c, std::size_t i, std::size_t end) {
  if (i + 2 >= end || c.ops[i].type != GateType::CX) return false;
  const auto& phase = c.ops[i + 1];
  const auto& undo = c.ops[i + 2];
  return (phase.type == GateType::P || phase.type == GateType::RZ) &&
         phase.qubits[0] == c.ops[i].qubits[1] && undo.type == GateType::CX &&
         undo.qubits == c.ops[i].qubits;
}

inline void reverse_parity(Circuit& c, std::size_t i) {
  for (auto k : {i, i + 2}) std::swap(c.ops[k].qubits[0], c.ops[k].qubits[1]);
  c.ops[i + 1].qubits[0] = c.ops[i].qubits[1];
}

// CX(a,b); D(b); CX(a,b) contributes D[a xor b], with both logical
// bits restored. Swapping a,b in all three operations preserves both
// phases (including the |00> phase of RZ). Prefer a low or common pivot.
// Build an alternative only. The scheduler still prices the original.
inline std::optional<Circuit> orient_parity_phases(const Circuit& circuit, unsigned block_bits) {
  std::optional<Circuit> alternative;
  auto edge = circuit.barriers.begin();
  for (std::size_t i = 0; i + 2 < circuit.ops.size(); ++i) {
    const auto& cx = circuit.ops[i];
    if (cx.type != GateType::CX || cx.qubits[1] < block_bits) continue;
    while (edge != circuit.barriers.end() && edge->before_op_index <= i) ++edge;
    const auto end = edge == circuit.barriers.end() ? circuit.ops.size() : edge->before_op_index;
    if (!parity_at(circuit, i, end)) continue;
    if (!alternative) alternative = circuit;
    reverse_parity(*alternative, i);
    i += 2;
  }
  return alternative;
}

}  // namespace compqsim
