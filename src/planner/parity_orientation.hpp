#pragma once
#include <algorithm>
#include <cstddef>
#include <optional>

#include "compqsim/circuit.hpp"

namespace compqsim {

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
    const auto& phase = circuit.ops[i + 1];
    const auto& undo = circuit.ops[i + 2];
    if ((phase.type != GateType::P && phase.type != GateType::RZ) ||
        phase.qubits[0] != cx.qubits[1] || undo.type != GateType::CX ||
        undo.qubits != cx.qubits) continue;
    while (edge != circuit.barriers.end() && edge->before_op_index <= i) ++edge;
    if (edge != circuit.barriers.end() && edge->before_op_index <= i + 2) continue;

    if (!alternative) alternative = circuit;
    auto& ops = alternative->ops;
    for (auto k : {i, i + 2}) std::swap(ops[k].qubits[0], ops[k].qubits[1]);
    ops[i + 1].qubits[0] = cx.qubits[0];
    i += 2;
  }
  return alternative;
}

}  // namespace compqsim
