#include "backend/gate_group.hpp"

namespace compqsim {

PreparedGateGroup::PreparedGateGroup(const Stage& stage, std::uint32_t block_qubits)
    : stage_(stage),
      ws_qubits_(block_qubits + static_cast<std::uint32_t>(stage.inner.size())),
      gate_index_(stage.ops.size() * 4, -1) {
  std::vector<GateOp> local_ops;
  int next_gate = 0;
  for (std::size_t i = 0; i < stage.ops.size(); ++i) {
    for (unsigned slot = 0; slot < 4; ++slot) {
      const auto& effect = stage.ops[i].effects[slot];
      if (effect.kind != OpEffect::Kind::Gate) continue;
      if (effect.gate.type != GateType::I) gate_index_[i * 4 + slot] = next_gate++;
      local_ops.push_back(effect.gate);
    }
  }
  gates_ = prepare_gates(local_ops, ws_qubits_);
}

}  // namespace compqsim
