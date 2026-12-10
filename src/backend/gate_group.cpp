#include "backend/gate_group.hpp"

#include "planner/execution_plan.hpp"

namespace compqsim {

PreparedGateGroup::PreparedGateGroup(const Stage& stage, std::uint32_t block_qubits)
    : ws_qubits_(block_qubits + static_cast<std::uint32_t>(stage.inner.size())) {
  std::vector<GateOp> local_ops;
  std::size_t next_gate = 0;
  operations_.reserve(stage.ops.size());
  for (const auto& op : stage.ops) {
    auto& prepared = operations_.emplace_back();
    for (unsigned bit = 0; bit < 2; ++bit) {
      if (op.select_bits[bit] != kNoSelectBit) prepared.select_bits[bit] = op.select_bits[bit];
    }
    for (unsigned slot = 0; slot < 4; ++slot) {
      const auto& effect = op.effects[slot];
      if (effect.kind == OpEffect::Kind::Gate) {
        if (effect.gate.type != GateType::I) {
          prepared.effects[slot] = {Effect::Kind::Gate, next_gate++};
        }
        local_ops.push_back(effect.gate);
      } else if (effect.kind == OpEffect::Kind::Scale) {
        prepared.effects[slot] = {Effect::Kind::Scale, scales_.size()};
        scales_.push_back(effect.scale);
      }
    }
  }
  gates_ = prepare_gates(local_ops, ws_qubits_);
}

}  // namespace compqsim
