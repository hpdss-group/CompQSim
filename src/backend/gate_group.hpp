#pragma once

#include <cstdint>
#include <vector>

#include "backend/executor.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

// Compile one immutable stage and submit it for any group on a caller-owned
// workspace and stream. The stage must outlive the prepared gate group.
class PreparedGateGroup {
 public:
  PreparedGateGroup(const Stage& stage, std::uint32_t block_qubits);

  template<class ApplyGates, class Scale>
  void submit(const BlockGroupIterator& groups, std::uint64_t group,
              ApplyGates&& apply_gates, Scale&& scale) const {
    std::vector<PreparedGate> batch;
    const auto flush = [&] {
      if (!batch.empty()) {
        apply_gates(batch.data(), batch.size(), ws_qubits_);
        batch.clear();
      }
    };
    for (std::size_t i = 0; i < stage_.ops.size(); ++i) {
      const auto& op = stage_.ops[i];
      unsigned slot = 0;
      if (op.select_bits[0] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[0]);
      if (op.select_bits[1] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[1]) << 1;
      const auto& effect = op.effects[slot];
      if (effect.kind == OpEffect::Kind::Gate) {
        const int index = gate_index_[i * 4 + slot];
        if (index >= 0) batch.push_back(gates_[static_cast<std::size_t>(index)]);
      } else if (effect.kind == OpEffect::Kind::Scale) {
        flush();
        scale(effect.scale);
      }
    }
    flush();
  }

 private:
  const Stage& stage_;
  std::uint32_t ws_qubits_;
  std::vector<int> gate_index_;
  std::vector<PreparedGate> gates_;
};

}  // namespace compqsim
