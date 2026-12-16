#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backend/executor.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

struct Stage;

// Prepare a stage once. Submission only resolves group selectors and emits
// one ordered batch of gates and workspace scales per nonempty group.
class PreparedGateGroup {
 public:
  // A caller that can restore a phase at readout may supply its running factor.
  // Without it, preparation preserves the full complex operator in the workspace.
  PreparedGateGroup(const Stage& stage, std::uint32_t block_qubits,
                    std::complex<double>* common_phase = nullptr);

  // groups must describe the layout of the stage passed to the constructor.
  template<class ApplyGates>
  void submit(const BlockGroupIterator& groups, std::uint64_t group,
              ApplyGates&& apply_gates) const {
    if (operations_.empty()) {
      if (!gates_.empty()) apply_gates(gates_.data(), gates_.size(), ws_qubits_);
      return;
    }
    std::vector<PreparedGate> batch;
    batch.reserve(operations_.size());
    for (const auto& op : operations_) {
      unsigned slot = 0;
      if (op.select_bits[0] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[0]);
      if (op.select_bits[1] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[1]) << 1;
      const auto index = op.indices[slot];
      if (index != Operation::skip) batch.push_back(gates_[index]);
    }
    if (!batch.empty()) apply_gates(batch.data(), batch.size(), ws_qubits_);
  }

 private:
  struct Operation {
    static constexpr std::size_t skip = static_cast<std::size_t>(-1);
    std::uint32_t select_bits[2];
    std::size_t indices[4] = {skip, skip, skip, skip};
  };

  std::uint32_t ws_qubits_;
  std::vector<Operation> operations_;
  std::vector<PreparedGate> gates_;
};

}  // namespace compqsim
