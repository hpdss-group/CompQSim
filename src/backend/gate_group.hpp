#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "backend/executor.hpp"
#include "core/layout.hpp"

namespace compqsim {

struct Stage;

// Prepare a stage once. Submission only resolves group selectors and emits
// prepared gate batches and workspace scales to the caller's sequence.
class PreparedGateGroup {
 public:
  // A caller that can restore a phase at readout may supply its running factor.
  // Without it, preparation preserves the full complex operator in the workspace.
  PreparedGateGroup(const Stage& stage, std::uint32_t block_qubits,
                    std::complex<double>* common_phase = nullptr);

  // groups must describe the layout of the stage passed to the constructor.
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
    for (const auto& op : operations_) {
      unsigned slot = 0;
      if (op.select_bits[0] != kNoQubit)
        slot |= groups.outer_value(group, op.select_bits[0]);
      if (op.select_bits[1] != kNoQubit)
        slot |= groups.outer_value(group, op.select_bits[1]) << 1;
      const auto& effect = op.effects[slot];
      if (effect.kind == Effect::Kind::Gate) {
        batch.push_back(gates_[effect.index]);
      } else if (effect.kind == Effect::Kind::Scale) {
        flush();
        scale(scales_[effect.index]);
      }
    }
    flush();
  }

 private:
  struct Effect {
    enum class Kind : std::uint8_t { Skip, Gate, Scale };
    Kind kind = Kind::Skip;
    std::size_t index = 0;
  };

  struct Operation {
    std::uint32_t select_bits[2] = {kNoQubit, kNoQubit};
    Effect effects[4];
  };

  std::uint32_t ws_qubits_;
  std::vector<Operation> operations_;
  std::vector<PreparedGate> gates_;
  std::vector<std::complex<double>> scales_;
};

}  // namespace compqsim
