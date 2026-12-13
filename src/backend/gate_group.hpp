#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>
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

  // Emit scalar identities in order with local gates, after resolving the
  // outer bits. A separate scale callback requests the split reference path.
  // groups must describe the layout of the stage passed to the constructor.
  template<class ApplyGates, class Scale = std::nullptr_t>
  void submit(const BlockGroupIterator& groups, std::uint64_t group,
              ApplyGates&& apply_gates, Scale&& scale = nullptr) const {
    if (operations_.empty()) {
      if (!gates_.empty()) apply_gates(gates_.data(), gates_.size(), ws_qubits_);
      return;
    }
    std::vector<PreparedGate> batch;
    batch.reserve(operations_.size());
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
        const auto f = scales_[effect.index];
        if constexpr (std::is_same_v<Scale, std::nullptr_t>) {
          batch.push_back(prepare_scale(f.real(), f.imag()));
        } else {
          flush();
          scale(f);
        }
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
