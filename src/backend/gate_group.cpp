#include "backend/gate_group.hpp"

#include <algorithm>
#include <cmath>

#include "planner/execution_plan.hpp"

namespace compqsim {
namespace {

// Only simplify a local copy. The execution plan and its digest keep the original gates.
void simplify_gate(GateOp& gate, std::complex<double>* phase) {
  if (gate.type == GateType::U3 && gate.params[0] == 0.) {
    const double angle = gate.params[1] + gate.params[2];
    if (!std::isfinite(angle)) return;
    gate.type = GateType::P;
    gate.params[0] = angle;
    gate.params[1] = gate.params[2] = 0.;
  }
  if (gate.params[0] == 0. && (gate.type == GateType::RX || gate.type == GateType::RY ||
                              gate.type == GateType::RZ || gate.type == GateType::P)) {
    gate.type = GateType::I;
  }
  // RZ(t) = exp(-it/2) P(t). At low bits the half-state update still
  // touches the same memory transactions, so keep the original RZ there.
  constexpr unsigned kFirstSparsePhaseBit = 4;
  if (phase && gate.type == GateType::RZ && gate.qubits.at(0) >= kFirstSparsePhaseBit) {
    *phase *= std::polar(1., -0.5 * gate.params[0]);
    gate.type = GateType::P;
  }
}

}  // namespace

PreparedGateGroup::PreparedGateGroup(const Stage& stage, std::uint32_t block_qubits,
                                     std::complex<double>* common_phase)
    : ws_qubits_(block_qubits + static_cast<std::uint32_t>(stage.inner.size())) {
  const GatePreparer prepare(ws_qubits_);
  std::complex<double> stage_phase{1., 0.};
  const auto local = [](const StageOp& op) {
    return op.select_bits[0] == kNoSelectBit && op.select_bits[1] == kNoSelectBit;
  };
  const bool direct = std::all_of(stage.ops.begin(), stage.ops.end(), local);
  gates_.reserve(stage.ops.size());
  if (!direct) operations_.reserve(stage.ops.size());
  for (const auto& op : stage.ops) {
    const bool unconditional = local(op);
    const auto start = gates_.size();
    Operation prepared{{op.select_bits[0], op.select_bits[1]}};
    for (unsigned slot = 0; slot < (unconditional ? 1u : 4u); ++slot) {
      const auto& effect = op.effects[slot];
      const auto index = gates_.size();
      if (effect.kind == OpEffect::Kind::Gate) {
        auto gate = effect.gate;
        // Conditional effects must keep their relative phase between groups.
        simplify_gate(gate, common_phase && unconditional ? &stage_phase : nullptr);
        prepare.append(gates_, gate);
      } else if (effect.kind == OpEffect::Kind::Scale &&
                 effect.scale != std::complex<double>(1., 0.)) {
        gates_.push_back(prepare_scale(effect.scale.real(), effect.scale.imag()));
      }
      if (index != gates_.size()) prepared.indices[slot] = index;
    }
    if (!direct && start != gates_.size()) operations_.push_back(prepared);
  }
  if (common_phase) *common_phase *= stage_phase;
}

}  // namespace compqsim
