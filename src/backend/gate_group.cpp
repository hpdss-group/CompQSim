#include "backend/gate_group.hpp"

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
  std::vector<GateOp> local_ops;
  std::size_t next_gate = 0;
  std::complex<double> stage_phase{1., 0.};
  operations_.reserve(stage.ops.size());
  for (const auto& op : stage.ops) {
    auto& prepared = operations_.emplace_back();
    for (unsigned bit = 0; bit < 2; ++bit) {
      if (op.select_bits[bit] != kNoSelectBit) prepared.select_bits[bit] = op.select_bits[bit];
    }
    // Conditional effects must keep their relative phase between groups.
    const bool unconditional = op.select_bits[0] == kNoSelectBit && op.select_bits[1] == kNoSelectBit;
    bool active = false;
    for (unsigned slot = 0; slot < 4; ++slot) {
      const auto& effect = op.effects[slot];
      if (effect.kind == OpEffect::Kind::Gate) {
        auto& gate = local_ops.emplace_back(effect.gate);
        simplify_gate(gate, common_phase && unconditional && slot == 0 ? &stage_phase : nullptr);
        if (gate.type != GateType::I) {
          active = true;
          prepared.effects[slot] = {Effect::Kind::Gate, next_gate++};
        }
      } else if (effect.kind == OpEffect::Kind::Scale &&
                 effect.scale != std::complex<double>(1., 0.)) {
        active = true;
        prepared.effects[slot] = {Effect::Kind::Scale, scales_.size()};
        scales_.push_back(effect.scale);
      }
    }
    if (!active) operations_.pop_back();
  }
  gates_ = prepare_gates(local_ops, ws_qubits_);
  if (common_phase) *common_phase *= stage_phase;
  // A fully local batch has no group-dependent choices or scale callbacks.
  // Keep the ordered gate array itself as the only representation.
  if (gates_.size() == operations_.size()) {
    for (std::size_t i = 0; i < operations_.size(); ++i) {
      const auto& op = operations_[i];
      if (op.select_bits[0] != kNoQubit || op.select_bits[1] != kNoQubit ||
          op.effects[0].kind != Effect::Kind::Gate || op.effects[0].index != i) return;
    }
    operations_.clear();
  }
}

}  // namespace compqsim
