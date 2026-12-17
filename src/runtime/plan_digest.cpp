#include "runtime/plan_digest.hpp"

#include "core/fnv1a.hpp"

namespace compqsim {
namespace {

using detail::Fnv1a;

void digest_op(Fnv1a& h, const GateOp& op) {
  h.byte(static_cast<std::uint8_t>(op.type));
  h.u32(static_cast<std::uint32_t>(op.qubits.size()));
  for (const std::uint32_t q : op.qubits) h.u32(q);
  for (const double p : op.params) h.f64(p);
}

}  // namespace

std::uint64_t plan_fingerprint(const Circuit& circuit, const ExecutionPlan& plan,
                               const Options& options) {
  Fnv1a h;
  // ---- 电路摘要(含 global_phase;readout/barrier 不影响数值,不纳入)----
  h.u64(circuit.num_qubits);
  h.f64(circuit.global_phase);
  h.u64(circuit.ops.size());
  for (const GateOp& op : circuit.ops) digest_op(h, op);

  // layout 由 circuit.num_qubits 与 config.block_qubits 决定,不重复哈希。

  // ---- 全部 Stage 边界/inner/模板 ----
  h.u64(plan.config.block_qubits);
  h.u64(plan.config.group_qubits);
  h.byte(static_cast<std::uint8_t>(plan.config.workspace));
  h.u64(plan.stages.size());
  for (const Stage& stage : plan.stages) {
    h.u64(stage.first_op);
    h.u64(stage.last_op);
    h.u32(static_cast<std::uint32_t>(stage.inner.size()));
    for (const std::uint32_t bit : stage.inner) h.u32(bit);
    h.u64(stage.ops.size());
    for (const StageOp& op : stage.ops) {
      h.u64(op.orig_index);
      h.u32(op.select_bits[0]);
      h.u32(op.select_bits[1]);
      for (const OpEffect& effect : op.effects) {
        h.byte(static_cast<std::uint8_t>(effect.kind));
        if (effect.kind == OpEffect::Kind::Gate) {
          digest_op(h, effect.gate);
        } else if (effect.kind == OpEffect::Kind::Scale) {
          h.f64(effect.scale.real());
          h.f64(effect.scale.imag());
        }
      }
    }
  }

  // ---- 数值相关 Options(排除 device_id 与纯性能参数)----
  // The resolved plan config is hashed above; do not hash the raw Options
  // zero defaults here (they no longer determine the executed geometry.
  for (const char c : options.codec) h.byte(static_cast<std::uint8_t>(c));
  h.byte(0);
  h.f64(options.fidelity_error_budget);
  h.u32(static_cast<std::uint32_t>(options.fidelity_layout));
  h.u32(static_cast<std::uint32_t>(options.fidelity_strategy));


  return h.state;
}

}  // namespace compqsim
