#include "runtime/plan_digest.hpp"

#include "runtime/fnv1a.hpp"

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

  // ---- layout ----
  h.u64(plan.layout.num_qubits);
  h.u64(plan.layout.block_qubits);

  // ---- 全部 Stage 边界/inner/模板 ----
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
  h.u64(plan.layout.block_qubits == 0 ? 0 : options.block_qubits);
  h.u64(options.group_qubits);
  for (const char c : options.codec) h.byte(static_cast<std::uint8_t>(c));
  h.byte(0);
  h.f64(options.abs_error_bound);
  h.u32(static_cast<std::uint32_t>(options.error_control));
  if (options.codec == "hipsz" && options.error_control == ErrorControl::kAbsolute)
    h.u32(static_cast<std::uint32_t>(options.hipsz_layout));
  h.f64(options.rms_tolerance);
  h.f64(options.fidelity_target);
  h.u32(static_cast<std::uint32_t>(options.fidelity_search));
  h.u32(static_cast<std::uint32_t>(options.fidelity_proposal));
  // Preserve the established planar fingerprint; distinguish the opt-in stream.
  if (options.fidelity_layout == FidelityLayout::kInterleaved) h.u32(0xA05F0001);
  if (options.fidelity_predictor == FidelityPredictor::kFeedback) h.u32(0xF33D0001);
  if (options.fidelity_predictor == FidelityPredictor::kCalibrated) h.u32(0xF33D0002);
  h.f64(options.fidelity_abs_error_bound);
  if (options.pfpl_dither) {
    h.u32(options.pfpl_dither_preserve_zero ? 0x32445450 : 0x31445450);
    h.u64(options.pfpl_dither_seed);
    if (options.pfpl_dither_zero_threshold >= 0.0) {
      h.u32(0x5a525401);  // Explicit ratio selection; disabled fingerprints stay unchanged.
      h.f64(options.pfpl_dither_zero_threshold);
    }
  }

  return h.state;
}

}  // namespace compqsim
