#include "runtime/plan_digest.hpp"

#include <cmath>
#include <cstring>

namespace compqsim {
namespace {

struct Fnv1a {
  std::uint64_t state = 0xCBF29CE484222325ULL;
  void byte(std::uint8_t b) {
    state ^= b;
    state *= 0x100000001B3ULL;
  }
  void bytes(const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) byte(p[i]);
  }
  void u64(std::uint64_t v) { bytes(&v, sizeof(v)); }
  void f64(double v) {
    // 数值按规范位模式哈希:-0.0 归一为 +0.0,NaN 统一(合法配置不含 NaN)。
    if (v == 0.0) v = 0.0;
    if (std::isnan(v)) v = std::nan("");
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    u64(bits);
  }
  void u32(std::uint32_t v) { bytes(&v, sizeof(v)); }
};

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

  return h.state;
}

}  // namespace compqsim
