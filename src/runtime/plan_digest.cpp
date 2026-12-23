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

void digest_decision(Fnv1a& h, const StageScheduleDecision& decision) {
  const StageSchedule& s = decision.schedule;
  h.u64(s.group_count);
  h.u64(s.group_xor);
  h.u64(s.pivot);
  h.u64(static_cast<std::uint64_t>(s.ranks));
  h.u64(static_cast<std::uint64_t>(s.shift));
  h.byte(static_cast<std::uint8_t>(s.pair));
  h.byte(static_cast<std::uint8_t>(s.placement));
  h.u32(static_cast<std::uint32_t>(s.placement_bit_count));
  for (std::size_t p = 0; p < s.placement_bit_count; ++p) h.byte(s.placement_bits[p]);
  const bool has_topology = s.topology && s.topology->valid();
  h.byte(has_topology ? 1 : 0);
  if (has_topology) {
    h.u64(static_cast<std::uint64_t>(s.topology->ranks));
    h.u64(static_cast<std::uint64_t>(s.topology->node_count));
    h.u32(static_cast<std::uint32_t>(s.topology->node_offsets.size()));
    for (const int offset : s.topology->node_offsets) h.u64(static_cast<std::uint64_t>(offset));
    h.u32(static_cast<std::uint32_t>(s.topology->slot_to_rank.size()));
    for (const int rank : s.topology->slot_to_rank) h.u64(static_cast<std::uint64_t>(rank));
  }
  h.u64(decision.slot_xor);
  h.u64(decision.local_xor);
  h.u64(decision.block_xor);
  h.byte(decision.trial_active ? 1 : 0);
}

}  // namespace

std::uint64_t input_fingerprint(const Circuit& circuit, const Options& options,
                                std::uint64_t env_digest, bool admission_participates) {
  Fnv1a h;
  h.u64(circuit.num_qubits);
  h.f64(circuit.global_phase);
  h.u64(circuit.ops.size());
  for (const GateOp& op : circuit.ops) digest_op(h, op);
  // Dependency-safe scheduling treats each barrier as a global order fence.
  h.u64(circuit.barriers.size());
  for (const auto& barrier : circuit.barriers) h.u64(barrier.before_op_index);
  h.u64(env_digest);
  // 影响规划的原始 options(0 默认值照常参与:不同声明 → 不同指纹)。
  h.u64(static_cast<std::uint64_t>(options.block_qubits));
  h.u64(static_cast<std::uint64_t>(options.group_qubits));
  for (const char c : options.codec) h.byte(static_cast<std::uint8_t>(c));
  h.byte(0);
  h.f64(options.fidelity_error_budget);
  h.u32(static_cast<std::uint32_t>(options.fidelity_layout));
  h.u32(static_cast<std::uint32_t>(options.fidelity_strategy));
  h.byte(admission_participates ? 1 : 0);
  return h.state;
}

std::uint64_t plan_structure_fingerprint(const ExecutionPlan& plan) {
  Fnv1a h;
  // Include the static window protocol in the existing consensus vote.
  // Mixed binaries must fail at startup, before they disagree on peers.
  h.u32(0x52434c32u);
  h.u64(plan.config.block_qubits);
  h.u64(plan.config.group_qubits);
  h.byte(static_cast<std::uint8_t>(plan.config.workspace));
  h.byte(static_cast<std::uint8_t>(plan.config.alias_mode));
  h.byte(plan.config.codec_batch_cap);
  h.u64(plan.stage_decisions.size());
  for (const StageScheduleDecision& decision : plan.stage_decisions)
    digest_decision(h, decision);
  h.u64(plan.source_indices.size());
  for (auto index : plan.source_indices) h.u64(index);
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
  return h.state;
}

}  // namespace compqsim
