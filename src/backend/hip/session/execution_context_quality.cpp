// HipExecutionContext 纯主机侧质量、别名组管理与阶段规划估算。
#include "backend/hip/session/execution_context_internal.hpp"

namespace compqsim {
namespace hip_session_detail {

CompressionCounters HipExecutionContext::compression_counters() const {
  return {budget_ledger_.windows(),
          structure_stock_stats_.prepared, structure_stock_stats_.committed,
          structure_stock_stats_.discarded};
}


void HipExecutionContext::configure_orbit_group_order(const pauli_orbit::Mask& mask, std::uint64_t group_xor,
                                 std::uint64_t slot_xor, std::uint64_t local_xor) {
  const bool active = options_.codec=="native";
  orbit_alias_trial_.configure(mask,active ? group_xor : 0,active ? unsigned(slot_xor) : 0,unsigned(local_xor),
                               layout_b_, static_cast<std::size_t>(block_amplitudes_),
                               workspace_layout_);
}


void HipExecutionContext::replace_remote_alias_owners(
    std::vector<compression::CompressedBlock> owners) {
  remote_alias_owners_.clear();
  for (auto& owner : owners)
    remote_alias_owners_.insert_or_assign(owner.id, std::move(owner));
}


void HipExecutionContext::store_remote_alias_owner(compression::CompressedBlock owner) {
  const BlockId id = owner.id;
  remote_alias_owners_.insert_or_assign(id, std::move(owner));
}


void HipExecutionContext::release_remote_alias_owner(BlockId id) {
  remote_alias_owners_.erase(id);
}


const compression::CompressedBlock* HipExecutionContext::remote_alias_owner(BlockId id) const {
  const auto found = remote_alias_owners_.find(id);
  return found == remote_alias_owners_.end() ? nullptr : &found->second;
}


void HipExecutionContext::observe_orbit_alias_group(std::uint64_t group, const BlockId* ids, std::size_t count) {
  // 纯检测:预算快照不在此处创建(未启用 alias 的有损组也须建账,
  // 统一在随后的 begin_group 内按 lossy 与否创建)。
  if (!orbit_alias_trial_.enabled()) return;
  orbit_alias_trial_.observe(group,ids,unsigned(count),backend::hip::as_const(workspace_view()),
                             workspace_layout_,stream_);
}


std::size_t HipExecutionContext::finalize_orbit_alias_group(
    std::uint64_t group, std::vector<compression::CompressedBlock>& blocks,
    const compression::CompressedBlock* const* owner_blocks) {
  quality_state_.require_certified(
      "compqsim: alias publication requires a certified compression stage");
  if (quality_state_.bound())
    quality_state_.require_finalize_slice(group, blocks.size());
  // 全零组无账本活动组:观测未命中路径直接走 finish_group 返回、不触碰账本;
  // 观测命中(实际编码组)时活动组必存在(由同一 begin_group 建账保证,缺失抛错)。
  auto& trial = orbit_alias_trial_;
  std::vector<char> owner_alias_by_slot;
  if (trial.observed(group) && !trial.is_cross_group_owner(group) &&
      owner_blocks != nullptr) {
    // 筛选→解码→实测编排:精确槽不测;非精确且有存储收益、Owner 非
    // Alias 的 mate 槽分块解码最终 Owner 包至存储后设备端实测。
    // 跨组(完整快照,容量=bpg)一次解码整组;组内按存储容量分块。
    const auto count = blocks.size();
    owner_alias_by_slot.assign(count, 0);
    std::vector<unsigned> candidates;
    compression::BlockMeta alias_meta;
    alias_meta.representation = compression::Representation::kAlias;
    const auto alias_cost = compression::envelope_header_size(alias_meta);
    for (unsigned i = 0; i < count; ++i) {
      if (!trial.mate_slot(i) || trial.exact_slot(i)) continue;
      const auto* owner = owner_blocks[i];
      if (!owner) continue;
      if (owner->meta.representation == compression::Representation::kAlias) {
        owner_alias_by_slot[i] = 1;
        continue;
      }
      if (compression::exact_packet_bytes(blocks[i].meta) <= alias_cost) continue;
      candidates.push_back(i);
    }
    // 精确槽若 Owner 为 Alias 同样跳过(保持“Owner 永不为 Alias”不变量)。
    for (unsigned i = 0; i < count; ++i) {
      if (!trial.mate_slot(i) || !trial.exact_slot(i)) continue;
      const auto* owner = owner_blocks[i];
      if (owner && owner->meta.representation == compression::Representation::kAlias)
        owner_alias_by_slot[i] = 1;
    }
    const std::size_t chunk = std::max<std::size_t>(trial.storage_blocks(), 1);
    for (std::size_t begin = 0; begin < candidates.size(); begin += chunk) {
      const std::size_t end = std::min(candidates.size(), begin + chunk);
      std::vector<std::pair<const compression::CompressedBlock*,
                            backend::hip::ComplexView>> decode_items;
      std::vector<std::array<unsigned, 3>> entries;
      for (std::size_t k = begin; k < end; ++k) {
        const unsigned slot = candidates[k];
        const unsigned owner_slot = trial.owner_slot(slot);
        // 第三元为存储块序号(非振幅偏移):64 位偏移在设备端由块号×振幅计算,
        // 避免大组宽时 32 位振幅偏移回绕。
        const unsigned storage_block = static_cast<unsigned>(k - begin);
        decode_items.emplace_back(owner_blocks[slot], trial.storage_view(storage_block));
        entries.push_back({slot, owner_slot, storage_block});
      }
      decode_batch_to_views(decode_items);
      trial.measure_live(backend::hip::as_const(workspace_view()), workspace_layout_,
                         entries, stream_);
    }
  }
  return trial.finish_group(group, blocks,
                            quality_state_.bound_slice_data(),
                            budget_ledger_, owner_alias_by_slot);
}


void HipExecutionContext::begin_group(std::uint64_t group) {
  // A late exchange can prevent preparation of a local successor. Drain
  // unclaimed reads before the producer reuses the descriptor scratch.
  if (refill_.issued) {
    if (refill_.issued != resident_pending_)
      throw std::logic_error("compqsim: incomplete refill at group entry");
    consume_resident(resident_pending_, banks_->reload_stream());
    resident_pending_ = refill_.issued = 0;
    refill_.inputs.clear();
  }
  const auto before = quality_state_.host_bytes();
  if (!quality_state_.begin_group(group)) return;
  if (quality_state_.host_bytes() != before) report_ledger();
  if (!quality_state_.exact()) {
    try {
      const bool reserve = orbit_alias_trial_.enabled() &&
                           orbit_alias_trial_.is_cross_group_owner(group);
      budget_ledger_.begin_group(reserve);
    } catch (...) {
      // budget_ledger_.begin_group validates before mutating its state, so
      // roll back only the quality binding established by this call.
      quality_state_.clear_group_binding();
      throw;
    }
  }
}


void HipExecutionContext::end_group() {
  if (!quality_state_.bound()) return;
  if (refill_.issued && refill_.issued != resident_pending_)
    throw std::logic_error("compqsim: incomplete refill at group end");
  if (!refill_.issued) refill_.inputs.clear();
  // Compact only the finalized slice, before committing its ledger balance.
  const auto before = quality_state_.host_bytes();
  quality_state_.finish_group();
  if (quality_state_.host_bytes() != before) report_ledger();
  if (budget_ledger_.has_active()) {
    budget_ledger_.commit();
  }
}


void HipExecutionContext::cancel_group() noexcept {
  // Abort-only: written quality markers for the group remain, so the same
  // group cannot be retried within the stage.
  if (budget_ledger_.has_active()) budget_ledger_.cancel_group();
  if (quality_state_.bound()) quality_state_.clear_group_binding();
}


void HipExecutionContext::apply_orbit_alias(std::uint64_t rank, const compression::OrbitAliasParams& alias) {
  hip_check(backend::hip::orbit_reload::apply_in_place(slot_view(rank),block_amplitudes_,
      alias.owner<<layout_b_,alias.local_xor,alias.parity,alias.phase,stream_),"reload orbit alias");
}


std::size_t HipExecutionContext::orbit_alias_batch_width() const {
  return std::min(staging_->slot_bytes(), orbit_reload_items_.bytes) /
         sizeof(backend::hip::orbit_reload::BatchItem);
}


void HipExecutionContext::apply_orbit_alias_batch(std::uint64_t first, const compression::OrbitAliasParams* aliases,
                             std::size_t count) {
  using backend::hip::orbit_reload::BatchItem;
  if (count < 2 || count > orbit_alias_batch_width())
    return ExecutionContext::apply_orbit_alias_batch(first, aliases, count);
  const auto bytes = count * sizeof(BatchItem);
  std::vector<BatchItem> items;
  items.reserve(count);
  for (std::size_t i=0;i<count;++i) {
    const auto& alias=aliases[i];
    BatchItem item{slot_view(first+i),alias.owner<<layout_b_,alias.local_xor,alias.parity,alias.phase};
    if (!backend::hip::orbit_reload::valid_batch_item(item,block_amplitudes_))
      throw std::invalid_argument("compqsim: invalid batched orbit alias");
    items.push_back(item);
  }
  staging_->upload_async(reinterpret_cast<const std::byte*>(items.data()),bytes,orbit_reload_items_.data);
  hip_check(backend::hip::orbit_reload::apply_batch_in_place(static_cast<const BatchItem*>(orbit_reload_items_.data),
            count,block_amplitudes_,stream_),"reload batched orbit aliases");
}


void HipExecutionContext::begin_compression_stage(const CompressionStageConfig& stage) {
  pace_encode_ = false;
  const auto exact = stage.exact;
  if (narrow_begin_ && stage.stage >= narrow_begin_ && banks_->second_available() &&
      ws_valid_amplitudes_ <= ws_amplitudes_ / 2) {
    // Finished groups have joined both streams. Preserve two independent
    // logical banks, including the correct plane stride for SoA.
    if (resident_pending_) throw std::logic_error("compqsim: reload not consumed at stage boundary");
    banks_->fold();
    --ws_qubits_;
    ws_amplitudes_ /= 2;
    ws_bytes_ /= 2;
    narrow_begin_ = 0;
    report_ledger();
  }
  stage_fidelity::CertifiedStageLimits limits;
  limits.direction = stage.affine.direction;
  limits.slope = stage.affine.slope;
  limits.lo = stage.offer.norm_lo;
  limits.hi = stage.offer.norm_hi;
  limits.bound = stage.numeric_bound;
  budget_ledger_.begin_stage(limits, !exact);
  norm_audit_ = stage.norm_audit;
  if (norm_audit_ && audit_result_.data == nullptr) {
    const std::uint64_t audit_bytes = kAuditMaxBlocks * sizeof(double);
    require_device_capacity(audit_bytes, device_admission(options_));
    audit_result_.allocate(audit_bytes);
  }
  audit_stage_gate_before_energy_ = 0.0;
  audit_stage_gate_after_energy_ = 0.0;
  audit_gate_pending_ = false;
  window_direction_ = stage.offer.direction;
  budget_stage_energy_ = stage.energy_lower_bound;
  budget_stage_amplitudes_ = stage.amplitudes;
  if (structure_codec_) {
    structure_codec_->configure({stage.offer.direction, stage.offer.norm_lo, stage.offer.norm_hi,
                                 -1.L, 0.L, stage.numeric_bound}, stage.stage);
    if (!exact) structure_codec_->configure_budget_route_stage(stage.energy_lower_bound, stage.amplitudes);
  }
  // The seal hook is pure peak sampling: keep it out of formal builds.
  // Budget safety comes from the reserved bound, not from sampling.
  if constexpr (kProfiling || kContractChecks) {
    quality_state_.set_seal_peak_hook([this] { report_ledger(); });
  }
  quality_state_.begin_stage(
      {stage.held_blocks, stage.blocks_per_group, stage.rank_count, exact, stage.schedule,
       true, stage.reduce_only},
      [this](std::uint64_t additional) { require_host_capacity(additional); });
  report_ledger();
}


void HipExecutionContext::write_zero_quality(std::uint64_t group, std::size_t count) {
  // 全零组不创建活跃绑定:按组号直接定位切片写入。
  const auto before = quality_state_.host_bytes();
  quality_state_.write_zero(group, count);
  if (quality_state_.host_bytes() != before) report_ledger();
}


std::vector<compression::BlockQuality> HipExecutionContext::take_trial_quality() {
  return take_quality_for_reduction().materialize();
}


StageQualityRecords HipExecutionContext::take_quality_for_reduction() {
  if (banks_->gate_submission_active() || banks_->any_gate_pending())
    throw std::logic_error("compqsim: stage quality requested before group gates were consumed");
  structure_stock_stats_={};
  auto result = quality_state_.take_for_reduction();
  report_ledger();
  return result;
}


}  // namespace hip_session_detail

std::uint64_t native_stage_traffic(const Stage& stage, const StateLayout& layout,
                                   std::uint64_t prior_mixing) {
  BlockGroupIterator groups(layout, stage.inner);
  const std::uint32_t ws_qubits =
      layout.block_qubits + static_cast<std::uint32_t>(stage.inner.size());

  // Build structural PreparedGate entries without trigonometric coefficients
  // (fused_gate_traffic inspects only gate types, qubit indices/masks, and workspace_scale).
  constexpr std::size_t kLightSkip = static_cast<std::size_t>(-1);
  struct LightOp {
    std::uint32_t select_bits[2];
    std::size_t indices[4] = {static_cast<std::size_t>(-1), static_cast<std::size_t>(-1), static_cast<std::size_t>(-1), static_cast<std::size_t>(-1)};
  };
  std::vector<PreparedGate> gates;
  std::vector<LightOp> ops;
  gates.reserve(stage.ops.size());
  bool direct = true;
  std::uint64_t selectors = 0;
  for (const auto& op : stage.ops) {
    if (op.select_bits[0] != kNoSelectBit || op.select_bits[1] != kNoSelectBit) {
      direct = false;
      for (auto bit : op.select_bits)
        if (bit != kNoSelectBit && (prior_mixing & (std::uint64_t{1} << bit)))
          selectors |= std::uint64_t{1} << groups.outer_bit_position(bit);
    }
  }
  if (!direct) ops.reserve(stage.ops.size());

  auto append_light = [&](const GateOp& src, bool unconditional) {
    GateType type = src.type;
    if (type == GateType::U3 && src.params[0] == 0. &&
        std::isfinite(src.params[1] + src.params[2])) {
      type = GateType::P;
    }
    const double p0 = (src.type == GateType::U3 && type == GateType::P)
                          ? (src.params[1] + src.params[2])
                          : src.params[0];
    if (p0 == 0. && (type == GateType::RX || type == GateType::RY ||
                     type == GateType::RZ || type == GateType::P)) {
      return;  // simplified to I, elided by GatePreparer
    }
    constexpr unsigned kFirstSparsePhaseBit = 4;
    if (unconditional && type == GateType::RZ && src.qubits[0] >= kFirstSparsePhaseBit) {
      type = GateType::P;
    }
    if (type == GateType::I) return;
    PreparedGate g{};
    g.type = type;
    g.q0 = src.qubits[0];
    g.mask0 = std::uint64_t{1} << g.q0;
    if (src.qubits.size() == 2) {
      g.q1 = src.qubits[1];
      g.mask1 = std::uint64_t{1} << g.q1;
    }
    gates.push_back(g);
  };

  for (const auto& op : stage.ops) {
    const bool unconditional =
        op.select_bits[0] == kNoSelectBit && op.select_bits[1] == kNoSelectBit;
    const auto start = gates.size();
    LightOp prepared{{op.select_bits[0], op.select_bits[1]}};
    for (unsigned slot = 0; slot < (unconditional ? 1u : 4u); ++slot) {
      const auto& effect = op.effects[slot];
      const auto index = gates.size();
      if (effect.kind == OpEffect::Kind::Gate) {
        append_light(effect.gate, unconditional);
      } else if (effect.kind == OpEffect::Kind::Scale &&
                 effect.scale != std::complex<double>(1., 0.)) {
        PreparedGate g{};
        g.type = GateType::I;
        g.workspace_scale = true;
        gates.push_back(g);
      }
      if (index != gates.size()) prepared.indices[slot] = index;
    }
    if (!direct && start != gates.size()) ops.push_back(prepared);
  }

  if (direct) {
    if (gates.empty()) return 0;
    return backend::hip::fused_gate_traffic(gates.data(), gates.size(), ws_qubits) * 8;
  }

  std::vector<PreparedGate> batch;
  batch.reserve(ops.size());
  std::uint64_t traffic = 0;
  const auto visit = [&](std::uint64_t group) {
    batch.clear();
    for (const auto& op : ops) {
      unsigned slot = 0;
      if (op.select_bits[0] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[0]);
      if (op.select_bits[1] != kNoSelectBit)
        slot |= groups.outer_value(group, op.select_bits[1]) << 1;
      const auto index = op.indices[slot];
      if (index != kLightSkip) batch.push_back(gates[index]);
    }
    if (!batch.empty())
      traffic += backend::hip::fused_gate_traffic(batch.data(), batch.size(), ws_qubits);
  };
  if (__builtin_popcountll(selectors) <= 3) {
    for (auto set = selectors;; set = (set - 1) & selectors) {
      visit(set);
      if (!set) break;
    }
    return traffic * (8 >> __builtin_popcountll(selectors));
  }
  for (unsigned i = 0; i < 4; ++i) {
    const auto sample = (i * 0x9e3779b97f4a7c15ULL) & selectors;
    visit(sample);
    visit(selectors ^ sample);
  }
  return traffic;
}


ContextMemoryEstimate estimate_context_memory(
    const Options& options, const ExecutionPlan& plan,
    const ContextMemorySnapshot& snapshot, bool norm_audit) {
  const auto allocation = context_planning::select_context_allocation(
      options, plan, context_planning::context_geometry(plan), norm_audit, snapshot.rank_count,
      [&](std::uint64_t total) { return total <= snapshot.device_room_bytes; },
      [&](std::uint64_t total) { return total <= snapshot.host_room_bytes; });
  ContextMemoryEstimate result;
  result.device_bytes = allocation.profile.device_bytes(allocation.second_bank);
  result.host_bytes = allocation.profile.host_bytes();
  return result;
}


}  // namespace compqsim
