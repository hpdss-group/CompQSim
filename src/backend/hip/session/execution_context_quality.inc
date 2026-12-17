// HipExecutionContext 分节片段:计数器视图、orbit 别名组配置与终结、组质量切片生命周期与阶段质量。
// 由 execution_context.hip 在类体内按序包含,不可独立包含。
  CompressionCounters compression_counters() const override {
    return {budget_ledger_.windows(), unified_structure_rejected_,
            structure_stock_stats_.prepared, structure_stock_stats_.committed,
            structure_stock_stats_.discarded};
  }

  void configure_orbit_group_order(const pauli_orbit::Mask& mask, std::uint64_t group_xor,
                                  std::uint64_t slot_xor, std::uint64_t local_xor) override {
    const bool active = layout_b_==16 &&
                       workspace_layout_==WorkspaceLayout::kAoS && options_.codec==compression::kCodecNative;
    orbit_alias_trial_.configure(mask,active ? group_xor : 0,active ? unsigned(slot_xor) : 0,unsigned(local_xor));
  }

  void replace_remote_alias_owners(
      std::vector<compression::CompressedBlock> owners) override {
    remote_alias_owners_ = std::move(owners);
    // 同步只读索引(id -> 下标,首次出现优先,与此前线性首匹配一致);
    // 向量本体在下次替换前不变,指针返回仍指向向量元素。
    remote_alias_owner_index_.clear();
    for (std::size_t i = 0; i < remote_alias_owners_.size(); ++i)
      remote_alias_owner_index_.emplace(remote_alias_owners_[i].id, i);
  }
  const compression::CompressedBlock* remote_alias_owner(BlockId id) const override {
    const auto found = remote_alias_owner_index_.find(id);
    return found == remote_alias_owner_index_.end() ? nullptr
                                                    : &remote_alias_owners_[found->second];
  }
  void configure_cross_card_alias(bool active) override { cross_card_alias_ = active; }
  void observe_orbit_alias_group(std::uint64_t group, const BlockId* ids, std::size_t count) override {
    // 纯检测:预算快照不在此处创建(未启用 alias 的有损组也须建账,
    // 统一在随后的 begin_group 内按 lossy 与否创建)。
    if (cross_card_alias_ || !orbit_alias_trial_.enabled()) return;
    orbit_alias_trial_.observe(group,ids,unsigned(count),workspace_view().aos,stream_);
    report_ledger();
  }

  std::size_t finalize_orbit_alias_group(
      std::uint64_t group, std::vector<compression::CompressedBlock>& blocks) override {
    quality_state_.require_certified(
        "compqsim: alias publication requires a certified compression stage");
    if (quality_state_.bound())
      quality_state_.require_finalize_slice(group, blocks.size());
    // 全零组无账本活动组:观测未命中路径直接返回、不触碰账本;
    // 观测命中(实际编码组)时活动组必存在(由同一 begin_group 建账保证,缺失抛错)。
    return orbit_alias_trial_.finish_group(group, blocks,
                                           quality_state_.bound_slice_data(),
                                           budget_ledger_);
  }

  std::size_t finalize_cross_card_alias_group(
      std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
      const std::vector<compression::AliasProposal>& proposals) override {
    quality_state_.require_certified(
        "compqsim: cross-card alias requires a certified compression stage");
    if (outputs.empty())
      throw std::logic_error("compqsim: cross-card alias group quality is missing");
    quality_state_.require_finalize_slice(group, outputs.size());
    // 提案由 driver 生成端直接产出(含 params 与 saved_bytes);整组认证后
    // 返回应用数,预算拒绝返回 0,非法提案在修改前抛错。
    const auto result = compression::apply_alias_proposals(
        outputs, quality_state_.bound_slice_data(), proposals, budget_ledger_);
    return result.aliases;
  }

  void begin_group(std::uint64_t group) override {
    // A late exchange can prevent preparation of a local successor. Drain
    // unclaimed reads before the producer reuses the descriptor scratch.
    if (refill_.issued) {
      if (refill_.issued != resident_pending_)
        throw std::logic_error("compqsim: incomplete refill at group entry");
      consume_resident(resident_pending_, banks_->reload_stream());
      resident_pending_ = refill_.issued = 0;
      refill_.inputs.clear();
    }
    if (!quality_state_.begin_group(group)) return;
    if (!quality_state_.exact()) {
      const bool reserve = !cross_card_alias_ && orbit_alias_trial_.enabled() &&
                           orbit_alias_trial_.is_cross_group_owner(group);
      budget_ledger_.begin_group(reserve);
    }
  }

  void end_group() override {
    if (!quality_state_.bound()) return;
    quality_state_.require_bound_slice_written(
        "compqsim: group quality not fully written");
    if (budget_ledger_.has_active()) {
      budget_ledger_.commit();
    }
    if (refill_.issued && refill_.issued != resident_pending_)
      throw std::logic_error("compqsim: incomplete refill at group end");
    if (!refill_.issued) refill_.inputs.clear();
    quality_state_.clear_group_binding();
  }

  void apply_orbit_alias(std::uint64_t rank, const compression::OrbitAliasParams& alias) override {
    hip_check(backend::hip::orbit_reload::apply_in_place(slot_view(rank),block_amplitudes_,
        alias.owner<<layout_b_,alias.local_xor,alias.parity,alias.phase,stream_),"reload orbit alias");
  }

  std::size_t orbit_alias_batch_width() const override {
    return std::min(staging_->slot_bytes(), orbit_reload_items_.bytes) /
           sizeof(backend::hip::orbit_reload::BatchItem);
  }

  void apply_orbit_alias_batch(std::uint64_t first, const compression::OrbitAliasParams* aliases,
                               std::size_t count) override {
    using backend::hip::orbit_reload::BatchItem;
    // The plan reserves descriptors only for stages that can reload aliases.
    // Standalone contexts and small blocks can always use the scalar transform.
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

  void begin_compression_stage(const CompressionStageConfig& stage) override {
    pace_encode_ = false;
    const auto exact = stage.exact;
    if (narrow_begin_ && stage.stage == narrow_begin_ && banks_->second_available() &&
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
    if (norm_audit_ && audit_result_.data == nullptr)
      audit_result_.allocate(sizeof(double));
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
    quality_state_.begin_stage(
        {stage.held_blocks, stage.blocks_per_group, stage.rank_count, exact},
        [this](std::uint64_t additional) { require_host_capacity(additional); });
    report_ledger();
  }

  void write_zero_quality(std::uint64_t group, std::size_t count) override {
    // 全零组不创建活跃绑定:按组号直接定位切片写入。
    quality_state_.write_zero(group, count);
  }

  std::vector<compression::BlockQuality> take_trial_quality() override {
    if (banks_->gate_submission_active() || banks_->any_gate_pending())
      throw std::logic_error("compqsim: stage quality requested before group gates were consumed");
    unified_structure_rejected_=0;
    structure_stock_stats_={};
    auto result = quality_state_.take();
    report_ledger();
    return result;
  }

