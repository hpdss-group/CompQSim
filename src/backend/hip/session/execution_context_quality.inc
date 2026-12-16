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
    const auto additional = orbit_alias_trial_.additional_device_bytes(group,count);
    if (additional) require_device_capacity(additional);
    orbit_alias_trial_.observe(group,ids,unsigned(count),workspace_view().aos,stream_);
    report_ledger();
  }

  std::size_t finalize_orbit_alias_group(
      std::uint64_t group, std::vector<compression::CompressedBlock>& blocks) override {
    require_certified_stage(
        "compqsim: alias publication requires a certified compression stage");
    if (group_bound_) require_finalize_slice(group, blocks.size());
    // 全零组无账本活动组:观测未命中路径直接返回、不触碰账本;
    // 观测命中(实际编码组)时活动组必存在(由同一 begin_group 建账保证,缺失抛错)。
    return orbit_alias_trial_.finish_group(
        group, blocks,
        group_bound_ ? trial_quality_.data() + bound_slice_begin_ : nullptr,
        budget_ledger_);
  }

  std::size_t finalize_cross_card_alias_group(
      std::uint64_t group, std::vector<compression::CompressedBlock>& outputs,
      const std::vector<compression::AliasProposal>& proposals) override {
    require_certified_stage(
        "compqsim: cross-card alias requires a certified compression stage");
    if (outputs.empty())
      throw std::logic_error("compqsim: cross-card alias group quality is missing");
    require_finalize_slice(group, outputs.size());
    const auto first = bound_slice_begin_;
    // 提案由 driver 生成端直接产出(含 params 与 saved_bytes);整组认证后
    // 返回应用数,预算拒绝返回 0,非法提案在修改前抛错。
    const auto result = compression::apply_alias_proposals(
        outputs, trial_quality_.data() + first, proposals, budget_ledger_);
    return result.aliases;
  }

  void begin_group(std::uint64_t group) override {
    if (!collect_quality_) return;
    if (group_bound_)
      throw std::logic_error("compqsim: group quality binding already active");
    if (stage_rank_count_ < 1 || stage_blocks_per_group_ == 0)
      throw std::logic_error("compqsim: group quality geometry missing");
    bound_slice_begin_ =
        local_ordinal(group, stage_rank_count_) * stage_blocks_per_group_;
    if (bound_slice_begin_ + stage_blocks_per_group_ > held_trial_blocks_)
      throw std::logic_error("compqsim: group quality slice outside held blocks");
    bound_group_ = group;
    group_bound_ = true;
    if (!exact_trial_) {
      const bool reserve = !cross_card_alias_ && orbit_alias_trial_.enabled() &&
                           orbit_alias_trial_.is_cross_group_owner(group);
      budget_ledger_.begin_group(reserve);
    }
  }

  // finalize 前置:须处于认证压缩阶段(质量收集开且非 exact 试算)。
  void require_certified_stage(const char* what) const {
    if (!collect_quality_ || exact_trial_) throw std::logic_error(what);
  }

  // 两个 finalize 共用的切片契约:组号匹配、输出数恰为本组槽数、切片已写全。
  void require_finalize_slice(std::uint64_t group, std::size_t outputs_count) const {
    if (!group_bound_ || bound_group_ != group ||
        outputs_count != stage_blocks_per_group_)
      throw std::logic_error("compqsim: alias finalize slice mismatch");
    require_bound_slice_written("compqsim: alias finalize before group quality complete");
  }

  // Alias finalize 前置:组切片须已写全,不得读到本组未写/跨组污染的记录。
  void require_bound_slice_written(const char* incomplete) const {
    if (!group_bound_)
      throw std::logic_error("compqsim: alias finalize without bound group quality");
    for (std::uint64_t i = bound_slice_begin_;
         i < bound_slice_begin_ + stage_blocks_per_group_; ++i)
      if (!quality_written_[static_cast<std::size_t>(i)])
        throw std::logic_error(incomplete);
  }

  void end_group() override {
    if (!group_bound_) return;
    require_bound_slice_written("compqsim: group quality not fully written");
    if (budget_ledger_.has_active()) {
      budget_ledger_.commit();
    }
    group_bound_ = false;
  }

  void apply_orbit_alias(std::uint64_t rank, const compression::OrbitAliasParams& alias) override {
    hip_check(backend::hip::orbit_reload::apply_in_place(slot_view(rank),block_amplitudes_,
        alias.owner<<layout_b_,alias.local_xor,alias.parity,alias.phase,stream_),"reload orbit alias");
  }

  std::size_t orbit_alias_batch_width() const override { return batch_width_; }

  void apply_orbit_alias_batch(std::uint64_t first, const compression::OrbitAliasParams* aliases,
                               std::size_t count) override {
    using backend::hip::orbit_reload::BatchItem;
    if (!count) return;
    if (count==1) { apply_orbit_alias(first,*aliases); return; }
    const auto bytes = count*sizeof(BatchItem);
    if (bytes>orbit_reload_items_.bytes) {
      require_device_capacity(bytes);
      orbit_reload_items_.reset();
      orbit_reload_items_.allocate(bytes);
    }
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
    report_ledger();
  }

  void begin_compression_stage(const CompressionStageConfig& stage) override {
    const auto exact = stage.exact;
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
    collect_quality_ = false;
    held_trial_blocks_ = stage.held_blocks;
    stage_blocks_per_group_ = stage.blocks_per_group;
    stage_rank_count_ = stage.rank_count;
    group_bound_ = false;
    if (held_trial_blocks_ > trial_quality_.max_size()) {
      throw std::length_error("compqsim: trial quality stage size exceeds the vector limit");
    }
    {
      // 按数组分别计费:容量足够计零(保留容量已计入已占用,原地复用);
      // 需要扩容计完整新缓冲——assign 扩容期新旧缓冲同时存活,峰值 =
      // 已占用的旧缓冲 + 新缓冲,不得按缺口低估。
      const auto charge = [](std::size_t capacity, std::size_t held, std::size_t elem) {
        return capacity < held ? std::uint64_t(held) * elem : std::uint64_t{0};
      };
      const std::uint64_t additional =
          charge(trial_quality_.capacity(), held_trial_blocks_,
                 sizeof(compression::BlockQuality)) +
          charge(quality_written_.capacity(), held_trial_blocks_, sizeof(std::uint8_t));
      if (additional) require_host_capacity(additional);
    }
    // 直索引预分配:每槽对应本 rank 的物理块序,写入标记另行计数防漏写掩盖。
    trial_quality_.assign(held_trial_blocks_, compression::BlockQuality{});
    quality_written_.assign(held_trial_blocks_, std::uint8_t{0});
    exact_trial_ = exact;
    collect_quality_ = true;
    report_ledger();
  }

  void write_zero_quality(std::uint64_t group, std::size_t count) override {
    if (!collect_quality_ || exact_trial_ || stage_rank_count_ < 1 ||
        count > stage_blocks_per_group_) {
      throw std::logic_error("compqsim: skipped Zero quality is outside the active lossy trial");
    }
    // 全零组不创建活跃绑定:按组号直接定位切片写入。
    const std::uint64_t begin =
        local_ordinal(group, stage_rank_count_) * stage_blocks_per_group_;
    for (std::size_t i = 0; i < count; ++i)
      write_quality_at(static_cast<std::size_t>(begin + i), compression::BlockQuality{});
  }

  std::vector<compression::BlockQuality> take_trial_quality() override {
    if (banks_->gate_submission_active() || banks_->any_gate_pending())
      throw std::logic_error("compqsim: stage quality requested before group gates were consumed");
    unified_structure_rejected_=0;
    structure_stock_stats_={};
    if (group_bound_)
      throw std::logic_error("compqsim: trial quality taken with an active group");
    std::size_t written = 0;
    for (const auto flag : quality_written_) written += flag;
    if (written != held_trial_blocks_)
      throw std::logic_error("compqsim: trial quality incomplete");
    auto result = std::move(trial_quality_);
    trial_quality_ = {};
    quality_written_ = {};
    collect_quality_ = false;
    held_trial_blocks_ = 0;
    report_ledger();
    return result;
  }

