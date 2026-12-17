// HipExecutionContext 分节片段:生命周期、双工作区选择与门应用缩放。
// 由 execution_context.hip 在类体内按序包含,不可独立包含。
  HipExecutionContext(const Options& options, const ExecutionPlan& plan,
                      const std::vector<compression::TemplateHintRecipe>& template_hints,
                      const compression::RuntimeSwitches& runtime_switches,
                      std::size_t rank_count = 1,
                      const std::vector<pauli_orbit::Mask>* orbit_masks = nullptr)
      : options_(options), workspace_layout_(workspace_layout_for_options(options)) {
    options_.validate();
    // 退役开关的唯一校验点是 simulate 启动时的 describe(单一 env 捕获);
    // 本构造不再重读 env。
    for (auto& counter : gate_plan_hits_) counter.store(0, std::memory_order_relaxed);
    const auto geometry = context_geometry(plan);
    layout_b_ = geometry.block_qubits;
    block_amplitudes_ = geometry.block_amplitudes;
    raw_block_bytes_ = block_amplitudes_ * sizeof(float2);
    ws_qubits_ = geometry.workspace.qubits;
    narrow_begin_ = geometry.workspace.narrow_begin;
    ws_amplitudes_ = geometry.ws_amplitudes;
    ws_valid_amplitudes_ = ws_amplitudes_;
    ws_bytes_ = ws_amplitudes_ * sizeof(float2);
    ledger_key_ = "exec:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));

    try {
      hip_check(hipInit(0), "hipInit");
      int count = 0;
      hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
      if (options_.device_id < 0 || options_.device_id >= count) {
        throw std::invalid_argument("compqsim: execution device is out of range");
      }
      hip_check(hipSetDevice(options_.device_id), "hipSetDevice");
      device_selected_ = true;
      auto& manager = memory::MemoryManager::instance();
      if (manager.device_allocator(options_.device_id) == nullptr) {
        manager.attach_device_allocator(options_.device_id,
                                         memory::create_device_allocator(options_.device_id));
      }
      // 审计缓冲按估算口径在构造期分配(与 profile 的 diagnostic 字节同源
      // 纯读);执行开关由单次模拟配置在 begin_compression_stage 透传覆盖。
      // 审计结果只由 Native 阶段提交(CompressionTrialStats)消费:Raw 阶段
      // 不进入 begin_compression_stage/commit_stage,开启开关也不得增加门组
      // 同步与诊断缓冲。codec 在单次运行内固定,构造期即可判定。
      norm_audit_ = runtime_switches.norm_audit &&
                    options_.codec == compression::kCodecNative;
      if (norm_audit_) audit_result_.allocate(sizeof(double));
      const bool lossy = compression::is_lossy_codec(options_.codec);
      const auto admission = device_admission(options_);
      const auto [profile, width, second_bank] = select_context_allocation(
          options_, plan, geometry, norm_audit_, rank_count, orbit_masks,
          [&](std::uint64_t total) { return admission.fits(total); },
          [&](std::uint64_t total) { return host_capacity_fits(total); });
      batch_width_ = width;
      structure_capacity_ = profile.structure_capacity;
      stats_.native_batch_capacity_blocks = batch_width_;
      const auto resident_bytes = profile.device_bytes(second_bank);
      require_device_capacity(resident_bytes, admission);
      require_host_capacity(profile.host_bytes());
      // Reserve the complete footprint before creating any private buffers.
      publish_ledger(resident_bytes, profile.host_bytes());
      hip_check(hipStreamCreateWithFlags(&stream_, second_bank ? hipStreamNonBlocking : hipStreamDefault),
                "create producer stream");
      banks_ = std::make_unique<WorkspaceBanks>(stream_, ws_bytes_, second_bank);
      if (lossy) {
        codecs_.ensure_encoded_io(profile.io_bytes);
        codecs_.install(std::make_unique<backend::hip::PlanarCodec>(
                            block_amplitudes_, stream_, workspace_layout_, options_.codec,
                            batch_width_));
        verify_codec_allocation(profile.codec_device_bytes, profile.codec_host_bytes);
        // A single full-width group can hide lazy queue setup behind its gates.
        // A known phase template can bypass the workers entirely.
        prime_workers_ = width && geometry.workspace.max_groups == 1 &&
                         (template_hints.empty() || template_hints.front().terms.empty());
      }
      if (structure_capacity_)
        structure_codec_ = std::make_unique<backend::hip::NativeStructureCodec>(
            structure_capacity_, stream_, template_hints, runtime_switches.dither_key_replay);
      staging_ = std::make_unique<PinnedStaging>(raw_block_bytes_, stream_);
      orbit_alias_trial_.reserve(profile.alias_blocks, profile.alias_owner_snapshot);
      if (profile.alias_reload_bytes) orbit_reload_items_.allocate(profile.alias_reload_bytes);
      if (profile.device_bytes(second_bank) != device_bytes() ||
          profile.host_bytes() != host_bytes())
        throw std::runtime_error("compqsim: context memory estimate does not match allocation");
      if constexpr (kProfiling) {
        hip_check(hipEventCreate(&device_start_), "hipEventCreate(device start)");
        hip_check(hipEventCreate(&device_end_), "hipEventCreate(device end)");
      }
    } catch (...) {
      release_resources();
      throw;
    }
  }

  ~HipExecutionContext() override { release_resources(); }
  HipExecutionContext(const HipExecutionContext&) = delete;
  HipExecutionContext& operator=(const HipExecutionContext&) = delete;

  std::uint64_t workspace_amplitudes() const override { return ws_amplitudes_; }

  bool stage_pipeline_enabled() const noexcept override {
    return banks_->second_available();
  }

  void select_group_workspace(unsigned bank) override {
    if (bank > (banks_->second_available() ? 1u : 0u))
      throw std::invalid_argument("compqsim: group workspace is unavailable");
    if (bank == banks_->current_bank()) return;
    if (banks_->gate_submission_active() || (result_token_ != 0 && !result_consumed_))
      throw std::logic_error("compqsim: cannot switch an active group workspace");
    banks_->select(bank);
  }

  bool successor_ready() const override {
    if (!resident_pending_) return true;
    if (resident_refilled_) return banks_->refill_ready(resident_bank_);
    const auto status = hipStreamQuery(banks_->reload_stream());
    if (status == hipErrorNotReady) return false;
    hip_check(status, "query resident input completion");
    return true;
  }

  void begin_overlap_gates() override {
    const bool checked = resident_pending_ != 0;
    finish_resident();
    if (!banks_->second_available()) return;
    ensure_device_window();
    banks_->begin_gates(banks_->current_bank(), checked);
  }

  void end_overlap_gates() override {
    banks_->end_gates(banks_->current_bank());
    if (prime_workers_ && quality_state_.collecting() && !quality_state_.exact()) {
      codecs_.codec()->prime_batch_workers();
      prime_workers_ = false;
    }
  }

  void prefetch_screen() override {
    if (!batch_width_ || !structure_codec_ || !quality_state_.collecting() || quality_state_.exact())
      return;
    // If gates outlasted the previous encode, leave room for the next
    // reload/gate stream during the handoff. Always keep the producer fence.
    pace_encode_ = batch_width_ > backend::hip::PlanarCodec::kBaseBatchBlocks &&
                   banks_->gates_in_flight();
    wait_overlap_gates();
    structure_codec_->prefetch_screen(workspace_view().aos, quality_state_.blocks_per_group());
  }

  void wait_overlap_gates() override {
    banks_->wait_gates(banks_->current_bank(), stream_);
  }

  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override {
    if (ws_qubits > ws_qubits_) throw std::invalid_argument("compqsim: gate workspace exceeds capacity");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    backend::hip::apply_gates(workspace_view(), std::uint64_t{1} << ws_qubits,
                              gates, count, gate_submission_stream(), workspace_layout_,
                              &gate_plan_hits_);
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
  }

  void scale_working_set(std::complex<double> factor) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    backend::hip::scale_state(workspace_view(), ws_valid_amplitudes_, factor,
                              gate_submission_stream(), workspace_layout_);
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
  }

