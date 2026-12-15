// HipExecutionContext 分节片段:容量准入、账本发布、编解码器保障、槽位视图、资源释放、统一窗口结算与状态成员。
// 由 execution_context.hip 在类体内按序包含,不可独立包含。
 private:
  static std::uint64_t checked_sum(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
      throw std::overflow_error("compqsim: context memory size overflows");
    }
    return a + b;
  }

  // 常驻统计时钟(codec_*_ms 恒记录字段):恒调 steady_clock,不经
  // profile_clock(其关时归零会改变正式构建 RunStats)。见 profile_clock.hpp。
  static double milliseconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }





  struct DeviceAdmission {
    std::uint64_t occupied, budget, available;
    bool fits(std::uint64_t required) const noexcept {
      return occupied <= budget && required <= budget - occupied && required <= available;
    }
  };

  DeviceAdmission device_admission() const {
    auto& manager = memory::MemoryManager::instance();
    const auto occupied = manager.device_occupied_bytes(options_.device_id);
    const auto budget = manager.device_budget_bytes(options_.device_id, options_.device_memory_budget_mb);
    // The physical reserve belongs to free memory, outside the user budget.
    std::size_t free = 0, total = 0;
    hip_check(hipMemGetInfo(&free, &total), "hipMemGetInfo(context admission)");
    const std::uint64_t reserve = std::max<std::uint64_t>(std::uint64_t{64} << 20, total / 20);
    return {occupied, budget, free > reserve ? free - reserve : 0};
  }

  void require_device_capacity(std::uint64_t required, const DeviceAdmission& capacity) const {
    if (!capacity.fits(required))
      throw std::invalid_argument("compqsim: device memory budget exceeded before context allocation: occupied " +
                                  std::to_string(capacity.occupied) + ", additional " + std::to_string(required) +
                                  ", budget " + std::to_string(capacity.budget));
  }

  void require_device_capacity(std::uint64_t required) const {
    require_device_capacity(required, device_admission());
  }

  bool host_capacity_fits(std::uint64_t additional) const {
    if (options_.host_memory_budget_mb == 0) return true;
    auto& manager = memory::MemoryManager::instance();
    const auto occupied = manager.host_usage().occupied_bytes();
    const auto budget = options_.host_memory_budget_mb << 20;
    return occupied <= budget && additional <= budget - occupied;
  }

  void require_host_capacity(std::uint64_t additional) const {
    if (host_capacity_fits(additional)) return;
    memory::MemoryManager::instance().reclaim_idle(false);
    if (!host_capacity_fits(additional))
      throw std::invalid_argument("compqsim: host memory budget exceeded before context allocation");
  }

  void record_batch_width(std::size_t blocks, std::size_t streams) {
    if (streams)
      stats_.native_max_submitted_batch_blocks =
          std::max<std::uint64_t>(stats_.native_max_submitted_batch_blocks, blocks);
  }

  std::size_t select_batch_width(const ExecutionPlan& plan,
                                 const DeviceAdmission& admission) const {
    return select_batch_width_for(
        compression::is_lossy_codec(options_.codec), options_.fidelity_error_budget,
        block_amplitudes_, ws_amplitudes_, [&](std::size_t width) {
          const auto profile = estimate_context_memory(options_, plan, width, norm_audit_);
          return admission.fits(profile.device_bytes(false)) &&
                 host_capacity_fits(profile.host_bytes());
        });
  }

  void verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const {
    if (codecs_.codec()->workspace_bytes() != device_estimate ||
        codecs_.codec()->host_workspace_bytes() != host_estimate) {
      throw std::runtime_error("compqsim: native codec allocation exceeded its reserved estimate");
    }
  }

  void ensure_payload_codec(const compression::BlockMeta& meta) {
    if (!compression::is_lossy_codec(meta.codec))
      throw std::invalid_argument("compqsim: packet layout differs from the selected profile");
    if (compression::is_structure_codec(meta.codec)) {
      if (!structure_codec_) throw std::invalid_argument("compqsim: native structure reload needs its runtime");
      return;
    }
    ensure_native_codec();
  }

  void ensure_native_codec() {
    if (codecs_.has_codec()) return;
    hip_check(hipStreamSynchronize(stream_), "drain before native codec initialization");
    const auto input_bytes = codecs_.capacity() == 0 ? raw_block_bytes_ : 0;
    const auto estimate = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes_, workspace_layout_, compression::kCodecNative, batch_width_);
    const auto host_estimate = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes_, workspace_layout_, compression::kCodecNative, batch_width_);
    require_device_capacity(checked_sum(estimate, input_bytes));
    require_host_capacity(host_estimate);
    publish_ledger(checked_sum(device_bytes(), checked_sum(estimate, input_bytes)),
                   checked_sum(host_bytes(), host_estimate));
    try {
      codecs_.ensure_encoded_io(raw_block_bytes_);
      auto codec_object = std::make_unique<backend::hip::PlanarCodec>(
          block_amplitudes_, stream_, workspace_layout_, compression::kCodecNative, batch_width_);
      codecs_.install(std::move(codec_object));
      verify_codec_allocation(estimate, host_estimate);
    } catch (...) {
      codecs_.release();
      report_ledger();
      throw;
    }
    report_ledger();
  }

  void validate_meta(const compression::BlockMeta& meta) const {
    compression::validate_block_meta(meta);
    if (meta.amplitude_count != block_amplitudes_ || meta.payload_len > raw_block_bytes_) {
      throw std::invalid_argument("compqsim: block metadata differs from context geometry");
    }
  }

  // upload_block/upload_block_device 共用的落点选择与 SoA-Raw 收尾解码。
  void* upload_destination(std::uint64_t rank, const compression::BlockMeta& meta) {
    if (meta.codec != compression::kCodecRaw) {
      ensure_payload_codec(meta);
      return codecs_.encoded_io();
    }
    return workspace_layout_ == WorkspaceLayout::kSoA ? codecs_.encoded_io() : slot_ptr(rank);
  }

  void decode_soa_raw_upload(std::uint64_t rank, const compression::BlockMeta& meta) {
    if (workspace_layout_ == WorkspaceLayout::kSoA && meta.codec == compression::kCodecRaw) {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), slot_view(rank));
    }
  }

  // read_workspace/read_workspace_range 共用的传输核(校验与统计在各自入口)。
  void read_workspace_transfer(std::uint64_t first_amplitude, std::byte* output,
                               std::uint64_t bytes) {
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      // Preserve the external AoS byte prefix, including a partial final
      // amplitude, without allocating an AoS mirror of the whole workspace.
      std::uint64_t offset = 0;
      while (offset < bytes) {
        const auto length = std::min(raw_block_bytes_, bytes - offset);
        const auto amplitudes = (length + sizeof(float2) - 1) / sizeof(float2);
        const auto input = backend::hip::as_const(backend::hip::offset_view(
            workspace_view(), first_amplitude + offset / sizeof(float2)));
        backend::hip::pack_interleaved(input, workspace_layout_, amplitudes,
            static_cast<float2*>(codecs_.encoded_io()), stream_);
        staging_->download_wait(output + offset, length, codecs_.encoded_io());
        offset += length;
      }
    } else {
      const auto input = backend::hip::offset_view(workspace_view(), first_amplitude);
      staging_->download_wait(output, bytes, input.aos);
    }
  }

  void validate_upload(std::uint64_t rank, const compression::BlockMeta& meta, std::uint64_t len) const {
    validate_meta(meta);
    validate_slot(rank);
    if (len != meta.payload_len) throw std::invalid_argument("compqsim: upload payload length mismatch");
  }

  void validate_persist(const EncodedResult& result, const void* destination,
                        std::uint64_t capacity) const {
    if (result.token == 0 || result.token != result_token_ || result_consumed_) {
      throw std::invalid_argument("compqsim: persist: encoded result is stale or already consumed");
    }
    validate_meta(result.meta);
    if (result.length != result.meta.payload_len || result.length > capacity ||
        (result.length != 0 && destination == nullptr)) {
      throw std::invalid_argument("compqsim: persist capacity or payload length is invalid");
    }
  }

  const void* result_source(const EncodedResult& result) const {
    return result.from_encoded_io ? planar_source_ : slot_ptr(result.ws_rank);
  }

  std::uint64_t issue_result_token() {
    result_consumed_ = false;
    planar_source_ = nullptr;
    return ++result_token_;
  }

  void write_quality_at(std::size_t offset, const compression::BlockQuality& quality) {
    if (offset >= held_trial_blocks_)
      throw std::logic_error("compqsim: trial quality offset outside held blocks");
    if (quality_written_[offset])
      throw std::logic_error("compqsim: trial quality written twice");
    quality_written_[offset] = std::uint8_t{1};
    trial_quality_[offset] = quality;
  }

  std::uint64_t device_bytes() const {
    return (banks_ ? banks_->allocated_bytes() : 0) + codecs_.capacity() +
           orbit_alias_trial_.device_bytes() + orbit_reload_items_.bytes + audit_result_.bytes +
           (codecs_.has_codec() ? codecs_.codec()->workspace_bytes() : 0) +
           (structure_codec_ ? backend::hip::NativeStructureCodec::device_bytes(structure_capacity_) : 0);
  }

  std::uint64_t host_bytes() const {
    return (staging_ ? 4 * staging_->slot_bytes() : 0) +
           (codecs_.has_codec() ? codecs_.codec()->host_workspace_bytes() : 0) +
           std::uint64_t(trial_quality_.capacity()) * sizeof(compression::BlockQuality) +
           std::uint64_t(quality_written_.capacity()) * sizeof(std::uint8_t) +
           (structure_codec_ ? backend::hip::NativeStructureCodec::host_bytes(structure_capacity_) : 0);
  }

  void publish_ledger(std::uint64_t device, std::uint64_t host) {
    auto& manager = memory::MemoryManager::instance();
    if (device != ledger_device_bytes_) {
      manager.note_external_device_usage(options_.device_id, ledger_key_, device);
      ledger_device_bytes_ = device;
    }
    if (host != ledger_host_bytes_) {
      manager.note_external_host_usage(ledger_key_, host);
      ledger_host_bytes_ = host;
    }
  }

  void report_ledger() {
    publish_ledger(device_bytes(), host_bytes());
  }

  double audit_energy(std::uint64_t amplitudes, hipStream_t stream) {
    if (!norm_audit_ || !amplitudes || !audit_result_.data) return 0.0;
    if (amplitudes > ws_amplitudes_) amplitudes = ws_amplitudes_;
    auto* out = static_cast<double*>(audit_result_.data);
    if (workspace_layout_ == WorkspaceLayout::kSoA)
      hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kSoA>), dim3(1),
                         dim3(kAuditThreads), 0, stream,
                         backend::hip::as_const(workspace_view()), amplitudes, out);
    else
      hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kAoS>), dim3(1),
                         dim3(kAuditThreads), 0, stream,
                         backend::hip::as_const(workspace_view()), amplitudes, out);
    hip_check(hipGetLastError(), "audit energy launch");
    double value = 0.0;
    hip_check(hipMemcpyAsync(&value, out, sizeof(value), hipMemcpyDeviceToHost, stream),
              "audit energy readback");
    hip_check(hipStreamSynchronize(stream), "audit energy synchronize");
    return value;
  }

  void validate_slot(std::uint64_t rank) const {
    if (rank >= ws_amplitudes_ / block_amplitudes_) {
      throw std::invalid_argument("compqsim: workspace slot rank is out of range");
    }
  }

  hipStream_t gate_submission_stream() const {
    return banks_ ? banks_->submission_stream(stream_) : stream_;
  }

  backend::hip::ComplexView workspace_view() const {
    void* workspace = banks_->current();
    if (workspace_layout_ == WorkspaceLayout::kAoS)
      return {static_cast<float2*>(workspace), nullptr, nullptr};
    auto* real = static_cast<float*>(workspace);
    // The plane stride is allocated capacity, never the stage's valid extent.
    return {nullptr, real, real + ws_amplitudes_};
  }

  backend::hip::ComplexView slot_view(std::uint64_t rank) const {
    validate_slot(rank);
    return backend::hip::offset_view(workspace_view(), rank * block_amplitudes_);
  }

  void* slot_ptr(std::uint64_t rank) const {
    if (workspace_layout_ != WorkspaceLayout::kAoS)
      throw std::logic_error("compqsim: contiguous slot pointer requested for SoA workspace");
    return slot_view(rank).aos;
  }

  void ensure_device_window() {
    if (result_token_ != 0 && !result_consumed_) {
      throw std::logic_error("compqsim: consume the encoded result before reusing its source");
    }
    hip_check(hipSetDevice(options_.device_id), "hipSetDevice(context)");
    if constexpr (kProfiling) {
      if (!device_window_open_) {
        hip_check(hipEventRecord(device_start_, stream_), "hipEventRecord(device start)");
        device_window_open_ = true;
      }
    }
  }

  void release_resources() noexcept {
    if (device_selected_) static_cast<void>(hipSetDevice(options_.device_id));
    if (stream_) static_cast<void>(hipStreamSynchronize(stream_));
    staging_.reset();
    orbit_alias_trial_.release();
    orbit_reload_items_.reset();
    structure_codec_.reset();
    codecs_.release();
    banks_.reset();
    if (device_start_) static_cast<void>(hipEventDestroy(device_start_));
    if (device_end_) static_cast<void>(hipEventDestroy(device_end_));
    if (stream_) static_cast<void>(hipStreamDestroy(stream_));
    stream_ = nullptr;
    if (device_selected_) publish_ledger(0, 0);
  }

  Options options_;
  WorkspaceLayout workspace_layout_ = WorkspaceLayout::kAoS;
  RunStats stats_;
  std::uint32_t layout_b_ = 0;
  std::uint32_t ws_qubits_ = 0;
  std::uint64_t block_amplitudes_ = 0;
  std::uint64_t raw_block_bytes_ = 0;
  std::uint64_t ws_amplitudes_ = 0;
  std::uint64_t ws_valid_amplitudes_ = 0;
  std::uint64_t ws_bytes_ = 0;
  bool device_selected_ = false;
  hipStream_t stream_ = nullptr;
  std::unique_ptr<WorkspaceBanks> banks_;
  CodecSession codecs_;
  backend::hip::orbit_alias::Trial orbit_alias_trial_;
  bool cross_card_alias_ = false;
  backend::hip::DeviceBuffer orbit_reload_items_;
  std::unique_ptr<backend::hip::NativeStructureCodec> structure_codec_;
  std::vector<compression::CompressedBlock> remote_alias_owners_;
  std::unordered_map<BlockId, std::size_t> remote_alias_owner_index_;
  std::size_t structure_capacity_ = 0;
  std::size_t batch_width_ = 0;
  std::vector<backend::hip::NativeDecodeItem> native_reload_items_;
  const void* planar_source_ = nullptr;
  std::uint64_t result_token_ = 0;
  bool result_consumed_ = false;
  bool collect_quality_ = false;
  bool exact_trial_ = false;
  std::size_t held_trial_blocks_ = 0;
  std::uint64_t stage_blocks_per_group_ = 0;
  int stage_rank_count_ = 1;
  std::vector<compression::BlockQuality> trial_quality_;
  std::vector<std::uint8_t> quality_written_;
  bool group_bound_ = false;
  std::uint64_t bound_group_ = 0;
  std::uint64_t bound_slice_begin_ = 0;
  double window_direction_ = 0.;
  compression::WindowBudgetLedger budget_ledger_;
  backend::hip::GatePlanHitCounters gate_plan_hits_{};
  std::uint64_t unified_structure_rejected_ = 0;

  std::optional<stage_fidelity::CertifiedStageLimits> certified_stage_limits() const override {
    return budget_ledger_.certify_balance();
  }

  void unified_settle(std::uint64_t first_slot, std::size_t count,
      const std::optional<compression::unified_window::Moments>& final_moments) {
    namespace uw = compression::unified_window;
    uw::Moments moments;
    if (final_moments) {
      moments = *final_moments;
    } else {
      if (!group_bound_) throw std::logic_error("unified window statistics missing");
      const auto begin = bound_slice_begin_ + first_slot;
      if (begin + count > held_trial_blocks_)
        throw std::logic_error("unified window statistics missing");
      for (std::uint64_t i = begin; i < begin + count; ++i)
        moments.add(trial_quality_[static_cast<std::size_t>(i)].moments);
    }
    if (!budget_ledger_.settle(moments))
      throw std::logic_error("unified window writeback exceeded its allowance");
  }

  double budget_stage_energy_ = 0.;
  std::uint64_t budget_stage_amplitudes_ = 0;
  bool norm_audit_ = false;
  bool audit_gate_pending_ = false;
  double audit_gate_before_ = 0.0;
  double audit_stage_gate_before_energy_ = 0.0;
  double audit_stage_gate_after_energy_ = 0.0;
  backend::hip::DeviceBuffer audit_result_;
  std::unique_ptr<PinnedStaging> staging_;
  std::string ledger_key_;
  std::uint64_t ledger_device_bytes_ = 0, ledger_host_bytes_ = 0;
  double host_submit_ms_ = 0.0;
  bool device_window_open_ = false;
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
