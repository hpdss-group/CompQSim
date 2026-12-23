// HipExecutionContext 分节片段:容量准入、账本发布、编解码器保障、槽位视图、资源释放、统一窗口结算与状态成员。
// 由 execution_context.hip 在类体内按序包含,不可独立包含。
 private:
  bool dither_key_replay_ = false;  // 构造期 runtime_switches 快照(PlanarCodec 重放透传)
  PacketCopies<backend::hip::PlanarCodec::kNativeBatchBlocks> packet_copies_{};
  unsigned copy_count_ = 0;

  void finish_persist() {
    // The last slot can also be Zero, Raw or spilled to host. Enqueue all
    // preceding device writes before this window's scratch can be reused.
    if (!encode_window_.pending() || copy_count_ == std::size(packet_copies_.items))
      flush_packet_copies();
    result_consumed_ = true;
    // The last slice has no following submission to trigger its handoff.
    if (!refill_.inputs.empty() && !encode_window_.pending() &&
        encode_window_.first_rank + encode_window_.next == refill_.inputs.size())
      refill_released(refill_.inputs.size());
  }

  void flush_packet_copies() {
    if (!copy_count_) return;
    [[maybe_unused]] const auto t0 = profile_now();
    hip_check(backend::hip::enqueue_packet_copies(packet_copies_, copy_count_, stream_),
              "batch packet persist");
    copy_count_ = 0;
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
  }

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


  void require_device_capacity(std::uint64_t required, DeviceAdmission capacity) const {
    if (required && capacity.fits(required) && capacity.room - required < capacity.reclaimable) {
      const auto need = capacity.reclaimable - (capacity.room - required);
      memory::MemoryManager::instance().reclaim_device_idle(options_.device_id, need);
      capacity = device_admission(options_);
    }
    if (!capacity.fits(required) || (required && capacity.room - required < capacity.reclaimable))
      throw std::invalid_argument("compqsim: device memory budget exceeded before context allocation: occupied " +
                                  std::to_string(capacity.occupied) + ", additional " + std::to_string(required) +
                                  ", budget " + std::to_string(capacity.budget));
  }

  void require_device_capacity(std::uint64_t required) const {
    require_device_capacity(required, device_admission(options_));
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

  void verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const {
    if (codecs_.codec()->workspace_bytes() != device_estimate ||
        codecs_.codec()->host_workspace_bytes() != host_estimate) {
      throw std::runtime_error("compqsim: native codec allocation exceeded its reserved estimate");
    }
  }

  void ensure_payload_codec(const compression::BlockMeta& meta) {
    if (!compression::is_compressed_representation(meta))
      throw std::invalid_argument("compqsim: packet layout differs from the selected profile");
    if (compression::is_native_structure_path(meta.representation)) {
      if (!structure_codec_) throw std::invalid_argument("compqsim: native structure reload needs its runtime");
      return;
    }
    ensure_native_codec();
  }

  void ensure_native_codec() {
    if (codecs_.has_codec()) return;
    hip_check(hipStreamSynchronize(stream_), "drain before native codec initialization");
    const auto input_bytes =
        codecs_.capacity() < raw_block_bytes_ ? raw_block_bytes_ - codecs_.capacity() : 0;
    const auto estimate = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes_, workspace_layout_, compqsim::compression::Representation::kQuantized, batch_width_);
    const auto host_estimate = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes_, workspace_layout_, compqsim::compression::Representation::kQuantized, batch_width_);
    require_device_capacity(checked_sum(estimate, input_bytes));
    require_host_capacity(host_estimate);
    publish_ledger(checked_sum(device_bytes(), checked_sum(estimate, input_bytes)),
                   checked_sum(host_bytes(), host_estimate));
    try {
      codecs_.ensure_encoded_io(raw_block_bytes_);
      auto codec_object = std::make_unique<backend::hip::PlanarCodec>(
          block_amplitudes_, stream_, workspace_layout_, compqsim::compression::Representation::kQuantized, batch_width_,
          dither_key_replay_);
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
    if (meta.representation != compqsim::compression::Representation::kRaw) {
      ensure_payload_codec(meta);
      return codecs_.encoded_io();
    }
    return workspace_layout_ == WorkspaceLayout::kSoA ? codecs_.encoded_io() : slot_ptr(rank);
  }

  void decode_soa_raw_upload(std::uint64_t rank, const compression::BlockMeta& meta) {
    if (workspace_layout_ == WorkspaceLayout::kSoA && meta.representation == compqsim::compression::Representation::kRaw) {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), slot_view(rank));
    }
  }

  // read_workspace/read_workspace_range 共用的传输与统计。
  void read_workspace_transfer(std::uint64_t first_amplitude, std::byte* output,
                               std::uint64_t bytes) {
    [[maybe_unused]] const auto t0 = profile_now();
    // Staging holds one block in either layout. Stream the requested AoS
    // range through it, including an optional partial final amplitude.
    for (std::uint64_t offset = 0; offset < bytes;) {
      const auto length = std::min(raw_block_bytes_, bytes - offset);
      const auto input = backend::hip::as_const(backend::hip::offset_view(
          workspace_view(), first_amplitude + offset / sizeof(float2)));
      const void* source = input.aos;
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        const auto amplitudes = (length + sizeof(float2) - 1) / sizeof(float2);
        backend::hip::pack_interleaved(input, workspace_layout_, amplitudes,
            static_cast<float2*>(codecs_.encoded_io()), stream_);
        source = codecs_.encoded_io();
      }
      staging_->download_wait(output + offset, length, source);
      offset += length;
    }
    if constexpr (kProfiling) {
      stats_.bytes_d2h += bytes;
      host_submit_ms_ += ms_since(t0);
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
    if (result.meta.payload_len > capacity ||
        (result.meta.payload_len != 0 && destination == nullptr)) {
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

  std::uint64_t device_bytes() const {
    return (banks_ ? banks_->allocated_bytes() : 0) + codecs_.capacity() +
           orbit_alias_trial_.device_bytes() + orbit_reload_items_.bytes + audit_result_.bytes +
           (codecs_.has_codec() ? codecs_.codec()->workspace_bytes() : 0) +
           (structure_codec_ ? backend::hip::NativeStructureCodec::device_bytes(
                                 structure_capacity_, static_cast<unsigned>(block_amplitudes_),
                                 workspace_layout_ == WorkspaceLayout::kAoS) : 0);
  }

  std::uint64_t host_bytes() const {
    return (staging_ ? 4 * staging_->slot_bytes() : 0) +
           (codecs_.has_codec() ? codecs_.codec()->host_workspace_bytes() : 0) +
           std::uint64_t(resident_status_.capacity()) * sizeof(int) +
           refill_.inputs.capacity() * sizeof(const compression::CompressedBlock*) +
           quality_state_.host_bytes() + orbit_alias_trial_.host_bytes() + prior_accounting_bytes_ +
           (structure_codec_ ? backend::hip::NativeStructureCodec::host_bytes(
                                 structure_capacity_, static_cast<unsigned>(block_amplitudes_)) : 0);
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
    const std::uint64_t needed_blocks =
        (amplitudes + kAuditThreads - 1) / kAuditThreads;
    const unsigned grid = static_cast<unsigned>(
        std::min<std::uint64_t>(kAuditMaxBlocks, std::max<std::uint64_t>(1, needed_blocks)));
    auto* out = static_cast<double*>(audit_result_.data);
    if (workspace_layout_ == WorkspaceLayout::kSoA)
      hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kSoA>), dim3(grid),
                         dim3(kAuditThreads), 0, stream,
                         backend::hip::as_const(workspace_view()), amplitudes, out);
    else
      hipLaunchKernelGGL((audit_energy_kernel<WorkspaceLayout::kAoS>), dim3(grid),
                         dim3(kAuditThreads), 0, stream,
                         backend::hip::as_const(workspace_view()), amplitudes, out);
    hip_check(hipGetLastError(), "audit energy launch");
    double partials[kAuditMaxBlocks] = {};
    hip_check(hipMemcpyAsync(partials, out, grid * sizeof(double), hipMemcpyDeviceToHost, stream),
              "audit energy readback");
    hip_check(hipStreamSynchronize(stream), "audit energy synchronize");
    double value = 0.0;
    for (unsigned i = 0; i < grid; ++i) value += partials[i];
    return value;
  }

  void validate_slot(std::uint64_t rank) const {
    if (rank >= ws_amplitudes_ / block_amplitudes_) {
      throw std::invalid_argument("compqsim: workspace slot rank is out of range");
    }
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

  void require_consumed() const {
    if (result_token_ != 0 && !result_consumed_) {
      throw std::logic_error("compqsim: consume the encoded result before reusing its source");
    }
  }

  void ensure_device_window() {
    require_consumed();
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
    if (banks_ && banks_->second_available())
      static_cast<void>(hipStreamSynchronize(banks_->reload_stream()));
    orbit_alias_trial_.release();
    if (device_start_) {
      static_cast<void>(hipEventDestroy(device_start_));
      device_start_ = nullptr;
    }
    if (device_end_) {
      static_cast<void>(hipEventDestroy(device_end_));
      device_end_ = nullptr;
    }
    if (pool_eligible_ && stream_ && banks_ && staging_) {
      CachedContextResources res;
      res.key = pool_key_;
      res.device_bytes = device_bytes();
      res.stream = stream_;
      stream_ = nullptr;
      res.banks = std::move(banks_);
      res.codecs = std::move(codecs_);
      res.structure_codec = std::move(structure_codec_);
      res.staging = std::move(staging_);
      res.orbit_reload_items = std::move(orbit_reload_items_);
      res.audit_result = std::move(audit_result_);
      res.resident_status = std::move(resident_status_);
      res.resident_status.clear();
      ContextResourcePool::instance().release(std::move(res));
    } else {
      staging_.reset();
      audit_result_.reset();
      orbit_reload_items_.reset();
      structure_codec_.reset();
      codecs_.release();
      banks_.reset();
      resident_status_.reset();
      if (stream_) {
        static_cast<void>(hipStreamDestroy(stream_));
        stream_ = nullptr;
      }
    }
    pool_eligible_ = false;
    if (device_selected_) publish_ledger(0, 0);
  }

  Options options_;
  WorkspaceLayout workspace_layout_ = WorkspaceLayout::kAoS;
  RunStats stats_;
  std::uint32_t layout_b_ = 0;
  std::size_t narrow_begin_ = 0;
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
  backend::hip::DeviceBuffer orbit_reload_items_;
  std::unique_ptr<backend::hip::NativeStructureCodec> structure_codec_;
  // Address-stable cache: unordered_map references/pointers survive rehash and
  // erasure of other owners; entries are erased only after their last read.
  std::unordered_map<BlockId, compression::CompressedBlock> remote_alias_owners_;
  std::size_t structure_capacity_ = 0;
  std::uint64_t prior_accounting_bytes_ = 0;
  std::size_t batch_width_ = 0;
  bool pace_encode_ = false;
  bool prime_workers_ = false;
  const void* planar_source_ = nullptr;
  struct Refill {
    std::vector<const compression::CompressedBlock*> inputs;
    std::size_t issued = 0;
  } refill_;
  PinnedIntBuffer resident_status_;
  ContextResourceKey pool_key_{};
  bool pool_eligible_ = false;
  std::size_t resident_pending_ = 0;
  bool resident_refilled_ = false;
  unsigned resident_bank_ = 0;
  std::uint64_t result_token_ = 0;
  bool result_consumed_ = false;
  StageQualityState quality_state_;
  double window_direction_ = 0.;
  compression::WindowBudgetLedger budget_ledger_;
  backend::hip::GatePlanHitCounters gate_plan_hits_{};
  std::optional<stage_fidelity::CertifiedStageLimits> certified_stage_limits() const override {
    return budget_ledger_.certify_balance();
  }

  void unified_settle(std::uint64_t first_slot, std::size_t count,
      const std::optional<compression::unified_window::Moments>& final_moments) {
    const auto moments = final_moments ? *final_moments
                                       : quality_state_.bound_moments(first_slot, count);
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
