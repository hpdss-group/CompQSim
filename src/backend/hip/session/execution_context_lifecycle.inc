// HipExecutionContext 分节片段:生命周期、双工作区选择、块上传/解码、原生重载与门应用缩放。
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
    ws_qubits_ = geometry.ws_qubits;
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
                    options_.codec == "native";
      if (norm_audit_) audit_result_.allocate(sizeof(double));
      const bool lossy = (options_.codec == "native");
      const auto admission = device_admission();
      if (lossy)
        batch_width_ = select_batch_width(plan, admission, rank_count, orbit_masks);
      const auto profile = estimate_context_profile(
          options_, plan, batch_width_, norm_audit_, rank_count, orbit_masks);
      structure_capacity_ = profile.structure_capacity;
      stats_.native_batch_capacity_blocks = batch_width_;
      // Preserve native batch width; allocate a second bank only if it fits.
      const bool multigroup = plan_has_multigroup(plan, layout_b_);
      const auto base_device = profile.device_bytes(false);
      const bool second_bank = decide_second_bank(
          lossy, options_.fidelity_error_budget, multigroup, rank_count == 1, ws_bytes_,
          base_device, [&](std::uint64_t total) { return admission.fits(total); });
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
                            block_amplitudes_, stream_, workspace_layout_, compression::representation_for_options_codec(options_.codec),
                            batch_width_));
        verify_codec_allocation(profile.codec_device_bytes, profile.codec_host_bytes);
      }
      if (structure_capacity_)
        structure_codec_ = std::make_unique<backend::hip::NativeStructureCodec>(
            structure_capacity_, stream_, template_hints, runtime_switches.dither_key_replay,
            static_cast<unsigned>(block_amplitudes_), workspace_layout_);
      staging_ = std::make_unique<PinnedStaging>(raw_block_bytes_, stream_);
      orbit_alias_trial_.reserve(profile.alias_blocks, profile.alias_owner_snapshot,
                                 static_cast<std::size_t>(block_amplitudes_));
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

  void begin_overlap_gates() override {
    if (!banks_->second_available()) return;
    ensure_device_window();
    banks_->begin_gates(banks_->current_bank());
  }

  void end_overlap_gates() override {
    banks_->end_gates(banks_->current_bank());
  }

  void wait_overlap_gates() override {
    banks_->wait_gates(banks_->current_bank(), stream_);
  }

  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null block payload");
    compression::validate_host_block_payload(meta, payload, len);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    staging_->upload_async(payload, len, upload_destination(rank, meta));
    // Device Raw queries intentionally upload then read without decode_block.
    decode_soa_raw_upload(rank, meta);
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += ms_since(t0);
    }
  }

  void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                           const void* payload, std::uint64_t len) override {
    // Internal device payloads are emitted by our guarded native encoder;
    // external host/wire payloads are structurally checked before upload.
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null device block payload");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    hip_check(hipMemcpyAsync(upload_destination(rank, meta), payload, len,
                             hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D upload)");
    decode_soa_raw_upload(rank, meta);
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += ms_since(t0);
    }
  }

  void set_valid_range(std::uint64_t amplitudes) override {
    if (amplitudes > ws_amplitudes_) {
      throw std::invalid_argument("compqsim: valid workspace range exceeds capacity");
    }
    ws_valid_amplitudes_ = amplitudes == 0 ? ws_amplitudes_ : amplitudes;
  }

  void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) override {
    validate_meta(meta);
    const auto output = slot_view(rank);
    if (meta.representation == compqsim::compression::Representation::kRaw) return;
    ensure_device_window();
    if (meta.representation == compqsim::compression::Representation::kZero) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        // Keep the original asynchronous Zero decode contract.
        hip_check(hipMemsetAsync(output.real, 0, block_amplitudes_ * sizeof(float), stream_),
                  "clear zero real plane");
        hip_check(hipMemsetAsync(output.imaginary, 0, block_amplitudes_ * sizeof(float), stream_),
                  "clear zero imaginary plane");
      } else {
        hip_check(hipMemsetAsync(output.aos, 0, raw_block_bytes_, stream_), "hipMemsetAsync(zero block)");
      }
      return;
    }
    ensure_payload_codec(meta);
    const auto start = std::chrono::steady_clock::now();
    if (compression::is_structure_representation(meta.representation)) {
      const backend::hip::NativeDecodeItem item{&meta,codecs_.encoded_io(),output};
      structure_codec_->decode(&item,1);
    } else {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), output);
    }
    stats_.codec_decode_ms += milliseconds_since(start);
    report_ledger();
  }

  std::size_t reload_group_native(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (!batch_width_ || codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;
    const auto limit = std::min(remaining, batch_width_);
    if (!limit) return 0;
    std::size_t count = 0;
    const bool structure = structure_codec_ &&
        compression::is_structure_representation(blocks[0]->meta.representation);
    const auto packet_codec = structure ? blocks[0]->meta.representation
        : compression::representation_for_options_codec(options_.codec);
    while (count < limit && blocks[count]->meta.representation == packet_codec) ++count;
    if (!count) return 0;
    // Batch by subpacket count, not logical blocks: one wide generic block
    // (chunk_count >= 2, e.g. the single b=21 block at width 1) already
    // fills a batched reload, while structure packets are one stream each.
    const std::size_t streams_per_block = structure
        ? 1
        : compression::native_chunk_count(static_cast<std::uint32_t>(block_amplitudes_));
    if (count * streams_per_block < 2) return 0;
    return reload_native_blocks(first_rank, blocks, count, nullptr);
  }

  std::size_t reload_native_blocks(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t count, const std::uint64_t* ranks) {
    const bool structure = structure_codec_ &&
        compression::is_structure_representation(blocks[0]->meta.representation);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    ensure_native_codec();
    auto& manager = memory::MemoryManager::instance();
    native_reload_items_.clear();
    native_reload_items_.reserve(count);
    for (std::size_t offset = 0; offset < count; ++offset) {
      const auto rank = ranks ? ranks[offset] : first_rank + offset;
      const auto& block = *blocks[offset];
      const auto& meta = block.meta;
      const auto length = meta.payload_len;
      validate_upload(rank, meta, length);
      const void* payload = nullptr;
      if (block.payload.tier == MemoryTier::kDevice) {
        payload = manager.device_read(block.payload);
        if (!payload) throw std::invalid_argument("compqsim: null device block payload");
      } else {
        const auto* source = memory::block_payload_read(block);
        if (!source) throw std::invalid_argument("compqsim: null block payload");
        compression::validate_host_block_payload(meta, source, length);
        auto* destination = static_cast<std::byte*>(codecs_.encoded_io()) + offset * raw_block_bytes_;
        staging_->upload_async(source, length, destination);
        payload = destination;
      }
      native_reload_items_.push_back({&meta, payload, slot_view(rank)});
      if constexpr (kProfiling) stats_.bytes_h2d += length;
    }
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
    const auto started = std::chrono::steady_clock::now();
    std::size_t streams = 0;
    if (structure) {
      structure_codec_->decode(native_reload_items_.data(),native_reload_items_.size());
      streams = native_reload_items_.size();
    } else {
      streams = codecs_.codec()->decode_native_batch(native_reload_items_);
    }
    stats_.native_batched_reload_streams += streams;
    record_batch_width(count, streams);
    stats_.codec_decode_ms += milliseconds_since(started);
    report_ledger();
    return count;
  }


  std::size_t reload_group_native_bucketed(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (!structure_codec_ || options_.codec != "native" ||
        !backend::hip::structure_geometry_supported(block_amplitudes_) ||
        batch_width_ < 2 ||
        codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;

    constexpr std::size_t width = 2 * backend::hip::PlanarCodec::kNativeBatchBlocks;
    enum Kind : unsigned { scalar, pfpl, real, pattern, kinds };
    const auto classify = [&](const compression::BlockMeta& meta) -> Kind {
      if (meta.representation == compqsim::compression::Representation::kQuantized) return pfpl;
      if (compression::is_real_representation(meta.representation)) return real;
      if (meta.representation == compqsim::compression::Representation::kStructural) return pattern;
      return scalar;
    };
    const auto capacity = [&](Kind kind) { return kind == pfpl ? batch_width_ : structure_capacity_; };
    std::array<std::array<const compression::CompressedBlock*, width>, kinds> buckets;
    std::array<std::array<std::uint64_t, width>, kinds> ranks;
    std::array<std::size_t, kinds> sizes{};
    std::size_t count = 0, contiguous_dispatches = 0, run = 0;
    Kind previous = scalar;
    for (; count < std::min(width, remaining); ++count) {
      const auto* block = blocks[count];
      const auto& meta = block->meta;
      // Aliases are resolved by GroupOperation against the source state.
      if (meta.representation == compqsim::compression::Representation::kAlias) break;
      const auto kind = classify(meta);
      if (kind != scalar && (kind != previous ||
          (count && meta.representation != blocks[count - 1]->meta.representation) || run == capacity(kind))) {
        ++contiguous_dispatches;
        run = 0;
      }
      previous = kind;
      ++run;
      const auto index = sizes[kind]++;
      buckets[kind][index] = block;
      ranks[kind][index] = first_rank + count;
    }

    std::size_t bucket_dispatches = 0;
    for (auto kind : {pfpl, real, pattern})
      bucket_dispatches += (sizes[kind] + capacity(kind) - 1) / capacity(kind);
    if (bucket_dispatches >= contiguous_dispatches) return 0;

    for (auto kind : {pfpl, real, pattern}) {
      for (std::size_t off = 0; off < sizes[kind]; off += capacity(kind)) {
        const auto size = std::min(capacity(kind), sizes[kind] - off);
        if (size == 1) submit_block_reload(*this, ranks[kind][off], *buckets[kind][off]);
        else reload_native_blocks(0, buckets[kind].data() + off, size, ranks[kind].data() + off);
      }
    }
    for (std::size_t i = 0; i < sizes[scalar]; ++i)
      submit_block_reload(*this, ranks[scalar][i], *buckets[scalar][i]);
    return count;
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

