// HipExecutionContext 分节片段:生命周期、双工作区选择、块上传/解码、原生重载与门应用缩放。
// 由 execution_context.hip 在类体内按序包含,不可独立包含。
  HipExecutionContext(const Options& options, const ExecutionPlan& plan,
                      const std::vector<StageProductPrior>& stage_priors,
                      const compression::RuntimeSwitches& runtime_switches,
                      std::size_t rank_count = 1)
      : options_(options), workspace_layout_(workspace_layout_for_options(options)) {
    options_.validate();
    dither_key_replay_ = runtime_switches.dither_key_replay;
    // 退役开关的唯一校验点是 simulate 启动时的 describe(单一 env 捕获);
    // 本构造不再重读 env。
    for (auto& counter : gate_plan_hits_) counter.store(0, std::memory_order_relaxed);
    const auto geometry = context_geometry(plan);
    layout_b_ = geometry.block_qubits;
    block_amplitudes_ = geometry.block_amplitudes;
    raw_block_bytes_ = block_amplitudes_ * sizeof(float2);
    ws_qubits_ = geometry.ws_qubits;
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
                    options_.codec == "native";
      const bool lossy = (options_.codec == "native");
      const auto admission = device_admission(options_);
      const auto [profile, width, second_bank] = select_context_allocation(
          options_, plan, geometry, norm_audit_, rank_count,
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
      const auto staging_bytes = context_planning::staging_slot_bytes(raw_block_bytes_);
      const auto rep = lossy ? compression::representation_for_options_codec(options_.codec)
                             : compression::Representation::kRaw;
      pool_key_ = ContextResourceKey{
          options_.device_id, workspace_layout_, ws_bytes_, second_bank, lossy, rep,
          block_amplitudes_, batch_width_, dither_key_replay_,
          lossy ? profile.io_bytes : 0, structure_capacity_, staging_bytes,
          profile.alias_reload_bytes, norm_audit_};
      prior_accounting_bytes_ = profile.prior_host_bytes;
      if (auto cached = ContextResourcePool::instance().acquire(pool_key_)) {
        stream_ = cached->stream;
        cached->stream = nullptr;
        banks_ = std::move(cached->banks);
        codecs_ = std::move(cached->codecs);
        structure_codec_ = std::move(cached->structure_codec);
        staging_ = std::move(cached->staging);
        orbit_reload_items_ = std::move(cached->orbit_reload_items);
        audit_result_ = std::move(cached->audit_result);
        resident_status_ = std::move(cached->resident_status);
        resident_status_.clear();
        banks_->reset_for_run(second_bank);
        if (lossy) {
          codecs_.codec()->reset_for_run();
          verify_codec_allocation(profile.codec_device_bytes, profile.codec_host_bytes);
          prime_workers_ = width && geometry.workspace.max_groups == 1;
        }
        if (structure_codec_) structure_codec_->reset_for_run(stage_priors);
      } else {
        ContextResourcePool::instance().evict(options_.device_id);
        if (norm_audit_) audit_result_.allocate(kAuditMaxBlocks * sizeof(double));
        hip_check(hipStreamCreateWithFlags(&stream_, second_bank ? hipStreamNonBlocking : hipStreamDefault),
                  "create producer stream");
        banks_ = std::make_unique<WorkspaceBanks>(stream_, ws_bytes_, second_bank);
        if (lossy) {
          codecs_.ensure_encoded_io(profile.io_bytes);
          codecs_.install(std::make_unique<backend::hip::PlanarCodec>(
                              block_amplitudes_, stream_, workspace_layout_, rep,
                              batch_width_, dither_key_replay_));
          verify_codec_allocation(profile.codec_device_bytes, profile.codec_host_bytes);
          // A single full-width group can hide lazy queue setup behind its gates.
          prime_workers_ = width && geometry.workspace.max_groups == 1;
        }
        if (structure_capacity_)
          structure_codec_ = std::make_unique<backend::hip::NativeStructureCodec>(
              structure_capacity_, stream_, stage_priors, runtime_switches.dither_key_replay,
              static_cast<unsigned>(block_amplitudes_), workspace_layout_,
              workspace_layout_ == WorkspaceLayout::kAoS);
        staging_ = std::make_unique<PinnedStaging>(staging_bytes, stream_);
        if (profile.alias_reload_bytes) orbit_reload_items_.allocate(profile.alias_reload_bytes);
      }
      orbit_alias_trial_.reserve(profile.alias_slots, profile.alias_blocks,
                                 static_cast<std::size_t>(block_amplitudes_),
                                 workspace_layout_);
      pool_eligible_ = true;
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
    banks_->begin_gates(checked);
  }

  void end_overlap_gates() override {
    banks_->end_gates();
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
    if (workspace_layout_ == WorkspaceLayout::kAoS)
      structure_codec_->prefetch_screen(workspace_view().aos, quality_state_.blocks_per_group());
  }

  void wait_overlap_gates() override {
    banks_->wait_gates();
  }

  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null block payload");
    compression::validate_host_block_payload(meta, payload, len);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    drain_resident_scratch();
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
    drain_resident_scratch();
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
      clear_zero_slots(output, 1, stream_);
      return;
    }
    ensure_payload_codec(meta);
    const auto start = std::chrono::steady_clock::now();
    if (compression::is_native_structure_path(meta.representation)) {
      const backend::hip::NativeDecodeItem item{&meta,codecs_.encoded_io(),output};
      structure_codec_->decode(&item,1);
    } else {
      codecs_.codec()->decode(meta, codecs_.encoded_io(), output);
    }
    stats_.codec_decode_ms += milliseconds_since(start);
  }

  void clear_zero_slots(backend::hip::ComplexView output, std::size_t count, hipStream_t queue) {
    // A group can exceed 4 GiB. Keep individual fills within a signed 32-bit byte count.
    const auto clear = [&](void* base, std::uint64_t bytes) {
      constexpr std::uint64_t chunk = 1ull << 30;
      for (std::uint64_t off = 0; off < bytes; off += chunk)
        hip_check(hipMemsetAsync(static_cast<std::byte*>(base) + off, 0,
                                 std::min(bytes - off, chunk), queue), "clear zero slots");
    };
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      clear(output.real, count * block_amplitudes_ * sizeof(float));
      clear(output.imaginary, count * block_amplitudes_ * sizeof(float));
    } else {
      clear(output.aos, count * raw_block_bytes_);
    }
  }

  void validate_zero(std::uint64_t rank, const compression::CompressedBlock& block) const {
    validate_upload(rank, block.meta, 0);
    if (!block.payload.null())
      throw std::invalid_argument("compqsim: zero block has a payload");
  }

  std::size_t reload_zero_run(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) {
    std::size_t count = 0;
    while (count < remaining &&
           blocks[count]->meta.representation == compression::Representation::kZero) {
      validate_zero(first_rank + count, *blocks[count]);
      ++count;
    }
    const auto valid = ws_valid_amplitudes_ / block_amplitudes_;
    if (first_rank >= valid || count > valid - first_rank)
      throw std::invalid_argument("compqsim: zero run exceeds active workspace");
    ensure_device_window();
    clear_zero_slots(slot_view(first_rank), count, stream_);
    return count;
  }

  std::size_t reload_group_native(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (remaining && blocks[0]->meta.representation == compression::Representation::kZero) {
      if (refill_.issued) return reload_group_native_bucketed(first_rank, blocks, remaining);
      return reload_zero_run(first_rank, blocks, remaining);
    }
    if (!batch_width_ || codecs_.capacity() < batch_width_ * raw_block_bytes_) return 0;
    const auto limit = std::min(remaining, batch_width_);
    if (!limit) return 0;
    std::size_t count = 0;
    const bool structure = structure_codec_ &&
        compression::is_native_structure_path(blocks[0]->meta.representation);
    const auto packet_codec = structure ? blocks[0]->meta.representation
        : compression::representation_for_options_codec(options_.codec);
    // Template packets (exact structural and lossy product) share one
    // decoder and one batch; Real packets batch only with Real.
    const bool template_run =
        compression::is_template_representation(blocks[0]->meta.representation);
    const bool real_run = compression::is_real_representation(blocks[0]->meta.representation);
    while (count < limit &&
           ((template_run &&
             compression::is_template_representation(blocks[count]->meta.representation)) ||
            (real_run && compression::is_real_representation(blocks[count]->meta.representation)) ||
            (!template_run && !real_run &&
             blocks[count]->meta.representation == packet_codec)))
      ++count;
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
        compression::is_native_structure_path(blocks[0]->meta.representation);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    ensure_native_codec();
    if (!structure && layout_b_ <= 16 && workspace_layout_ == WorkspaceLayout::kAoS) {
      if (auto ready = reload_resident(first_rank, blocks, count, ranks, true)) return ready;
    }
    drain_resident_scratch();
    std::vector<std::pair<const compression::CompressedBlock*,
                          backend::hip::ComplexView>> items;
    items.reserve(count);
    for (std::size_t offset = 0; offset < count; ++offset) {
      const auto rank = ranks ? ranks[offset] : first_rank + offset;
      const auto& block = *blocks[offset];
      validate_upload(rank, block.meta, block.meta.payload_len);
      items.emplace_back(&block, slot_view(rank));
      if constexpr (kProfiling) stats_.bytes_h2d += block.meta.payload_len;
    }
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
    const auto started = std::chrono::steady_clock::now();
    std::size_t streams = 0;
    decode_batch_to_views(items, &streams);
    stats_.native_batched_reload_streams += streams;
    record_batch_width(count, streams);
    stats_.codec_decode_ms += milliseconds_since(started);
    return count;
  }

  // 统一批量解码到任意视图(普通 reload 与 Alias 实测共用):按表示分桶
  // (Zero 清零 / Raw 标量解码 / 结构批量 / Planar 批量),主机包经 staging
  // 落入 encoded_io 分槽,设备包直读;分块上限取 encoded_io 槽数与批宽较小者。
  // Alias 表示禁止出现(调用方筛选时已跳过)。
  void decode_batch_to_views(
      const std::vector<std::pair<const compression::CompressedBlock*,
                                  backend::hip::ComplexView>>& items,
      std::size_t* streams_out = nullptr) {
    drain_resident_scratch();
    struct Pending {
      const compression::CompressedBlock* block;
      backend::hip::ComplexView view;
    };
    std::vector<Pending> template_items;
    std::vector<Pending> real_items;
    std::vector<Pending> planar_items;
    std::vector<Pending> raw_items;
    for (const auto& [block, view] : items) {
      if (!block) throw std::invalid_argument("compqsim: decode-to-view missing block");
      validate_meta(block->meta);
      const auto rep = block->meta.representation;
      if (rep == compression::Representation::kZero) {
        if (workspace_layout_ == WorkspaceLayout::kSoA) {
          hip_check(hipMemsetAsync(view.real, 0, block_amplitudes_ * sizeof(float), stream_),
                    "decode-to-view zero real");
          hip_check(hipMemsetAsync(view.imaginary, 0, block_amplitudes_ * sizeof(float), stream_),
                    "decode-to-view zero imaginary");
        } else {
          hip_check(hipMemsetAsync(view.aos, 0, raw_block_bytes_, stream_),
                    "decode-to-view zero");
        }
        continue;
      }
      if (rep == compression::Representation::kAlias)
        throw std::invalid_argument("compqsim: alias packet is not a valid decode owner");
      if (rep == compression::Representation::kRaw) {
        raw_items.push_back({block, view});
        continue;
      }
      ensure_payload_codec(block->meta);
      // Real and template packets go through different decoders; they
      // must never share a batch dispatched on its first item.
      if (compression::is_real_representation(rep)) {
        real_items.push_back({block, view});
      } else if (compression::is_template_representation(rep)) {
        template_items.push_back({block, view});
      } else {
        planar_items.push_back({block, view});
      }
    }
    const auto io_blocks = static_cast<std::size_t>(std::max<std::uint64_t>(
        1, codecs_.capacity() / std::max<std::uint64_t>(raw_block_bytes_, 1)));
    const auto stage_into = [&](const compression::CompressedBlock& block,
                                std::byte* destination) -> const void* {
      if (block.payload.tier == MemoryTier::kDevice) {
        const void* payload =
            memory::MemoryManager::instance().device_read(block.payload);
        if (!payload) throw std::invalid_argument("compqsim: null device block payload");
        return payload;
      }
      const auto* source = memory::block_payload_read(block);
      if (!source) throw std::invalid_argument("compqsim: null block payload");
      compression::validate_host_block_payload(block.meta, source, block.meta.payload_len);
      staging_->upload_async(source, block.meta.payload_len, destination);
      return destination;
    };
    const auto decode_bucket = [&](std::vector<Pending>& bucket, std::size_t max_items,
                                   bool structure) {
      std::vector<backend::hip::NativeDecodeItem> staged;
      std::size_t begin = 0;
      while (begin < bucket.size()) {
        const auto count = std::min({bucket.size() - begin, max_items, io_blocks});
        staged.clear();
        staged.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
          const auto& pending = bucket[begin + i];
          auto* destination = static_cast<std::byte*>(codecs_.encoded_io()) +
                              i * raw_block_bytes_;
          staged.push_back({&pending.block->meta,
                            stage_into(*pending.block, destination), pending.view});
        }
        if (structure) {
          structure_codec_->decode(staged.data(), staged.size());
          if (streams_out) *streams_out += staged.size();
        } else {
          const auto streams = codecs_.codec()->decode_native_batch(staged);
          if (streams_out) *streams_out += streams;
        }
        begin += count;
      }
    };
    for (auto* bucket : {&template_items, &real_items}) {
      if (bucket->empty()) continue;
      if (!structure_codec_)
        throw std::invalid_argument("compqsim: native structure reload needs its runtime");
      decode_bucket(*bucket,
                    structure_capacity_ ? structure_capacity_ : io_blocks, true);
    }
    if (!planar_items.empty()) {
      ensure_native_codec();
      decode_bucket(planar_items, batch_width_ ? batch_width_ : io_blocks, false);
    }
    if (!raw_items.empty()) {
      ensure_native_codec();
      // Raw 无批量路径(标量解码含 SoA 解交织),逐个同步解码;有损阶段的
      // Raw 回退块占比低,逐个成本可接受。
      for (const auto& pending : raw_items) {
        auto* destination = static_cast<std::byte*>(codecs_.encoded_io());
        const void* payload = stage_into(*pending.block, destination);
        codecs_.codec()->decode(pending.block->meta, payload, pending.view);
        if (streams_out) *streams_out += 1;
      }
    }
  }

  bool can_batch_structures() const {
    return structure_codec_ && options_.codec == "native" &&
           backend::hip::structure_geometry_supported(block_amplitudes_) &&
           batch_width_ >= 2 &&
           codecs_.capacity() >= batch_width_ * raw_block_bytes_;
  }

  bool can_refill_group(std::uint64_t blocks) const override {
    return !pace_encode_ && !norm_audit_ && !refill_.issued &&
           layout_b_ <= 16 && workspace_layout_ == WorkspaceLayout::kAoS &&
           can_batch_structures() && banks_->second_available() &&
           blocks > batch_width_ && blocks == ws_valid_amplitudes_ / block_amplitudes_;
  }

  void offer_refill(std::vector<const compression::CompressedBlock*> inputs) override {
    if (!can_refill_group(inputs.size()) || !refill_.inputs.empty() ||
        std::find(inputs.begin(), inputs.end(), nullptr) != inputs.end())
      throw std::logic_error("compqsim: invalid resident refill offer");
    const auto prior = refill_.inputs.capacity();
    refill_.inputs = std::move(inputs);
    if (refill_.inputs.capacity() != prior) report_ledger();
  }

  // The other bank must already own the gate queue. The producer event
  // fences all reads of retired slots, including raw copies and host spills.
  void refill_released(std::size_t released) {
    const auto n = refill_.inputs.size();
    if (released <= refill_.issued || !n || !banks_->any_gate_pending() || resident_pending_)
      return;
    if (released > n || copy_count_ || !result_consumed_ || encode_window_.pending() ||
        (refill_.issued && resident_bank_ != banks_->current_bank()))
      throw std::logic_error("compqsim: invalid workspace refill boundary");
    if (!reload_resident(0, refill_.inputs.data(), n, nullptr, false, released)) {
      if (refill_.issued) throw std::logic_error("compqsim: interrupted workspace refill");
      refill_.inputs.clear();
    }
  }

  std::size_t reload_resident(std::uint64_t first_rank,
                              const compression::CompressedBlock* const* blocks,
                              std::size_t available, const std::uint64_t* ranks = nullptr,
                              bool require_all = false, std::size_t released = 0) {
    namespace native = backend::hip::native_codec::detail;
    if (available < 2 || layout_b_ > 16 || workspace_layout_ != WorkspaceLayout::kAoS ||
        codecs_.capacity() <= sizeof(native::ResidentScratch) ||
        raw_block_bytes_ == 0 || raw_block_bytes_ > native::resident_max_bytes)
      return 0;
    const auto limit =
        std::min(available, (codecs_.capacity() - sizeof(native::ResidentScratch)) / sizeof(int));
    auto& manager = memory::MemoryManager::instance();
    // Validate the complete immutable group before lending its first slot.
    const auto begin = released ? refill_.issued : 0;
    std::size_t count = begin ? available : 0;
    bool clear_status = false;
    for (; count < limit; ++count) {
      const auto& block = *blocks[count];
      const auto& meta = block.meta;
      if (released && meta.representation == compression::Representation::kZero) {
        validate_zero(first_rank + count, block);
        clear_status = true;
        continue;
      }
      if (block.payload.tier != MemoryTier::kDevice) break;
      if (meta.representation != compression::Representation::kQuantized) {
        if (!structure_codec_ || !compression::is_native_structure_path(meta.representation)) break;
        clear_status = true;
      }
      validate_upload(ranks ? ranks[count] : first_rank + count, meta, meta.payload_len);
      if (meta.payload_len > block.payload.capacity)
        throw std::invalid_argument("compqsim: resident packet exceeds its lease");
      const auto* data = manager.device_read(block.payload);
      if (!data || reinterpret_cast<std::uintptr_t>(data) % 8) break;
    }
    if (count < 2 || (count < available && (require_all || count < batch_width_))) return 0;
    if (resident_status_.size() < count) {
      if (!host_capacity_fits(count * sizeof(int))) return 0;
      resident_status_.ensure(count);
      report_ledger();
    }
    ensure_device_window();
    auto* scratch = static_cast<native::ResidentScratch*>(codecs_.encoded_io());
    auto* reported = reinterpret_cast<int*>(scratch + 1);
    // Only complete, consecutive, double-buffered groups can defer status
    // validation. Partial groups need the shared upload scratch immediately.
    if (resident_pending_) throw std::logic_error("compqsim: multiple resident groups in flight");
    const bool complete = !require_all && banks_->second_available() && !first_rank &&
                          count == available && count == ws_valid_amplitudes_ / block_amplitudes_;
    if (released && !complete) return 0;
    if (complete) banks_->enter_reload();
    const auto queue = complete ? banks_->reload_stream() : stream_;
    const auto started = std::chrono::steady_clock::now();
    const auto launch_width = std::min(batch_width_, native::batch_max_packets);
    native::ResidentBatch batch;
    backend::hip::NativeDecodeItem real[native::batch_max_packets];
    backend::hip::NativeDecodeItem tmpl[native::batch_max_packets];
    unsigned n = 0, r = 0, t = 0;
    auto submit = [&] {
      native::submit_resident(batch, n, static_cast<int>(raw_block_bytes_),
                              reinterpret_cast<float*>(slot_view(0).aos), scratch, reported, queue);
      record_batch_width(n, n);
      reported += n;
      n = 0;
    };
    auto submit_real = [&] {
      structure_codec_->enqueue_real(real, r, reinterpret_cast<unsigned*>(reported), queue);
      record_batch_width(r, r);
      reported += r;
      r = 0;
    };
    auto submit_template = [&] {
      structure_codec_->enqueue_template(tmpl, t, reinterpret_cast<unsigned*>(reported), queue);
      record_batch_width(t, t);
      reported += t;
      t = 0;
    };
    if (clear_status)
      hip_check(hipMemsetAsync(reported + begin, 0, (count - begin) * sizeof(int), queue),
                "clear resident status");
    reported += begin;
    const auto end = released ? released : count;
    std::size_t zeros = 0;
    for (std::size_t i = begin; i < end; ++i) {
      const auto& block = *blocks[i];
      if (block.meta.representation == compression::Representation::kZero) {
        const auto start = i;
        while (i + 1 < end && blocks[i + 1]->meta.representation == compression::Representation::kZero) ++i;
        const auto length = i - start + 1;
        if (end < count && length > (end - begin) / 2)
          codecs_.codec()->pace_refill(queue);
        clear_zero_slots(slot_view(start), length, queue);
        zeros += length;
        continue;
      }
      const auto* data = static_cast<const unsigned char*>(manager.device_read(block.payload));
      const auto slot = ranks ? ranks[i] : first_rank + i;
      if (compression::is_real_representation(block.meta.representation)) {
        real[r++] = {&block.meta, data, slot_view(slot)};
        if (r == launch_width) submit_real();
      } else if (compression::is_template_representation(block.meta.representation)) {
        tmpl[t++] = {&block.meta, data, slot_view(slot)};
        if (t == launch_width) submit_template();
      } else {
        batch.packets.data[n] = data;
        batch.packets.ranks[n] = slot;
        batch.sizes[n] = int(block.meta.payload_len);
        batch.bounds.values[n] =
            float(std::get<compression::InterleavedParams>(block.meta.params).error_bound);
        if (++n == launch_width) submit();
      }
    }
    if (n) submit();
    if (r) submit_real();
    if (t) submit_template();
    stats_.native_batched_reload_streams += end - begin - zeros;
    if (complete) {
      if (released) refill_.issued = end;
      if (end == count) {
        resident_refilled_ = released != 0;
        if (resident_refilled_) banks_->mark_refill();
        resident_pending_ = count;
      }
      resident_bank_ = banks_->current_bank();
    } else {
      consume_resident(count, queue);
    }
    stats_.codec_decode_ms += milliseconds_since(started);
    return count;
  }

  void consume_resident(std::size_t count, hipStream_t queue) {
    using Scratch = backend::hip::native_codec::detail::ResidentScratch;
    auto* reported = static_cast<Scratch*>(codecs_.encoded_io()) + 1;
    auto& status = resident_status_;
    hip_check(
        hipMemcpyAsync(status.data(), reported, count * sizeof(int), hipMemcpyDeviceToHost, queue),
        "read group status");
    hip_check(hipStreamSynchronize(queue), "check resident group");
    for (std::size_t i = 0; i < count; ++i)
      if (status[i]) throw std::invalid_argument("compqsim: invalid resident native packet");
  }

  void drain_resident_scratch() {
    if (!resident_pending_) return;
    const auto started = std::chrono::steady_clock::now();
    consume_resident(std::exchange(resident_pending_, 0), banks_->reload_stream());
    refill_.issued = 0;
    refill_.inputs.clear();
    stats_.codec_decode_ms += milliseconds_since(started);
  }

  void finish_resident() {
    if (!resident_pending_) return;
    if (banks_->current_bank() != resident_bank_)
      throw std::logic_error("compqsim: wrong resident bank");
    const auto started = std::chrono::steady_clock::now();
    consume_resident(std::exchange(resident_pending_, 0), banks_->reload_stream());
    stats_.codec_decode_ms += milliseconds_since(started);
  }

  std::size_t reload_group_native_bucketed(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (!can_batch_structures()) return 0;

    if (refill_.issued) {
      if (first_rank || banks_->current_bank() != resident_bank_ ||
          remaining != refill_.inputs.size() || remaining != refill_.issued ||
          remaining != resident_pending_ ||
          !std::equal(refill_.inputs.begin(), refill_.inputs.end(), blocks))
        throw std::logic_error("compqsim: resident refill differs from the admitted inputs");
      refill_.issued = 0;
      refill_.inputs.clear();
      return remaining;  // begin_overlap_gates still checks every status.
    }
    if (auto ready = reload_resident(first_rank, blocks, remaining)) return ready;

    constexpr std::size_t width = 2 * backend::hip::PlanarCodec::kNativeBatchBlocks;
    enum Kind : unsigned { scalar, pfpl, real, pattern, kinds };
    const auto classify = [&](const compression::BlockMeta& meta) -> Kind {
      if (meta.representation == compqsim::compression::Representation::kQuantized) return pfpl;
      if (compression::is_real_representation(meta.representation)) return real;
      if (compression::is_template_representation(meta.representation)) return pattern;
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
                              gates, count, banks_->submission_stream(), workspace_layout_,
                              &gate_plan_hits_);
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
  }

  void scale_working_set(std::complex<double> factor) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    backend::hip::scale_state(workspace_view(), ws_valid_amplitudes_, factor,
                              banks_->submission_stream(), workspace_layout_);
    if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
  }

