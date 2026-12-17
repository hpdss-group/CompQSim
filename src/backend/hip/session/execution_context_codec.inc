// HipExecutionContext 分节片段:编码窗(报价/结构候选)与有序消费、工作集读取与持久化系列。
// 由 execution_context.hip 在类体内按序包含,不可独立包含。
  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits) override {
    if (block_qubits != layout_b_)
      throw std::invalid_argument("compqsim: encode block geometry differs from the context");
    // 提交编码前先验组内槽位范围:越界槽位不得借阶段总界限串入相邻组。
    quality_state_.require_encode_slot(rank);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const std::uint64_t token = issue_result_token();
    const auto input = backend::hip::as_const(slot_view(rank));
    EncodedResult result;
    result.token = token;
    result.ws_rank = rank;
    if (!quality_state_.collecting()) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        ensure_native_codec();
        planar_source_ = codecs_.codec()->pack_raw(input, block_amplitudes_);
      }
      result.meta.representation = compqsim::compression::Representation::kRaw;
      result.meta.format_version = compression::kFormatVersion;
      result.meta.scalar_type = compression::ScalarType::kFp32;
      result.meta.amplitude_count = static_cast<std::uint32_t>(block_amplitudes_);
      result.meta.payload_len = static_cast<std::uint32_t>(raw_block_bytes_);
      result.meta.params = compression::RawParams{};
      result.from_encoded_io = workspace_layout_ == WorkspaceLayout::kSoA;
      if constexpr (kProfiling) {
        ++stats_.encode_calls_raw;
        host_submit_ms_ += ms_since(t0);
      }
      return result;
    }
    ensure_native_codec();
    auto& window = encode_window_;
    const bool prepared = window.pending();
    if (prepared && (quality_state_.exact() || banks_->current_bank() != window.bank ||
                     rank != window.first_rank + window.next))
      throw std::logic_error("compqsim: prepared encode does not match the active trial");
    const auto slot = window.next;
    const bool settle_window = !quality_state_.exact() && (!prepared || slot + 1 == window.inputs.size());
    std::optional<compression::unified_window::Moments> final_moments;
    backend::hip::PlanarEncodeResult encoded;
    const bool structure_slot = prepared && slot < window.selection.chosen.size() &&
                                compression::is_structure_kind(window.selection.chosen[slot]);
    if (prepared && window.raw_fallback) {
      // 选择器阶梯 rung 2:Raw 独立编码(实际矩在下方累计并整窗结算)。
      encoded=codecs_.codec()->encode_raw(input);
    } else if (prepared && window.any_structure()) {
      if (window.generic_retained) {
        auto generic=codecs_.codec()->encode_prepared(slot, nullptr);
        encoded = structure_slot ? structure_codec_->at(slot) : generic;
      } else {
        encoded=structure_codec_->at(slot);
      }
    } else if (prepared) {
      encoded=codecs_.codec()->encode_prepared(slot, settle_window ? &final_moments : nullptr);
    } else if (quality_state_.exact()) {
      encoded=codecs_.codec()->encode_raw(input);
    } else {
      codecs_.codec()->prepare_budget_encode_batch({input}, planar_window_budget(), nullptr, nullptr);
      encoded=codecs_.codec()->encode_prepared(0, &final_moments);
    }
    if (prepared && !window.raw_fallback && !structure_slot && !window.quote.sizes.empty() &&
        compression::envelope_header_size(encoded.meta)+encoded.meta.payload_len!=window.quote.sizes[slot])
      throw std::logic_error("compqsim: native byte quote disagrees with committed packet");
    if (prepared) ++window.next;
    if (encoded.quality.moments.nonfinite != 0)
      throw std::runtime_error("compqsim: non-finite amplitude in working set; simulation failed");
    compression::validate_block_meta(encoded.meta);
    result.meta = encoded.meta;
    result.from_encoded_io = true;
    planar_source_ = encoded.device_payload;
    if (result.meta.payload_len != 0 && planar_source_ == nullptr)
      throw std::runtime_error("compqsim: encoder returned a null nonempty payload");
    stats_.native_compress_calls += encoded.stats.native_compress_calls;
    stats_.native_batched_scan_blocks += encoded.stats.prepared_scan;
    stats_.native_batched_quality_blocks += encoded.stats.prepared_quality;
    stats_.native_planes += encoded.stats.native_streams;
    stats_.abs_rejections += encoded.stats.abs_rejected ? 1 : 0;
    stats_.codec_compress_ms += encoded.stats.compress_ms;
    stats_.codec_validation_ms += encoded.stats.validation_ms;
    stats_.codec_prepare_ms += encoded.stats.prepare_ms;
    quality_state_.write_bound(rank, encoded.quality);
    if (prepared && (window.any_structure() || window.raw_fallback))
      window.actual_moments.add(encoded.quality.moments);
    if (settle_window && prepared && (window.any_structure() || window.raw_fallback))
      final_moments=window.actual_moments;
    if (settle_window)
      unified_settle(prepared ? window.first_rank : rank,
                     prepared ? window.inputs.size() : 1, final_moments);
    if constexpr (kProfiling) {
      // Exact Zero blocks are excluded; native plane attempts have a separate counter.
      if (compression::is_lossy_representation(encoded.meta.representation)) ++stats_.encode_calls_lossy;
      if (encoded.meta.representation == compqsim::compression::Representation::kRaw) ++stats_.encode_calls_raw;
      if (encoded.stats.raw_fallback) ++stats_.raw_fallbacks;
      host_submit_ms_ += ms_since(t0);
    }
    report_ledger();
    return result;
  }

  backend::hip::PlanarWindowBudget planar_window_budget() const {
    const auto& limits = budget_ledger_.limits();
    return {window_direction_, double(limits.lo), double(limits.hi),
            budget_stage_energy_, budget_stage_amplitudes_, budget_ledger_.available(),
            limits.direction, limits.slope, budget_ledger_.gain_cap(), limits.bound};
  }


  // A window owns the ordered views and metadata for one prepared packet set.
  // The selected codec keeps the device buffers until the slots are consumed.
  struct EncodeWindow {
    struct StockQuote {
      std::uint64_t bytes=0;
      std::size_t streams=0;
      std::vector<std::size_t> sizes;
    } quote;
    std::vector<backend::hip::ConstComplexView> inputs;
    backend::hip::PlanarWindowBudget budget;
    std::uint64_t first_rank=0;
    unsigned bank=0;
    std::size_t next=0;
    // 选择器结果(逐槽选中候选 + 阶梯);结构槽消费 structure codec 结果,
    // 其余槽消费 generic 已备包。generic_retained 标记混合窗:generic
    // 包须逐槽推进(结构槽丢弃其结果)以保持已备包索引有序。
    // raw_fallback 为选择器 rung 2(整窗 Raw 独立编码)。
    compression::SelectionResult selection;
    bool raw_fallback=false;
    bool generic_retained=false;
    // Actual writeback moments accumulated per consumed slot; settlement
    // uses these (not the prepare-time precheck moments) so ledger
    // accounting always matches what was written.
    compression::unified_window::Moments actual_moments;
    void (*after_submit)(void*)=nullptr;
    void* after_user=nullptr;
    bool after_fired=false;
    void fire_after_submit() {
      if (!after_fired && after_submit) { after_fired=true; after_submit(after_user); }
    }
    static void forward_after_submit(void* self) {
      static_cast<EncodeWindow*>(self)->fire_after_submit();
    }
    bool any_structure() const {
      for (const auto kind : selection.chosen)
        if (compression::is_structure_kind(kind)) return true;
      return false;
    }

    bool pending() const { return next<inputs.size(); }
  } encode_window_;

  struct StructureStockStats {
    std::size_t prepared=0, committed=0, discarded=0;
  } structure_stock_stats_;

  std::uint64_t prepare_structure_budget_stock(std::uint64_t candidate_bytes) {
    auto& packet=encode_window_.quote;
    auto& stats=structure_stock_stats_;
    const bool screen=candidate_bytes!=0;
    auto* codec=codecs_.codec();
    if (screen) codec->configure_live_quote_screen(candidate_bytes);
    // Forward the successor callback at generic first submit instead of
    // deferring it until after the quote readback below.
    const auto planes=codec->prepare_budget_encode_batch(
        encode_window_.inputs,encode_window_.budget,
        &EncodeWindow::forward_after_submit,&encode_window_);
    if (screen) {
      const bool skip=codec->live_quote_screen_skipped();
      codec->configure_live_quote_screen(0);
      if (skip) {
        // The screened nomination prepared scans but no packet; retire the
        // prepared state so the next window starts clean.
        codec->discard_budget_packet();
        return 0;
      }
    }
    packet.bytes=codec->inspect_budget_packet_bytes(encode_window_.inputs,packet.sizes);
    packet.streams=planes;
    ++stats.prepared;
    return packet.bytes;
  }

  std::size_t prepare_window_codec(const BlockId* ids, void (*after_submit)(void*), void* user) {
    auto& window=encode_window_;
    window.quote={};
    window.selection={};
    window.raw_fallback=false;
    window.generic_retained=false;
    window.actual_moments={};
    window.after_submit=after_submit;
    window.after_user=user;
    window.after_fired=false;
    window.budget=planar_window_budget();
    if (batch_width_ && structure_codec_) {
      auto& structure=*structure_codec_;
      structure.configure_real_residual(window.budget.stage_gain_cap,window.budget.credit);
      structure.configure_budget_route_window(budget_ledger_.limits().direction);
      // 后端只提供候选事实:HIP-free 选择器(window_encoder)决定候选
      // 合法性、剪枝、逐槽选择与重试阶梯,账本只读。事实 = 已筛选并打包
      // 的结构候选(at(i):精确报价+预览矩)与 generic 已备包报价/预览;
      // 整窗拒绝时按阶梯回退 generic(已备包复用)或 Raw,账本不变。
      const auto candidate=structure.generate_candidate(window.inputs,ids);
      const bool all_candidate=
          candidate && candidate->candidate_blocks==window.inputs.size();
      // The live quote screen may skip generic preparation only when
      // every block has a template candidate; otherwise generic packets
      // (and their per-slot sizes) are needed for the remaining slots.
      (void)prepare_structure_budget_stock(all_candidate ? candidate->structure_bytes : 0);
      const auto available=structure.pack_candidates();
      const std::size_t blocks=window.inputs.size();
      std::vector<compression::SlotCandidates> slots(blocks);
      bool any_structure_fact=false;
      for (std::size_t i=0;i<blocks;++i) {
        if (window.quote.sizes.size()==blocks) {
          compression::CandidateFact fact;
          fact.kind=compression::CandidateKind::kQuantized;
          fact.predicted.upper_bound_bytes=window.quote.sizes[i];
          fact.exact=compression::ExactQuote{window.quote.sizes[i]};
          if (const auto outcome=codecs_.codec()->prepared_outcome(i,true)) {
            fact.kind=compression::candidate_kind(outcome->meta.representation);
            if (outcome->quality)
              fact.preview=compression::moments_of(outcome->quality->moments);
          }
          slots[i].generic=std::move(fact);
        }
        if (available.size()==blocks && available[i]) {
          const auto& result=structure.at(i);
          compression::CandidateFact fact;
          fact.kind=compression::candidate_kind(result.meta.representation);
          const std::uint64_t exact_bytes=
              compression::envelope_header_size(result.meta)+result.meta.payload_len;
          fact.predicted.upper_bound_bytes=exact_bytes;
          fact.exact=compression::ExactQuote{exact_bytes};
          fact.preview=compression::moments_of(result.quality.moments);
          slots[i].structure=std::move(fact);
          any_structure_fact=true;
        }
      }
      auto selection=compression::select_window_candidates(slots,budget_ledger_);
      window.selection=selection;
      {
        bool any_structure_chosen=false;
        for (const auto kind : selection.chosen)
          any_structure_chosen = any_structure_chosen || compression::is_structure_kind(kind);
        // 结构拒绝计数:存在结构候选但整窗未采用任一结构槽,且候选是被
        // 证明剪枝或在阶梯上被账本拒绝(结构更贵未采用不计)。
        if (any_structure_fact && !any_structure_chosen &&
            (selection.pruned_candidates>0 || selection.ladder_rung>0))
          ++unified_structure_rejected_;
      }
      if (selection.certified && selection.ladder_rung==0) {
        bool any=false, all_structure=!selection.chosen.empty();
        for (const auto kind : selection.chosen) {
          any = any || compression::is_structure_kind(kind);
          all_structure = all_structure && compression::is_structure_kind(kind);
        }
        if (any) {
          if (all_structure) {
            if (window.quote.bytes) {
              codecs_.codec()->discard_budget_packet();
              window.quote={};
              ++structure_stock_stats_.discarded;
            }
            window.fire_after_submit();
            return blocks;
          }
          // 混合窗:generic 已备包获选槽直接复用并逐槽推进未获选槽。
          window.generic_retained=window.quote.bytes!=0;
          ++structure_stock_stats_.committed;
          window.fire_after_submit();
          return window.quote.streams ? window.quote.streams : blocks;
        }
        // 全 generic:落到下方已备包保留路径。
      } else if (selection.ladder_rung==2) {
        // 整窗预览认证在混合与 generic 两级均失败:阶梯末级 Raw 独立编码
        // (encode_block 逐槽 encode_raw 并以实际矩整窗结算)。
        window.raw_fallback=true;
        if (window.quote.bytes) {
          codecs_.codec()->discard_budget_packet();
          window.quote={};
          ++structure_stock_stats_.discarded;
        }
        window.fire_after_submit();
        return blocks;
      }
    }

    if (window.quote.bytes) {
      // Retain the prepared Generic packet and its per-slot byte quote.
      ++structure_stock_stats_.committed;
      window.fire_after_submit();
      return window.quote.streams;
    }
    return codecs_.codec()->prepare_budget_encode_batch(
        window.inputs,window.budget,&EncodeWindow::forward_after_submit,&encode_window_);
  }

  void prepare_group_encode_batch_for_ids(std::uint64_t first_rank, std::uint64_t remaining,
      const BlockId* ids, void (*after_submit)(void*), void* user) override {
    const auto bank = banks_->current_bank();
    if (!quality_state_.collecting() || quality_state_.exact() || !remaining) return;
    auto& window = encode_window_;
    if (window.pending()) {
      if (banks_->current_bank() != window.bank || first_rank != window.first_rank + window.next)
        throw std::logic_error("compqsim: batch ranks must be consumed in order");
      return;
    }
    // Widths whose batch/structure capacity is zero keep the single-block
    // preparation in encode_block. Skip the empty batch.
    const auto count = std::min<std::uint64_t>(remaining,
        std::max(structure_capacity_, batch_width_));
    if (count == 0) return;
    [[maybe_unused]] const auto t0 = profile_now();
    [[maybe_unused]] const auto prior_host_submit = host_submit_ms_;
    ensure_device_window();
    ensure_native_codec();
    if (first_rank + count > quality_state_.blocks_per_group())
      throw std::logic_error("compqsim: encode batch outside bound group");
    window.inputs.clear();
    window.inputs.reserve(count);
    for (std::uint64_t offset = 0; offset < count; ++offset)
      window.inputs.push_back(backend::hip::as_const(slot_view(first_rank + offset)));
    const auto streams=prepare_window_codec(ids,after_submit,user);
    if (banks_->current_bank() != bank || banks_->gate_submission_active())
      throw std::logic_error("compqsim: gate callback did not restore the encoding workspace");
    stats_.native_batched_encode_streams += streams;
    record_batch_width(count, streams);
    window.first_rank = first_rank;
    window.bank = bank;
    window.next = 0;
    if constexpr (kProfiling)
      host_submit_ms_ += std::max(0.0, ms_since(t0) - (host_submit_ms_ - prior_host_submit));
  }

  void persist(const EncodedResult& result, std::byte* destination, std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.meta.payload_len != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      staging_->download_wait(destination, result.meta.payload_len, result_source(result));
      if constexpr (kProfiling) {
        stats_.bytes_d2h += result.meta.payload_len;
        host_submit_ms_ += ms_since(t0);
      }
    }
    result_consumed_ = true;
  }

  void persist_to_device(const EncodedResult& result, void* destination,
                         std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.meta.payload_len != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      hip_check(hipMemcpyAsync(destination, result_source(result), result.meta.payload_len,
                               hipMemcpyDeviceToDevice, stream_), "hipMemcpyAsync(D2D persist)");
      if constexpr (kProfiling) host_submit_ms_ += ms_since(t0);
    }
    result_consumed_ = true;
  }

  void persist_async(const EncodedResult& result, std::byte* destination,
                     std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.meta.payload_len != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      static_cast<void>(
          staging_->download_submit(destination, result.meta.payload_len, result_source(result)));
      if constexpr (kProfiling) {
        stats_.bytes_d2h += result.meta.payload_len;
        host_submit_ms_ += ms_since(t0);
      }
    }
    // A zero packet consumes the token without any memcpy. Nonzero source
    // reads are now queued on the same stream that the next codec use waits on.
    result_consumed_ = true;
  }

  bool poll_persists() override { return staging_->poll_all_downloads(); }

  void read_workspace_range(std::uint64_t first_amplitude, std::byte* output,
                            std::uint64_t bytes) override {
    if (first_amplitude + (bytes + sizeof(StateAmplitude) - 1) / sizeof(StateAmplitude) >
        ws_valid_amplitudes_)
      throw std::invalid_argument("compqsim: workspace range read exceeds valid range");
    if (bytes == 0) return;
    if (output == nullptr)
      throw std::invalid_argument("compqsim: null workspace range read output");
    read_workspace_transfer(first_amplitude, output, bytes);
  }

  void read_workspace(std::byte* output, std::uint64_t bytes) override {
    if (bytes > ws_bytes_) throw std::invalid_argument("compqsim: workspace read exceeds capacity");
    if (bytes == 0) return;
    if (output == nullptr) throw std::invalid_argument("compqsim: null workspace read output");
    [[maybe_unused]] const auto t0 = profile_now();
    read_workspace_transfer(0, output, bytes);
    if constexpr (kProfiling) {
      stats_.bytes_d2h += bytes;
      host_submit_ms_ += ms_since(t0);
    }
  }

