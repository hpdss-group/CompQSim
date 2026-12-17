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
    // Fetch by planned source, never by final representation: Planar may
    // itself produce Zero/Raw/Quantized, templates may produce Zero.
    if (prepared && window.plan_active) {
      const auto source = window.plan.sources.at(slot);
      if (source == compression::SlotSource::kPlanar) {
        encoded=codecs_.codec()->encode_prepared(slot, nullptr);
      } else if (source == compression::SlotSource::kRaw) {
        if (window.generic_prepared) codecs_.codec()->skip_prepared(slot);
        encoded=codecs_.codec()->encode_raw(input);
      } else {
        encoded=structure_codec_->at(slot);
        if (window.generic_prepared) codecs_.codec()->skip_prepared(slot);
      }
    } else if (prepared) {
      encoded=codecs_.codec()->encode_prepared(slot, settle_window ? &final_moments : nullptr);
    } else if (quality_state_.exact()) {
      encoded=codecs_.codec()->encode_raw(input);
    } else {
      codecs_.codec()->prepare_budget_encode_batch({input}, planar_window_budget(), nullptr, nullptr);
      encoded=codecs_.codec()->encode_prepared(0, &final_moments);
    }
    if (prepared && window.plan_active &&
        window.plan.sources.at(slot) == compression::SlotSource::kPlanar &&
        !window.plan.expected_bytes.empty() && window.plan.expected_bytes[slot] &&
        compression::envelope_header_size(encoded.meta)+encoded.meta.payload_len!=window.plan.expected_bytes[slot])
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
    if (prepared && window.plan_active)
      window.actual_moments.add(encoded.quality.moments);
    if (settle_window && prepared && window.plan_active) {
      // Certified preview and actual writeback must agree exactly (same
      // slot order, same per-slot moments); a disagreement is a protocol
      // error, never a post-settlement retry.
      if (window.plan.certified && window.plan.preview_aggregate) {
        const auto& actual = window.actual_moments;
        const auto& preview = *window.plan.preview_aggregate;
        if (actual.n != preview.n || actual.q != preview.q ||
            actual.error != preview.error || actual.valid != preview.valid)
          throw std::logic_error("compqsim: writeback moments disagree with certified preview");
      }
      final_moments=window.actual_moments;
    }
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
    std::vector<backend::hip::ConstComplexView> inputs;
    backend::hip::PlanarWindowBudget budget;
    std::uint64_t first_rank=0;
    unsigned bank=0;
    std::size_t next=0;
    // 逐槽计划(单一真源,按原始槽位顺序):每槽来源决定取包后端,最终表示
    // 由取回结果的 BlockMeta 决定。generic_prepared/generic_submitted 只
    // 描述当前 Planar 备包集合(掩码提交的实际子集),不是选择标记。
    compression::WindowPlan plan;
    bool plan_active=false;
    bool generic_prepared=false;
    std::vector<char> generic_submitted;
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

    bool pending() const { return next<inputs.size(); }
  } encode_window_;

  struct StructureStockStats {
    std::size_t prepared=0, committed=0, discarded=0;
  } structure_stock_stats_;

  std::size_t prepare_window_codec(const BlockId* ids, void (*after_submit)(void*), void* user) {
    auto& window=encode_window_;
    window.plan={};
    window.plan_active=false;
    window.generic_prepared=false;
    window.generic_submitted.clear();
    window.actual_moments={};
    window.after_submit=after_submit;
    window.after_user=user;
    window.after_fired=false;
    window.budget=planar_window_budget();
    const std::size_t blocks=window.inputs.size();
    std::size_t generic_streams=0;
    // Physical streams actually submitted to Generic workers, accumulated
    // across every preparation attempt (discarded retries included);
    // windows that submit no Generic report 0 here.
    std::size_t submitted_streams_total=0;
    if (batch_width_ && structure_codec_) {
      auto& structure=*structure_codec_;
      structure.configure_real_residual(window.budget.stage_gain_cap,window.budget.credit);
      structure.configure_budget_route_window(budget_ledger_.limits().direction);
      const std::uint32_t amplitudes=static_cast<std::uint32_t>(block_amplitudes_);
      // 后端只提供候选事实:HIP-free 选择器(window_encoder)决定来源、比价、
      // 剪枝与阶梯,账本只读(accepts 预检 / settle 写回结算一次)。
      // 1) 模板提名(不打包):事实 = 精确报价 + 预览质量矩。
      (void)structure.generate_candidate(window.inputs,ids);
      std::vector<compression::SlotCandidates> slots(blocks);
      bool any_structure_fact=false;
      std::size_t total_pruned=0;
      const auto attach_structure_fact=[&](std::size_t i,
                                           const backend::hip::PlanarEncodeResult& result,
                                           compression::SlotSource source) {
        compression::CandidateFact fact;
        fact.source=source;
        fact.representation=result.meta.representation;
        const std::uint64_t exact_bytes=
            compression::envelope_header_size(result.meta)+result.meta.payload_len;
        fact.predicted.upper_bound_bytes=exact_bytes;
        fact.exact=compression::ExactQuote{exact_bytes};
        fact.preview=compression::moments_of(result.quality.moments);
        slots[i].structure=std::move(fact);
        any_structure_fact=true;
      };
      for (std::size_t i=0;i<blocks;++i) {
        if (const auto fact_result=structure.template_fact(i)) {
          attach_structure_fact(i, *fact_result,
              fact_result->meta.representation==compression::Representation::kZero
                  ? compression::SlotSource::kZero
                  : compression::SlotSource::kTemplate);
        }
      }
      auto plan=compression::preferred_plan(slots,amplitudes);
      // 2) Real 提名只对无模板事实且仍需结果的槽位,随后按选择编码:
      //    首轮保留精确比价(Real 实际字节 vs Generic),不做赢家-only 试验。
      {
        std::vector<char> eligible(blocks,0);
        bool any_eligible=false;
        for (std::size_t i=0;i<blocks;++i) {
          eligible[i]=char(plan.need_generic[i] && !slots[i].structure);
          any_eligible=any_eligible||eligible[i];
        }
        if (any_eligible) {
          const auto nominated=structure.nominate_real(&eligible);
          const auto available=structure.pack_real_candidates(nominated);
          for (std::size_t i=0;i<blocks;++i)
            if (i<available.size() && available[i])
              attach_structure_fact(i, structure.at(i), compression::SlotSource::kReal);
          plan=compression::preferred_plan(slots,amplitudes);
        }
      }
      // 3) Generic 准备:只提交计划标记的槽位(掩码);全窗扫描/统计不变,
      //    未提交槽位以结构预览矩合入 Planar 认证。串行/拆分多流几何
      //    (单块多子流窗口)保持整窗提交(统计等价,赢家仍按计划取包)。
      const auto discard_generic=[&]() {
        if (window.generic_prepared) {
          codecs_.codec()->discard_budget_packet();
          window.generic_prepared=false;
          window.generic_submitted.clear();
          ++structure_stock_stats_.discarded;
        }
      };
      const auto prepare_generic=[&](const std::vector<char>& submit, bool allow_screen) -> bool {
        discard_generic();
        ++structure_stock_stats_.prepared;
        auto budget=window.budget;
        const bool use_mask=block_amplitudes_<= (std::size_t{1}<<21);
        budget.submit_mask.assign(blocks,1);
        budget.external.assign(blocks,compression::unified_window::Moments{});
        if (use_mask) {
          for (std::size_t i=0;i<blocks;++i) {
            if (submit[i]) continue;
            budget.submit_mask[i]=0;
            // Closed contract: every non-submitted slot must carry its
            // provider preview; a missing preview is never a zero default.
            if (!slots[i].structure || !slots[i].structure->preview)
              throw std::logic_error(
                  "compqsim: non-submitted slot has no external preview moments");
            budget.external[i]=*slots[i].structure->preview;
          }
        }
        for (auto& slot : slots) slot.generic.reset();
        std::size_t screen_limit=0;
        if (allow_screen) {
          std::uint64_t structure_bytes=0;
          bool all_structure=blocks>0;
          for (const auto& slot : slots) {
            // Sampling may only skip Generic for template/zero sources:
            // Real keeps exact per-slot comparison (a whole-window total
            // cannot exclude a cheaper Generic replacement for its slot).
            const bool screenable = slot.structure &&
                (slot.structure->source==compression::SlotSource::kTemplate ||
                 slot.structure->source==compression::SlotSource::kZero);
            if (screenable && slot.structure->exact)
              structure_bytes+=slot.structure->exact->bytes;
            else all_structure=false;
          }
          if (all_structure && structure_bytes)
            screen_limit=static_cast<std::size_t>(structure_bytes);
        }
        auto* codec=codecs_.codec();
        if (screen_limit) codec->configure_live_quote_screen(screen_limit);
        // Forward the successor callback at generic first submit instead of
        // deferring it until after the quote readback below.
        generic_streams=codec->prepare_budget_encode_batch(
            window.inputs,budget,&EncodeWindow::forward_after_submit,&window);
        bool screened=false;
        if (screen_limit) {
          screened=codec->live_quote_screen_skipped();
          codec->configure_live_quote_screen(0);
        }
        if (screened) {
          // 采样估计表明 Generic 不可能胜过全部模板:不保留任何备包,
          // 整窗以结构预览认证(失败则在下方落全 Generic,绝不按 Raw 零误差)。
          codec->discard_budget_packet();
          generic_streams=0;
          return true;
        }
        submitted_streams_total+=generic_streams;
        window.generic_prepared=true;
        window.generic_submitted.assign(blocks,1);
        if (use_mask) window.generic_submitted=budget.submit_mask;
        // 一次查询拿全最终 meta/字节/质量矩(实际来源口径),再不重复查询。
        // The exact (bound-0) fallback exits before its scan, leaving
        // outcomes unqueryable; only then materialize scans (the scan the
        // former quote path always performed) and query the missing slots.
        const auto attach_outcome=[&](std::size_t i) -> bool {
          const auto outcome=codec->prepared_outcome(i,true);
          if (!outcome) return false;
          compression::CandidateFact fact;
          fact.source=compression::SlotSource::kPlanar;
          fact.representation=outcome->meta.representation;
          fact.exact=compression::ExactQuote{outcome->wire_bytes};
          fact.predicted.upper_bound_bytes=outcome->wire_bytes;
          if (outcome->quality)
            fact.preview=compression::moments_of(outcome->quality->moments);
          slots[i].generic=std::move(fact);
          return true;
        };
        bool missing_scan=false;
        for (std::size_t i=0;i<blocks;++i) {
          if (!window.generic_submitted[i]) continue;
          if (!attach_outcome(i)) missing_scan=true;
        }
        if (missing_scan) {
          std::vector<std::size_t> prepared_sizes;
          (void)codec->inspect_budget_packet_bytes(window.inputs,prepared_sizes);
          for (std::size_t i=0;i<blocks;++i) {
            if (!window.generic_submitted[i] || slots[i].generic) continue;
            (void)attach_outcome(i);
          }
        }
        return false;
      };
      const auto any_need_generic=[&]() {
        for (char need : plan.need_generic) if (need) return true;
        return false;
      };
      // 4) 明确状态转移(无迭代重试):
      //    a. 全结构方案先以预览整窗认证;通过且每槽来源均为 Template/Zero
      //       (Real 不适用采样,保留精确比价)时才允许采样跳过 Generic,
      //       且采样命中必然认证通过,不再重复采样。认证失败直接无采样
      //       备 Generic。
      //    b. 首选认证(含整窗剪枝与一次有界结构替换修复);仍缺 Generic
      //       替代/修复候选时清除被剪事实、无采样补备一次再复认证。
      //    c. 仍失败落全 Generic(已备齐则复用),再失败 Raw。
      const auto all_structure_sources=[&](bool screenable_only) {
        std::vector<compression::SlotSource> sources;
        sources.reserve(blocks);
        for (const auto& slot : slots) {
          if (!slot.structure) return std::vector<compression::SlotSource>{};
          if (screenable_only &&
              slot.structure->source!=compression::SlotSource::kTemplate &&
              slot.structure->source!=compression::SlotSource::kZero)
            return std::vector<compression::SlotSource>{};
          sources.push_back(slot.structure->source);
        }
        return sources;
      };
      const auto structure_plan=[&](const std::vector<compression::SlotSource>& sources) {
        compression::WindowPlan forced;
        forced.rung=0;
        forced.sources=sources;
        forced.need_generic.assign(blocks,0);
        forced.expected_bytes.assign(blocks,0);
        for (std::size_t i=0;i<blocks;++i)
          if (slots[i].structure->exact)
            forced.expected_bytes[i]=slots[i].structure->exact->bytes;
        forced.preview_aggregate=
            compression::detail::aggregate_sources(slots,sources);
        forced.certified=forced.preview_aggregate.has_value() &&
            budget_ledger_.accepts(*forced.preview_aggregate);
        return forced;
      };
      if (any_need_generic()) {
        const auto screenable=all_structure_sources(true);
        const bool structure_certified=!screenable.empty() &&
            structure_plan(screenable).certified;
        std::vector<char> submit(blocks,0);
        for (std::size_t i=0;i<blocks;++i)
          submit[i]=char(plan.need_generic[i] ||
              (window.generic_prepared && i<window.generic_submitted.size() &&
               window.generic_submitted[i]));
        const bool screened=prepare_generic(submit,structure_certified);
        if (screened) {
          // 进入采样恰以结构方案已认证为前提,聚合未变,必然仍通过。
          plan=structure_plan(screenable);
        } else {
          plan=compression::preferred_plan(slots,amplitudes);
        }
      }
      if (!plan.certified && !any_need_generic()) {
        plan=compression::certify_plan(slots,amplitudes,budget_ledger_);
        total_pruned+=plan.pruned_candidates;
      }
      if (!plan.certified && any_need_generic()) {
        for (const std::size_t pruned : plan.pruned_slots)
          slots[pruned].structure.reset();
        std::vector<char> submit(blocks,0);
        for (std::size_t i=0;i<blocks;++i)
          submit[i]=char(plan.need_generic[i] ||
              (window.generic_prepared && i<window.generic_submitted.size() &&
               window.generic_submitted[i]));
        (void)prepare_generic(submit,false);
        plan=compression::certify_plan(slots,amplitudes,budget_ledger_);
        total_pruned+=plan.pruned_candidates;
      }
      if (!plan.certified) {
        // 5) 全 Generic 阶梯:全部槽位备包后先重试首选/剪枝/修复(修复
        //    需要完整基线预览,已备齐则直接复用不重复编码);仍失败以全
        //    Generic 预览认证,最后落 Raw(零槽位保持 Zero 精确)。
        bool full_ready=window.generic_prepared;
        if (full_ready) {
          for (char submitted : window.generic_submitted)
            full_ready=full_ready&&submitted;
          full_ready=full_ready&&window.generic_submitted.size()==blocks;
        }
        if (!full_ready) {
          const std::vector<char> all_submit(blocks,1);
          (void)prepare_generic(all_submit,false);
        }
        auto repaired=compression::certify_plan(slots,amplitudes,budget_ledger_);
        total_pruned+=repaired.pruned_candidates;
        if (repaired.certified) {
          plan=std::move(repaired);
        } else {
          auto generic=compression::generic_plan(slots,budget_ledger_);
          if (generic.certified) {
            plan=std::move(generic);
          } else {
            plan=compression::raw_plan(slots);
            discard_generic();
          }
        }
      }
      {
        bool any_structure_chosen=false;
        for (const auto source : plan.sources)
          any_structure_chosen = any_structure_chosen ||
              compression::is_structure_source(source) ||
              source==compression::SlotSource::kZero;
        // 结构拒绝计数:存在结构候选但整窗未采用任一结构槽,且候选是被
        // 证明剪枝或在阶梯上被账本拒绝(结构更贵未采用不计)。
        if (any_structure_fact && !any_structure_chosen &&
            (total_pruned>0 || plan.rung>0))
          ++unified_structure_rejected_;
      }
      // 6) 选中模板(含零槽位)按掩码一次打包;Real 已在提名前编码,
      //    只为最终选中的槽位保留结果。无 Generic 提交时同样触发一次
      //    预取回调(幂等守卫防重复),返回时 bank 由调用方核对恢复。
      {
        std::vector<char> mask(blocks,0);
        bool any=false;
        for (std::size_t i=0;i<blocks;++i) {
          mask[i]=char(plan.sources[i]==compression::SlotSource::kTemplate ||
                       plan.sources[i]==compression::SlotSource::kZero);
          any=any||mask[i];
        }
        if (any) structure.pack_templates(mask);
      }
      window.plan=plan;
      window.plan_active=true;
      if (window.generic_prepared) ++structure_stock_stats_.committed;
      window.fire_after_submit();
      // Report only physical Generic streams actually submitted (across
      // retries); windows served entirely by structure report 0.
      return submitted_streams_total;
    }

    return codecs_.codec()->prepare_budget_encode_batch(
        window.inputs,window.budget,&EncodeWindow::forward_after_submit,&window);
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

