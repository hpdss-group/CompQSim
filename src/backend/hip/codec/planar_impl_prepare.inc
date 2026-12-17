// PlanarCodec::Impl 分节片段:构造、归约/精确质量、预备包检查与批量准备。
// 由 planar_codec.hip 在 Impl 类体内包含,不可独立包含。
  compression::Representation codec;
  std::size_t n;
  std::size_t chunk_amplitudes;
  std::uint32_t chunk_count;
  bool multichunk;
  WorkspaceLayout workspace_layout;
  std::size_t native_values;
  const std::size_t batch_width;
  hipStream_t stream;
  int device = 0;
  unsigned blocks;
  std::uint64_t total_bytes = 0, host_bytes = 0;
  DeviceBuffer trial, packets, concat, reduction;
  DeviceBuffer chunk_buffer, chunk_decoded, generic_payload, batch_scratch;
  std::array<PreparedBlock, PlanarCodec::kNativeBatchBlocks> prepared;
  // One entry per submitted 2^16-amplitude subpacket stream of a batched
  // multichunk window (logical-major order); quality is measured per
  // stream and aggregated per logical block before certification.
  struct StreamEntry {
    std::size_t logical = 0;
    std::uint32_t chunk = 0;
    ConstComplexView input{};
    int packet_index = -1;
    std::size_t slot = 0;
    std::size_t length = 0;
    bool packet_invalid = false;
  };
  std::array<StreamEntry, PlanarCodec::kNativeBatchBlocks> streams_{};
  std::size_t stream_count_ = 0;
  std::size_t prepared_count = 0, next_prepared = 0;
  PreparedBlock* current_prepared = nullptr;
  std::unique_ptr<native_codec::BatchCodecF32> scalar;
  NativeProducerFence reload_ready, encode_ready;
  std::array<std::unique_ptr<NativeBatchSlot>, kWorkerSlots> batch_slots;
  PlanarWindowBudget window_budget;
  long double unified_window_budget = 0.;

  bool unified_allows(long double n, long double q, long double error) const {
    namespace uw = compression::unified_window;
    return uw::guarded_proposal_accepts({n,q,error},window_budget.credit,
        window_budget.stage_gain_cap, nullptr, window_budget.bound);
  }
  float credit_safe_half = 0.f;
  Impl(compression::Representation name, std::size_t count, hipStream_t producing_stream,
       WorkspaceLayout working_layout, std::size_t width)
      : codec(name), n(count),
        chunk_amplitudes(std::min(count, std::size_t{1u << 16})),
        chunk_count(compression::native_chunk_count(static_cast<std::uint32_t>(count))),
        multichunk(chunk_count > 1), workspace_layout(working_layout),
        native_values(2 * chunk_amplitudes), batch_width(width), stream(producing_stream),
        blocks(partial_count(chunk_amplitudes)) {
    const auto expected = PlanarCodec::estimate_device_bytes(n, workspace_layout, codec, width);
    checked(hipGetDevice(&device), "get device");
    trial.allocate(std::uint64_t(chunk_amplitudes) * sizeof(float2));
    if (workspace_layout == WorkspaceLayout::kSoA)
      concat.allocate(std::uint64_t(n) * sizeof(float2));
    reduction.allocate(reduction_bytes(blocks));
    const auto requirements = native_memory(native_values);
    const auto capacity = requirements.packet_bytes;
    host_bytes = requirements.host_workspace_bytes;
    packets.allocate(capacity);
    if (capacity)
      scalar = std::make_unique<native_codec::BatchCodecF32>(native_values, 1, stream);
    if (multichunk) {
      // Per-chunk AoS staging and decoded reconstruction scratch.
      chunk_buffer.allocate(std::uint64_t(native_values) * sizeof(float));
      chunk_decoded.allocate(std::uint64_t(native_values) * sizeof(float));
      // A whole-block persisted native payload is strictly smaller than Raw.
      generic_payload.allocate(std::uint64_t(n) * sizeof(float2));
    }
    total_bytes = trial.bytes + concat.bytes + reduction.bytes +
                  packets.bytes +
                  chunk_buffer.bytes + chunk_decoded.bytes + generic_payload.bytes +
                  (scalar ? scalar->memory_requirements().workspace_bytes : 0);
    if (batch_width) {
      checked(hipEventCreateWithFlags(&reload_ready.event, hipEventDisableTiming),
              "allocate native batch producer fence");
      checked(hipEventCreateWithFlags(&encode_ready.event, hipEventDisableTiming),
              "allocate native encode producer fence");
      batch_scratch.allocate(batch_scratch_bytes(blocks));
      total_bytes += batch_scratch.bytes;
      for (auto& slot : batch_slots) {
        slot = std::make_unique<NativeBatchSlot>(native_values,
                                                blocks_per_slot(batch_streams_window(batch_width, chunk_count)));
        total_bytes += slot->device_bytes();
        host_bytes += slot->requirements.host_workspace_bytes;
      }
    }
    if (total_bytes != expected) throw std::runtime_error("compqsim: native workspace estimate mismatch");
  }
  ~Impl() {
    // Context owners keep the construction device selected through destruction.
    static_cast<void>(hipStreamSynchronize(stream));
  }

  void require_device() const {
    int current = -1;
    checked(hipGetDevice(&current), "get current device");
    if (current != device) throw std::logic_error("compqsim: select planar context device");
  }
  Reduction* partial() { return static_cast<Reduction*>(reduction.data); }
  Reduction* reduced() { return partial() + blocks; }
  float* trial_plane() { return static_cast<float*>(trial.data); }
  Reduction read_result() {
    Reduction out{};
    checked(hipMemcpyAsync(&out, reduced(), sizeof(out), hipMemcpyDeviceToHost, stream),
            "read reduction");
    checked(hipStreamSynchronize(stream), "finish reduction");
    return out;
  }
  Reduction finish_reduction() {
    checked(hipGetLastError(), "partial reduction launch");
    hipLaunchKernelGGL(reduce_final, dim3(1), dim3(kThreads), 0, stream,
                       partial(), blocks, reduced());
    checked(hipGetLastError(), "final reduction launch");
    return read_result();
  }
  static BlockQuality unpack_quality(const QualityReduction& measured) {
    BlockQuality q;
    const auto& sums = measured.sums;
    const auto& tail = measured.tail;
    q.projection = {measured.projection[0], measured.projection[1]};
    q.moments = {sums.value[0], sums.value[1], sums.value[2], sums.value[3],
                 sums.value[4], sums.flags[0]};
    if (q.moments.nonfinite) return q;
    q.residual = tail.value[0];
    q.residual_overlap = {tail.value[1], tail.value[2]};
    if (!std::isfinite(q.moments.n) || !std::isfinite(q.moments.o) ||
        !std::isfinite(q.moments.d_re) || !std::isfinite(q.moments.d_im) ||
        !std::isfinite(q.moments.e) || !std::isfinite(q.residual) ||
        !std::isfinite(q.residual_overlap.real()) || !std::isfinite(q.residual_overlap.imag()))
      ++q.moments.nonfinite;
    return q;
  }

  template <WorkspaceLayout InputLayout>
  BlockQuality exact_quality(ConstComplexView input) {
    hipLaunchKernelGGL((exact_moments<InputLayout>), dim3(blocks), dim3(kThreads), 0, stream,
                       input, n, partial());
    auto* device_quality = reinterpret_cast<QualityReduction*>(reduced());
    checked(hipGetLastError(), "moments partial launch");
    hipLaunchKernelGGL(reduce_quality_moments, dim3(1), dim3(kThreads), 0, stream,
                       partial(), blocks, device_quality);
    checked(hipGetLastError(), "moments projection reduction launch");
    // The exact reconstruction has a zero residual and residual overlap.
    QualityReduction measured{};
    checked(hipMemcpyAsync(&measured, device_quality, kExactQualityBytes, hipMemcpyDeviceToHost, stream),
            "read exact quality moments");
    checked(hipStreamSynchronize(stream), "finish exact quality");
    return unpack_quality(measured);
  }

  BlockQuality exact_quality(ConstComplexView input) {
    if (workspace_layout == WorkspaceLayout::kSoA)
      return exact_quality<WorkspaceLayout::kSoA>(input);
    return exact_quality<WorkspaceLayout::kAoS>(input);
  }

  const void* pack_raw(ConstComplexView input, std::size_t count) {
    if (!count || count > n) throw std::invalid_argument("compqsim: Raw pack extent exceeds codec block");
    if (workspace_layout == WorkspaceLayout::kAoS) {
      if (!input.aos) throw std::invalid_argument("compqsim: null AoS Raw pack input");
      return input.aos;
    }
    pack_interleaved(input, workspace_layout, count, static_cast<float2*>(concat.data), stream);
    return concat.data;
  }

  template<std::size_t Width>
  double scan_encode_batch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch) {
    if (inputs.size() > Width)
      throw std::logic_error("compqsim: encode scan exceeds descriptor capacity");
    const auto start = Clock::now();
    EncodeScanViews<Width> views{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto input = inputs[i];
      const bool valid = workspace_layout == WorkspaceLayout::kSoA
          ? input.real && input.imaginary : input.aos != nullptr;
      if (!valid)
        throw std::invalid_argument("compqsim: null batch encode window input");
      views.inputs[i] = input;
    }
    const auto partials = inputs.size() * blocks;
    if ((partials + inputs.size()) * sizeof(Reduction) > scratch.bytes)
      throw std::logic_error("compqsim: encode preflight scratch exceeds batch allocation");
    auto* partial = static_cast<Reduction*>(scratch.data);
    auto* reduced = partial + partials;
    const auto count = static_cast<unsigned>(inputs.size());
    const dim3 scan_grid(blocks, count);
    if (workspace_layout == WorkspaceLayout::kSoA)
      hipLaunchKernelGGL((scan_encode_batch_kernel<Width, WorkspaceLayout::kSoA>), scan_grid,
                         dim3(kThreads), 0, stream, views, n, partial);
    else
      hipLaunchKernelGGL((scan_encode_batch_kernel<Width, WorkspaceLayout::kAoS>), scan_grid,
                         dim3(kThreads), 0, stream, views, n, partial);
    checked(hipGetLastError(), "batch encode scan launch");
    hipLaunchKernelGGL(reduce_batch_rows, dim3(count), dim3(kThreads), 0,
                       stream, partial, blocks, reduced);
    checked(hipGetLastError(), "batch encode scan reduction launch");
    std::array<Reduction, Width> scans{};
    checked(hipMemcpyAsync(scans.data(), reduced, inputs.size() * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read batch encode scans");
    checked(hipStreamSynchronize(stream), "finish batch encode scans");
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      prepared[i].scan = scans[i];
      prepared[i].has_scan = true;
    }
    const double elapsed = elapsed_ms(start);
    for (std::size_t i = 0; i < inputs.size(); ++i)
      prepared[i].scan_ms = elapsed / inputs.size();
    return elapsed;
  }


  template<std::size_t Width>
  struct PreparedHeaderBatch {
    NativePreparedInputs<Width> inputs;
    std::array<PreparedPacketCheck*, Width> checks{};
    std::size_t count = 0;
  };

  template<std::size_t Width>
  void collect_prepared_native_checks(double bound, std::size_t streams,
                                      PreparedHeaderBatch<Width>& batch) {
    auto& inputs = batch.inputs;
    auto& checks = batch.checks;
    auto& count = batch.count;
    std::size_t submitted = 0;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto index = block.packet_index;
      if (index < 0) continue;
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      if (std::size_t(index) >= slot.count)
        throw std::logic_error("compqsim: native prepared index exceeds submitted packet count");
      ++submitted;
      const auto bytes = slot.lengths[index];
      if (!bytes) {
        block.packet_check.invalid_header = true;
        continue;
      }
      if (count >= checks.size() || bytes > slot.requirements.packet_stride)
        throw std::logic_error("compqsim: invalid prepared native validation extent");
      inputs.packets[count] =
          {slot.packet(index), bytes, bound};
      checks[count++] = &block.packet_check;
    }
    if (submitted != streams)
      throw std::logic_error("compqsim: prepared native validation stream count changed");
  }

  template<std::size_t Width>
  void measure_prepared_quality(const PreparedHeaderBatch<Width>& native_headers) {
    const auto started = Clock::now();
    NativeQualityViews<Width> views;
    std::array<PreparedBlock*, Width> measured_blocks{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto index = block.packet_index;
      if (index < 0 || block.packet_check.invalid_header) continue;
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      views.blocks[count] = {block.input, reinterpret_cast<const float2*>(slot.decoded_plane(index))};
      measured_blocks[count++] = &block;
    }
    if (native_headers.count != count)
      throw std::logic_error("compqsim: fused native header and AoS quality candidates differ");
    if (!count) return;

    // The prepared packet and true decoded data are separate allocations. A
    // dedicated scratch block holds all per-block partials and quality rows.
    auto& scratch = batch_scratch;
    const auto partial_count = count * blocks;
    const auto header_bytes = count * sizeof(Reduction);
    const auto required = partial_count * sizeof(Reduction) + 2 * count * sizeof(Reduction) +
        count * sizeof(QualityReduction) + header_bytes;
    if (required > scratch.bytes)
      throw std::logic_error("compqsim: native quality scratch exceeds batch allocation");
    static_assert(alignof(QualityReduction) >= alignof(Reduction));
    auto* partial = static_cast<Reduction*>(scratch.data);
    auto* rows = partial + partial_count;
    auto* quality = reinterpret_cast<QualityReduction*>(rows + count);
    auto* headers = reinterpret_cast<Reduction*>(quality + count);
    hipLaunchKernelGGL((validate_prepared_native<Width>), dim3(1, count), dim3(1),
                       0, stream, native_headers.inputs, native_values, headers);
    checked(hipGetLastError(), "fused prepared native header launch");

    const dim3 per_block(blocks, count);
    if (workspace_layout == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL((moments_native_batch<Width, WorkspaceLayout::kSoA>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
      checked(hipGetLastError(), "native batch quality moments launch");
    } else {
      hipLaunchKernelGGL((moments_native_batch<Width, WorkspaceLayout::kAoS>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial);
      checked(hipGetLastError(), "native batch quality moments launch");
    }
    hipLaunchKernelGGL(reduce_batch_rows, dim3(count), dim3(kThreads), 0,
                       stream, partial, blocks, rows);
    checked(hipGetLastError(), "native batch quality moments reduction launch");
    std::array<Reduction, Width> moment_rows{};
    checked(hipMemcpyAsync(moment_rows.data(), rows, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read native batch quality moments");
    checked(hipStreamSynchronize(stream), "finish native batch quality moments");

    std::array<QualityReduction, Width> projected{};
    for (std::size_t i = 0; i < count; ++i) {
      projected[i].sums = moment_rows[i];
      const auto& sums = moment_rows[i];
      const bool valid = !sums.flags[0] && sums.value[0] > 0.0;
      projected[i].projection[0] = valid ? sums.value[2] / sums.value[0] : 0.0;
      projected[i].projection[1] = valid ? sums.value[3] / sums.value[0] : 0.0;
    }
    if constexpr (Width > 0) {
      checked(hipMemcpyAsync(quality, projected.data(), count * sizeof(QualityReduction),
                             hipMemcpyHostToDevice, stream), "upload native batch quality projections");
      checked(hipGetLastError(), "upload native batch quality projections launch");
    }
    if (workspace_layout == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL((residuals_native_batch<Width, WorkspaceLayout::kSoA>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
      checked(hipGetLastError(), "native batch quality residuals launch");
    } else {
      hipLaunchKernelGGL((residuals_native_batch<Width, WorkspaceLayout::kAoS>),
                         per_block, dim3(kThreads), 0, stream, views, n, partial, quality);
      checked(hipGetLastError(), "native batch quality residuals launch");
    }
    hipLaunchKernelGGL(reduce_batch_rows, dim3(count), dim3(kThreads), 0,
                       stream, partial, blocks, rows);
    checked(hipGetLastError(), "native batch quality residuals reduction launch");
    std::array<Reduction, Width> tail_rows{};
    checked(hipMemcpyAsync(tail_rows.data(), rows, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read native batch quality residuals");
    checked(hipStreamSynchronize(stream), "finish native batch quality residuals");
    std::array<Reduction, Width> measured_headers{};
    checked(hipMemcpyAsync(measured_headers.data(), headers, count * sizeof(Reduction),
                           hipMemcpyDeviceToHost, stream), "read budget preview headers");
    checked(hipStreamSynchronize(stream), "finish budget preview headers");
    for (std::size_t i = 0; i < count; ++i)
      *native_headers.checks[i] = unpack_prepared_check(measured_headers[i]);
    const auto share_ms = elapsed_ms(started) / count;
    for (std::size_t i = 0; i < count; ++i) {
      auto& block = *measured_blocks[i];
      // Device-invalid headers are excluded from the original quality path.
      // Their separate sums here are never consumed by the window certificate.
      if (block.packet_check.invalid_header) continue;
      QualityReduction measured = projected[i];
      measured.tail = tail_rows[i];
      block.quality = measured;
      block.quality_ready = true;
      block.quality_ms = share_ms;
    }
  }

  const float* prepare_pfpl_raw_input(NativeBatchSlot& slot) {
    if (slot.count && slot.requirements.input_stride == chunk_amplitudes * sizeof(float2)) {
      const auto first = reinterpret_cast<std::uintptr_t>(slot.sources[0]);
      bool contiguous = first && !(first & 7u);
      for (std::size_t i = 1; i < slot.count && contiguous; ++i) {
        const auto address = reinterpret_cast<std::uintptr_t>(slot.sources[i]);
        contiguous = address >= first && address - first == i * slot.requirements.input_stride;
      }
      if (contiguous) {
        // Native PFPL reads the input into per-chunk LDS and writes only
        // its own scratch, packet and preview. The current bank stays
        // live through finish_compression, which precedes slot reuse.
        return slot.sources[0];
      }
    }
    for (std::size_t i = 0; i < slot.count; ++i) slot.gather(i);
    return static_cast<const float*>(slot.inputs.data);
  }

  std::size_t prepare_batch_impl(const std::vector<ConstComplexView>& inputs, double bound,
                                 void (*after_submit)(void*), void* user,
                                 const Reduction* density_scans = nullptr) {
    const auto width = batch_width ? batch_width : PlanarCodec::kScanBatchBlocks;
    if (current_prepared || next_prepared != prepared_count || inputs.size() > width)
      throw std::logic_error("compqsim: invalid native encode window");
    prepared_count = inputs.size();
    next_prepared = 0;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      prepared[i] = {};
      prepared[i].input = inputs[i];
      prepared[i].bound = bound;
      if (!window_budget.submit_mask.empty()) {
        // Alignment with inputs was validated at the public entry point.
        prepared[i].external = !window_budget.submit_mask[i];
        if (prepared[i].external)
          prepared[i].external_moments = window_budget.external[i];
      }
      if (density_scans) {
        prepared[i].scan = density_scans[i];
        prepared[i].has_scan = true;
      }
    }
    float eb = 0.0f;
    if (inputs.empty() || !normalize_bound(bound, eb)) return 0;
    if (!batch_width || multichunk)
      throw std::logic_error("compqsim: native preview geometry is not available");

    NativeBatchDrain drain{stream, batch_slots};
    for (auto& slot : batch_slots) slot->count = 0;
    const auto started = Clock::now();
    const auto scan_ms = with_batch_width(inputs.size(), [&](auto shape) {
      if (density_scans) return 0.;
      return scan_encode_batch<decltype(shape)::value>(inputs, batch_scratch);
    });
    const auto per_slot = blocks_per_slot(batch_width);
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      auto& block = prepared[i];
      // Externally provided slots still participated in the scan and in
      // nomination statistics above, but submit no packet to the workers.
      if (block.external) continue;
      auto& slot = *batch_slots[i / per_slot];
      const auto input = block.input;
      if (!block.scan.flags[0] && !block.scan.flags[1] &&
          (block.scan.flags[2] || block.scan.flags[3])) {
        if (workspace_layout == WorkspaceLayout::kSoA) {
          auto* destination = reinterpret_cast<float2*>(
              static_cast<unsigned char*>(slot.inputs.data) +
              slot.count * slot.requirements.input_stride);
          pack_interleaved(input, WorkspaceLayout::kSoA, n, destination, stream);
          block.packet_index = slot.append(reinterpret_cast<const float*>(destination));
        } else {
          block.packet_index = slot.append(reinterpret_cast<const float*>(input.aos));
        }
      }
    }

    checked(hipEventRecord(encode_ready.event, stream), "record native encode producer");
    const bool preview_geometry = native_preview_supported(native_values);
    std::size_t streams = 0;
    for (auto& slot : batch_slots) {
      if (!slot->count) continue;
      streams += slot->count;
      checked(hipStreamWaitEvent(slot->worker.handle, encode_ready.event, 0),
              "order native encode after producer");
      const auto* source = prepare_pfpl_raw_input(*slot);
      auto* reconstruction = preview_geometry
          ? static_cast<float*>(slot->decoded.data) : nullptr;
      // 抖动网格选择显式传入(此前由作用域对象写 thread_local 且恒开,
      // 实际生效条件仍为 preview_geometry 非空)。
      slot->codec.submit_compression(source, slot->packets.data, slot->count, eb, reconstruction,
                                     true);
    }
    double encode_ms = std::max(0.0, elapsed_ms(started) - scan_ms);
    if (streams && after_submit) after_submit(user);
    double decode_ms = 0.0;
    for (std::size_t worker = 0; worker < batch_slots.size(); ++worker) {
      auto& slot = batch_slots[worker];
      if (!slot->count) continue;
      const auto finish = Clock::now();
      slot->codec.finish_compression(slot->lengths.data(), true);
      encode_ms += elapsed_ms(finish);
    }
    if (!preview_geometry) {
      // Partial-chunk packets have no preview; decode their compact
      // packets explicitly for quality (the batched entry point above
      // handles every whole-chunk width).
      for (auto& slot : batch_slots) {
        if (!slot->count) continue;
        for (std::size_t index = 0; index < slot->count; ++index) {
          if (!slot->lengths[index]) continue;
          const auto length = slot->lengths[index];
          slot->codec.submit_decompression(slot->packet(index), &length,
                                           slot->decoded_plane(index), 1, eb);
          slot->codec.finish_decompression();
        }
      }
    }
    if (streams) {
      with_batch_width(prepared_count, [&](auto shape) {
        constexpr auto Width = decltype(shape)::value;
        const auto validate = Clock::now();
        PreparedHeaderBatch<Width> headers;
        collect_prepared_native_checks(double(eb), streams, headers);
        decode_ms += elapsed_ms(validate);
        measure_prepared_quality<Width>(headers);
      });
      for (std::size_t i = 0; i < prepared_count; ++i) {
        auto& block = prepared[i];
        const auto count = block.packet_index >= 0;
        block.encode_ms = encode_ms * count / streams;
        block.decode_ms = decode_ms * count / streams;
      }
    }
    drain.complete = true;
    return streams;
  }



  std::size_t live_quote_screen_limit=0;
  bool live_quote_screen_skipped=false;
  struct RateNomination {
    float half=0.f;
    float safe=0.f;
    bool screened=false;
  };

  // Shared nomination arithmetic for the batched and single-scan paths:
  // stage mass rescaling, unified allowance, target and density, plus the
  // credit-safe bound request. Types and operation order are preserved;
  // callers keep their own normalize_bound gates and downstream steps.
  struct NominationTerms {
    double target = 0.;
    long double density = 0.L;
    double credit_safe_request = 0.;
  };
