// PlanarCodec::Impl 分节片段:多子包/预算批准备、平面解压、预备完成与 Raw 回退。
// 由 planar_codec.hip 在 Impl 类体内包含,不可独立包含。
  std::size_t prepare_multichunk_batch(const std::vector<ConstComplexView>& inputs,
                                       const PlanarWindowBudget& budget,
                                       void (*after_submit)(void*), void* user) {
    if (inputs.size() != 1)
      throw std::logic_error("compqsim: multichunk preparation requires one input");
    if (current_prepared || next_prepared != prepared_count)
      throw std::logic_error("compqsim: unfinished budget-only window");
    window_budget = budget;
    check_budget_output = false;
    budget_actual = {};
    prepared_count = 1;
    next_prepared = 0;
    prepared[0] = {};
    prepared[0].input = inputs[0];
    const auto scan = scan_exact_input(inputs[0]);
    prepared[0].scan = scan;
    prepared[0].has_scan = true;
    if (scan.flags[0] || scan.flags[1]) return 0;
    if (!scan.flags[2] && !scan.flags[3]) return 0;
    if (!(window_budget.direction > 0. && window_budget.direction < 1. &&
          window_budget.norm_lo > 0. && window_budget.norm_lo <= 1. &&
          window_budget.norm_hi >= 1. && std::isfinite(window_budget.norm_hi)))
      return 0;
    const auto plan = nominate_single_scan(scan);
    if (!(plan.half > 0.f)) return 0;
    const auto attempt = [&](float half) -> bool {
      prepared[0].multichunk_native = false;
      prepared[0].quality_ready = false;
      prepared[0].quality = {};
      float eb = 0.f;
      if (!normalize_bound(double(half), eb)) return false;
      const std::uint64_t raw_bytes = std::uint64_t(n) * 8;
      const std::size_t header = compression::native_directory_bytes(
          static_cast<std::uint32_t>(n));
      std::vector<std::uint32_t> offsets(chunk_count);
      std::vector<std::size_t> lengths(chunk_count);
      std::vector<float> bounds(chunk_count, eb);
      double n_sum = 0., o_sum = 0., dre_sum = 0., dim_sum = 0., e_sum = 0.;
      unsigned long long nonfinite = 0;
      std::size_t offset = header;
      for (std::uint32_t c = 0; c < chunk_count; ++c) {
        const auto view = offset_view(inputs[0], std::size_t(c) * chunk_amplitudes);
        const float* source = nullptr;
        if (workspace_layout == WorkspaceLayout::kSoA) {
          pack_interleaved(view, WorkspaceLayout::kSoA, chunk_amplitudes,
                           reinterpret_cast<float2*>(chunk_buffer.data), stream);
          source = reinterpret_cast<const float*>(chunk_buffer.data);
        } else {
          source = reinterpret_cast<const float*>(
              inputs[0].aos + std::size_t(c) * chunk_amplitudes);
        }
        scalar->submit_compression(source, packets.data, 1, eb);
        std::size_t length = 0;
        scalar->finish_compression(&length, true);
        if (!length || length >= chunk_amplitudes * 8 || length > packets.bytes)
          return false;
        if (offset + length + compression::kInterleavedParamsBytes >= raw_bytes ||
            offset + length > generic_payload.bytes)
          return false;
        offsets[c] = static_cast<std::uint32_t>(offset);
        lengths[c] = length;
        checked(hipMemcpyAsync(static_cast<unsigned char*>(generic_payload.data) + offset,
                               packets.data, length, hipMemcpyDeviceToDevice, stream),
                "assemble multichunk native payload");
        scalar->submit_decompression(packets.data, &length,
                                     reinterpret_cast<float*>(chunk_decoded.data), 1, eb);
        scalar->finish_decompression();
        if (workspace_layout == WorkspaceLayout::kSoA)
          hipLaunchKernelGGL((chunk_moments<WorkspaceLayout::kSoA>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, partial());
        else
          hipLaunchKernelGGL((chunk_moments<WorkspaceLayout::kAoS>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, partial());
        checked(hipGetLastError(), "multichunk quality moments launch");
        const auto row = finish_reduction();
        if (!std::isfinite(row.value[0]) || !std::isfinite(row.value[1]) ||
            !std::isfinite(row.value[2]) || !std::isfinite(row.value[3]) ||
            !std::isfinite(row.value[4]))
          return false;
        n_sum += row.value[0]; o_sum += row.value[1];
        dre_sum += row.value[2]; dim_sum += row.value[3]; e_sum += row.value[4];
        nonfinite += row.flags[0];
        offset += length;
      }
      if (nonfinite || !(n_sum > 0.) || !(o_sum > 0.)) return false;
      const double projection_re = dre_sum / n_sum;
      const double projection_im = dim_sum / n_sum;
      QualityReduction qr{};
      qr.sums.value[0] = n_sum; qr.sums.value[1] = o_sum;
      qr.sums.value[2] = dre_sum; qr.sums.value[3] = dim_sum;
      qr.sums.value[4] = e_sum;
      qr.projection[0] = projection_re; qr.projection[1] = projection_im;
      double residual_sum = 0., overlap_re = 0., overlap_im = 0.;
      for (std::uint32_t c = 0; c < chunk_count; ++c) {
        const auto view = offset_view(inputs[0], std::size_t(c) * chunk_amplitudes);
        std::size_t length = lengths[c];
        checked(hipMemcpyAsync(packets.data,
                               static_cast<const unsigned char*>(generic_payload.data) + offsets[c],
                               length, hipMemcpyDeviceToDevice, stream),
                "reload multichunk quality packet");
        scalar->submit_decompression(packets.data, &length,
                                     reinterpret_cast<float*>(chunk_decoded.data), 1, bounds[c]);
        scalar->finish_decompression();
        if (workspace_layout == WorkspaceLayout::kSoA)
          hipLaunchKernelGGL((chunk_residuals<WorkspaceLayout::kSoA>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, qr, partial());
        else
          hipLaunchKernelGGL((chunk_residuals<WorkspaceLayout::kAoS>), dim3(blocks),
                             dim3(kThreads), 0, stream, view,
                             reinterpret_cast<const float2*>(chunk_decoded.data),
                             chunk_amplitudes, qr, partial());
        checked(hipGetLastError(), "multichunk quality residuals launch");
        const auto row = finish_reduction();
        if (!std::isfinite(row.value[0]) || !std::isfinite(row.value[1]) ||
            !std::isfinite(row.value[2]))
          return false;
        residual_sum += row.value[0];
        overlap_re += row.value[1];
        overlap_im += row.value[2];
      }
      qr.tail.value[0] = residual_sum;
      qr.tail.value[1] = overlap_re;
      qr.tail.value[2] = overlap_im;
      prepared[0].quality = qr;
      prepared[0].quality_ready = true;
      prepared[0].multichunk_native = true;
      prepared[0].multichunk_length = static_cast<std::uint32_t>(offset);
      prepared[0].multichunk_bound = eb;
      const auto measured = unpack_quality(qr).moments;
      if (measured.nonfinite || !(measured.n > 0. && measured.o > 0.) ||
          !(measured.e >= 0.))
        return false;
      if (!unified_allows(scan.value[0], measured.o, measured.e)) return false;
      // Publish the directory after the streams are complete.
      std::vector<unsigned char> directory(header, 0);
      const auto write_u32 = [&](std::size_t at, std::uint32_t value) {
        directory[at] = static_cast<unsigned char>(value & 0xff);
        directory[at + 1] = static_cast<unsigned char>((value >> 8) & 0xff);
        directory[at + 2] = static_cast<unsigned char>((value >> 16) & 0xff);
        directory[at + 3] = static_cast<unsigned char>((value >> 24) & 0xff);
      };
      write_u32(0, chunk_count);
      for (std::uint32_t c = 0; c < chunk_count; ++c) {
        const auto base = compression::kNativeChunkCountBytes +
            c * compression::kNativeChunkDirectoryEntryBytes;
        write_u32(base, offsets[c]);
        std::uint32_t bits = 0;
        std::memcpy(&bits, &bounds[c], sizeof(bits));
        write_u32(base + 4, bits);
      }
      checked(hipMemcpyAsync(generic_payload.data, directory.data(), header,
                             hipMemcpyHostToDevice, stream), "upload multichunk directory");
      checked(hipStreamSynchronize(stream), "finish multichunk directory upload");
      check_budget_output = true;
      return true;
    };
    bool done = attempt(plan.half);
    if (!done && plan.safe > 0.f && plan.safe < plan.half)
      done = attempt(plan.safe);
    prepared[0].bound = done ? double(prepared[0].multichunk_bound) : 0.;
    if (!done) {
      prepared[0].multichunk_native = false;
      prepared[0].quality_ready = false;
      return 0;
    }
    if (after_submit) after_submit(user);
    return 1;
  }

  std::size_t prepare_budget_batch(const std::vector<ConstComplexView>& inputs,
                                   const PlanarWindowBudget& budget,
                                   void (*after_submit)(void*), void* user,
                                   const NativeInputStats* screened) {
    if (inputs.empty()) return 0;
    if (multichunk) return prepare_multichunk_batch(inputs, budget, after_submit, user);
    if (current_prepared || next_prepared != prepared_count)
      throw std::logic_error("compqsim: unfinished budget-only window");
    if (screened && (workspace_layout != WorkspaceLayout::kAoS || n != (1u << 16)))
      throw std::logic_error("compqsim: invalid shared input statistics geometry");
    // Keep the same offer through nomination, retries and final writeback.
    window_budget = budget;
    check_budget_output = false;
    budget_actual = {};
    // The callback runs synchronously at submit, restores this bank and
    // launches only independent gates in the other bank. It does not consume
    // the current packet, which may still be rejected by the certificate.
    BudgetHandoff handoff{after_submit, user};
    const auto early_submit = after_submit ? &BudgetHandoff::after_first_submit : nullptr;
    void* submit_user = early_submit ? static_cast<void*>(&handoff) : user;
    std::array<Reduction, PlanarCodec::kNativeBatchBlocks> density_scans;
    const Reduction* known = nullptr;
    const auto exact = [&] {
      next_prepared = prepared_count;
      // The existing prepared path preserves canonical Zero and Raw at a
      // disabled grid. It does not submit compression with a zero step.
      return prepare_batch_impl(inputs, 0., early_submit, submit_user, known);
    };
    if (!batch_width || inputs.size() > batch_width ||
        !(window_budget.direction > 0. && window_budget.direction < 1. &&
          window_budget.norm_lo > 0. && window_budget.norm_lo <= 1. &&
          window_budget.norm_hi >= 1. && std::isfinite(window_budget.norm_hi)))
      return exact();
    credit_safe_half=0.f;
    const auto plan = with_batch_width(inputs.size(), [&](auto shape) {
      return nominate_rate_pitch<decltype(shape)::value>(inputs, batch_scratch, screened);
    });
    if (plan.screened) {
      live_quote_screen_skipped=true;
      return 0;
    }
    // Nomination has already classified every block, even if the grid failed.
    for (std::size_t i = 0; i < inputs.size(); ++i) density_scans[i] = prepared[i].scan;
    known = density_scans.data();
    if (!(plan.half > 0.f)) return exact();
    std::size_t planes = 0;
    float last_half=0.f;
    const auto attempt = [&](float half) -> bool {
      last_half=half;
      planes = prepare_batch_impl(inputs, half, early_submit, submit_user,
                                  known, screened);
      const bool valid = certify_budget_window();
      if (!valid) {
        next_prepared = prepared_count;
        return false;
      }
      check_budget_output = true;
      // after_submit already ran synchronously at first submit (early_submit).
      return true;
    };
    const auto certified_fallback = [&] {
      if (credit_safe_half > 0.f && credit_safe_half < last_half &&
          attempt(credit_safe_half)) return planes;
      return exact();
    };
    if (attempt(plan.half))
      return planes;
    if (plan.safe > 0.f && plan.safe < plan.half) {
      if (attempt(plan.safe)) return planes;
    }
    return certified_fallback();
  }

  const NativeBatchSlot& prepared_slot() const {
    return *batch_slots[(next_prepared - 1) / blocks_per_slot(batch_width)];
  }

  Reduction scan_exact_input(ConstComplexView input) {
    const dim3 grid(blocks), threads(kThreads);
    if (workspace_layout == WorkspaceLayout::kSoA)
      hipLaunchKernelGGL((scan_components<WorkspaceLayout::kSoA>),
                         grid, threads, 0, stream, input, n, partial());
    else
      hipLaunchKernelGGL((scan_components<WorkspaceLayout::kAoS>),
                         grid, threads, 0, stream, input, n, partial());
    return finish_reduction();
  }

  void decompress_plane(std::size_t length, double eb, float* output) {
    if (!length || length > packets.bytes) throw std::invalid_argument("compqsim: native plane exceeds decode workspace");
    hipLaunchKernelGGL(validate_native_packet, dim3(1), dim3(1), 0, stream,
                       static_cast<const unsigned char*>(packets.data), length,
                       native_values, eb, reduced());
    checked(hipGetLastError(), "native packet validation launch");
    if (read_result().flags[0])
      throw std::invalid_argument("compqsim: invalid native plane header or extent");
    auto* aligned = reinterpret_cast<std::uintptr_t>(output) % 8 == 0 ? output : trial_plane();
    scalar->submit_decompression(packets.data, &length, aligned, 1, eb);
    scalar->finish_decompression();
    if (aligned != output)
      checked(hipMemcpyAsync(output, aligned, native_values * sizeof(float),
                             hipMemcpyDeviceToDevice, stream), "copy aligned native plane output");
  }
  PlanarEncodeResult finish_prepared(PreparedBlock& block) {
    const auto input = block.input;
    const bool valid_input = workspace_layout == WorkspaceLayout::kSoA
        ? input.real && input.imaginary : input.aos != nullptr;
    if (!valid_input)
      throw std::invalid_argument("compqsim: invalid prepared codec input");

    PlanarEncodeStats stats;
    auto started = Clock::now();
    const auto scan = block.has_scan ? block.scan : scan_exact_input(input);
    stats.validation_ms += elapsed_ms(started);
    if (scan.flags[2] == 0 && scan.flags[3] == 0) {
      // The scan has checked that every input component is bitwise +0.
      PlanarEncodeResult result;
      result.meta.codec = compression::kCodecZero;
      result.meta.amplitude_count = std::uint32_t(n);
      result.meta.params = compression::ZeroParams{};
      result.stats = stats;
      return result;
    }
    if (multichunk) {
      if (!block.multichunk_native) return raw(input, stats);
      PlanarEncodeResult result;
      result.meta.codec = codec;
      result.meta.amplitude_count = std::uint32_t(n);
      result.meta.payload_len = block.multichunk_length;
      result.meta.params = compression::InterleavedParams{double(block.multichunk_bound)};
      result.device_payload = generic_payload.data;
      result.quality = unpack_quality(block.quality);
      stats.native_compress_calls = 1;
      stats.native_streams = chunk_count;
      stats.prepared_quality = true;
      result.stats = stats;
      compression::validate_block_meta(result.meta);
      return result;
    }

    float eb = 0.0f;
    if (scan.flags[0] || scan.flags[1] || !normalize_bound(block.bound, eb))
      return raw(input, stats);
    const auto index = block.packet_index;
    if (index < 0 || block.invalid_header) {
      return raw(input, stats);
    }

    const auto& slot = prepared_slot();
    const auto length = slot.lengths[index];
    if (!length || length > packets.bytes)
      throw std::runtime_error("compqsim: invalid native batch packet length");
    ++stats.native_compress_calls;
    const bool shorter = length + compression::kInterleavedParamsBytes < n * sizeof(float2);
    if (!block.quality_ready) {
      if (shorter)
        throw std::logic_error("compqsim: prepared native packet is missing its certified preview");
      return raw(input, stats);
    }
    started = Clock::now();
    stats.prepared_quality = true;
    const auto measured = unpack_quality(block.quality);
    stats.validation_ms += elapsed_ms(started);
    if (measured.moments.nonfinite) {
      stats.abs_rejected = true;
      return raw(input, stats);
    }
    if (!shorter) return raw(input, stats);

    PlanarEncodeResult result;
    result.meta.codec = codec;
    result.meta.amplitude_count = std::uint32_t(n);
    result.meta.payload_len = std::uint32_t(length);
    result.meta.params = compression::InterleavedParams{double(eb)};
    result.device_payload = slot.packet(index);
    result.quality = measured;
    stats.native_streams = 1;
    result.stats = stats;
    compression::validate_block_meta(result.meta);
    return result;
  }
  PlanarEncodeResult raw(ConstComplexView input, PlanarEncodeStats stats, bool fallback = true) {
    PlanarEncodeResult result;
    result.meta.amplitude_count = std::uint32_t(n);
    result.meta.payload_len = std::uint32_t(n * sizeof(float2));
    result.device_payload = pack_raw(input, n);
    stats.raw_fallback = fallback;
    stats.native_streams = 0;
    const auto started = Clock::now();
    result.quality = exact_quality(input);
    stats.validation_ms += elapsed_ms(started);
    result.stats = stats;
    return result;
  }
