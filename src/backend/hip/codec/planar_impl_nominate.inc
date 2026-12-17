// PlanarCodec::Impl 分节片段:速率提名与预算窗认证(候选选择与质量判定,运算顺序保持)。
// 由 planar_codec.hip 在 Impl 类体内包含,不可独立包含。
  NominationTerms nomination_terms(long double energy, long double support,
                                   long double count) {
    long double mass = energy;
    if (window_budget.stage_amplitudes && window_budget.stage_energy > 0.) {
      mass = window_budget.stage_energy * count /
             (2.L * window_budget.stage_amplitudes);
    }
    const auto charge_direction = window_budget.affine_slope > 0.L
        ? window_budget.affine_direction : window_budget.direction;
    unified_window_budget = compression::unified_window::allowance(
        charge_direction, energy, window_budget.credit);
    const double target = std::min(std::nextafter(1., 0.),
        double(window_budget.direction * mass / energy));
    const auto density = target * energy / support;
    const auto slope = window_budget.affine_slope > 0.L
        ? window_budget.affine_slope : window_budget.direction;
    const auto ceiling = (unified_window_budget + slope *
        (window_budget.norm_lo - 1.) * energy) / support;
    return {target, density,
            double(std::sqrt(std::max(0.L,
                std::min(density * window_budget.norm_lo, ceiling))))};
  }

  template<std::size_t Width>
  RateNomination nominate_rate_pitch(const std::vector<ConstComplexView>& inputs, DeviceBuffer& scratch) {
    using native_codec::detail::RateInputWindow;
    if (inputs.size() > RateInputWindow::capacity) return {};
    // The scan at unit pitch is only for current-window energy and support.
    // Actual integer-range guards use the eventual selected pitch.
    scan_encode_batch<Width>(inputs, scratch);
    long double energy = 0., support = 0.;
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto& s = prepared[i].scan;
      if (s.flags[0] || s.flags[1]) return {};
      energy += s.value[0];
      support += s.value[1];
    }
    if (!(energy > 0. && support > 0.)) return {};
    const auto terms = nomination_terms(energy, support, 2.L * n * inputs.size());
    const double target = terms.target;
    const auto density = terms.density;
    normalize_bound(terms.credit_safe_request, credit_safe_half);
    // The seed-feasibility check still gates the nomination even though the
    // legacy seed return path below is gone.
    float seed = 0.f;
    if (!normalize_bound(double(std::sqrt(3.L * density)), seed)) return {};
    (void)seed;

    const auto screen_live_quote = [&](RateNomination plan) {
      if (!live_quote_screen_limit || !(plan.half>0.f)) return plan;
      RateInputWindow views{};
      for (std::size_t i = 0; i < inputs.size(); ++i)
        views.blocks[i] = {inputs[i].aos, inputs[i].real, inputs[i].imaginary};
      constexpr auto offset = RateInputWindow::capacity * sizeof(int);
      const auto records = 4 * inputs.size();
      if (scratch.bytes < offset + records * sizeof(unsigned))
        throw std::logic_error("compqsim: insufficient native rate probe scratch");
      auto* topology = static_cast<int*>(scratch.data);
      auto* sampled_bytes = reinterpret_cast<unsigned*>(static_cast<char*>(scratch.data) + offset);
      std::array<unsigned, 4 * Width> measured{};
      native_codec::detail::submit_rate_probe(views, static_cast<unsigned>(inputs.size()),
                                         plan.half, topology, sampled_bytes, stream,
                                         n, workspace_layout == WorkspaceLayout::kAoS);
      checked(hipMemcpyAsync(measured.data(), sampled_bytes, records * sizeof(unsigned),
                             hipMemcpyDeviceToHost, stream), "read rate probe bytes");
      checked(hipStreamSynchronize(stream), "finish native window rate probe");

      long double estimated=0., variance=0.;
      for (std::size_t i=0; i<inputs.size(); ++i) {
        long double sum=0., squares=0.;
        for (unsigned j=0; j<4; ++j) {
          const long double bytes=measured[4*i+j];
          sum+=bytes;
          squares+=bytes*bytes;
        }
        // Four stratified chunks sample the block's 4096-scalar chunks;
        // each sample represents num_chunks/4 chunks (8 at 2^16). Keep the
        // raw cap and count only the common outer envelope in the
        // estimated lower side.
        const long double chunks_per_sample =
            std::max(1.L, static_cast<long double>(2 * n / 4096) / 4.L);
        estimated+=std::min(chunks_per_sample*sum,static_cast<long double>(n*sizeof(float2)));
        variance+=(4.L/3.L)*std::max(0.L,squares-sum*sum/4.L);
      }
      const auto lower=estimated+compression::kEnvelopePrefixSize*inputs.size()
          -16.L*std::sqrt(variance);
      plan.screened=lower>live_quote_screen_limit;
      return plan;
    };

    const long double q_lower = window_budget.norm_lo;
    const long double nominal_cap = target * energy * q_lower;
    const long double error_cap = std::min(nominal_cap, unified_window_budget);
    // Ideal continuous dither. For half-step h, sum(e_i^2) has mean
    // K*h^2/3 and variance 4*K*h^4/45. The nomination includes the
    // one-sided 5% second-moment allowance. The packet still has to pass
    // both actual quality checks, including the FP32 reconstruction.
    const long double second_moment = support/3.L + std::sqrt(19.L*4.L*support/45.L);
    float half = 0.f, safe = 0.f;
    normalize_bound(double(std::sqrt(nominal_cap/support)), safe);
    if (!(error_cap > 0.L) ||
        !normalize_bound(double(std::sqrt(error_cap/second_moment)), half)) return {};
    // A structure challenger can still be screened at the nominated
    // pitch, using the ordinary rate estimate as a heuristic only.
    return screen_live_quote({half, safe});
  }

  bool certify_budget_window() {
    long double n_total = 0., q_total = 0., error = 0.;
    bool coded = false;
    for (std::size_t i = 0; i < prepared_count; ++i) {
      auto& block = prepared[i];
      const auto input_energy = block.scan.value[0];
      if (!std::isfinite(input_energy) || block.scan.flags[0] || block.scan.flags[1]) return false;
      n_total += input_energy;
      if (block.external) {
        // Externally provided (lossy template/Real or exact Zero) slot:
        // merge its actual preview moments in place of the scan energy;
        // never count an unsubmitted lossy slot as zero-error.
        if (!block.external_moments.valid) return false;
        n_total += block.external_moments.n - input_energy;
        q_total += block.external_moments.q;
        error += block.external_moments.error;
        continue;
      }
      if (multichunk) {
        if (!block.multichunk_native) {
          q_total += input_energy;
          continue;
        }
        if (!block.quality_ready ||
            std::uint64_t(block.multichunk_length) + compression::kInterleavedParamsBytes >=
                std::uint64_t(n) * 8)
          return false;
        const auto measured = unpack_quality(block.quality).moments;
        if (measured.nonfinite || !(measured.e >= 0. && measured.o >= 0.)) return false;
        coded = true;
        q_total += measured.o;
        error += measured.e;
        continue;
      }
      const auto index = block.packet_index;
      const auto& slot = *batch_slots[i / blocks_per_slot(batch_width)];
      if (index < 0 || slot.lengths[index] + compression::kInterleavedParamsBytes >= n * sizeof(float2)) {
        q_total += input_energy;
        continue;
      }
      if (!block.quality_ready || block.packet_check.invalid_header) return false;
      const auto measured = unpack_quality(block.quality).moments;
      if (measured.nonfinite || !(measured.e >= 0. && measured.o >= 0.)) return false;
      coded = true;
      q_total += measured.o;
      error += measured.e;
    }
    if (!coded || !(n_total > 0. && q_total > 0.)) return false;
    return unified_allows(n_total,q_total,error);
  }


  struct BudgetHandoff {
    void (*callback)(void*);
    void* user;

    static void after_first_submit(void* opaque) {
      auto& handoff = *static_cast<BudgetHandoff*>(opaque);
      const auto callback = handoff.callback;
      if (!callback) return;
      handoff.callback = nullptr;
      callback(handoff.user);
    }
  };

  compression::unified_window::Moments budget_actual;
  bool check_budget_output = false;
  RateNomination nominate_single_scan(const Reduction& scan) {
    if (scan.flags[0] || scan.flags[1]) return {};
    const long double energy = scan.value[0];
    const long double support = scan.value[1];
    if (!(energy > 0. && support > 0.)) return {};
    const auto terms = nomination_terms(energy, support, 2.L * n);
    const double target = terms.target;
    normalize_bound(terms.credit_safe_request, credit_safe_half);
    const long double nominal_cap = target * energy * window_budget.norm_lo;
    const long double error_cap = std::min(nominal_cap, unified_window_budget);
    const long double second_moment = support / 3.L + std::sqrt(19.L * 4.L * support / 45.L);
    float half = 0.f, safe = 0.f;
    normalize_bound(double(std::sqrt(nominal_cap / support)), safe);
    if (!(error_cap > 0.L) ||
        !normalize_bound(double(std::sqrt(error_cap / second_moment)), half))
      return {};
    return {half, safe, false};
  }

  // Packs one whole block as a directory + concatenated 2^16-amplitude native
  // streams. The runtime reaches this path with one input at a time because
  // multichunk blocks are not batched.
