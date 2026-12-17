namespace pattern_wire = compq_template::wire;

bool odd_parity(std::uint64_t value) {
  value ^= value >> 32;
  value ^= value >> 16;
  value ^= value >> 8;
  value ^= value >> 4;
  return ((0x6996u >> (value & 15u)) & 1u) != 0;
}

pattern::Recipe specialize(const compression::TemplateHintRecipe& recipe, BlockId id,
                           unsigned block_qubits) {
  if (recipe.qubits < block_qubits ||
      (recipe.qubits > block_qubits && (id >> (recipe.qubits - block_qubits)) != 0))
    throw std::invalid_argument("compqsim: logical template hint block id exceeds its qubit space");
  const std::uint64_t high = std::uint64_t(id) << block_qubits;
  const std::uint64_t local_mask = (std::uint64_t{1} << block_qubits) - 1;
  pattern::Recipe local{};
  for (const auto& term : recipe.terms) {
    if ((high & term.support_mask) != (term.support_value & ~local_mask)) continue;
    auto& t = local.terms[local.count++];
    t.support_mask = static_cast<unsigned>(term.support_mask & local_mask);
    t.support_value = static_cast<unsigned>(term.support_value & local_mask);
    double turns[32]{};
    for (const auto& phase : term.phases) {
      // Same free-bit rule as hint parsing at this block width. Taking
      // only the lowest free bit would silently drop the other varying
      // bits of a nonseparable phase, so reject it the same way parsing
      // does (recipes reaching here bypassed the parser or changed width).
      const auto vary = compression::template_phase_vary_mask(
          phase.mask, term.support_mask, block_qubits);
      if (!vary) continue;
      if ((vary & (vary - 1)) != 0)
        throw std::invalid_argument(
            "compqsim: nonseparable phase in logical template hint");
      const unsigned bit = static_cast<unsigned>(__builtin_ctzll(vary));
      turns[bit] += odd_parity((high | t.support_value) & phase.mask) ? -phase.turn : phase.turn;
    }
    constexpr double tau = 6.283185307179586476925286766559;
    for (unsigned bit = 0; bit < block_qubits; ++bit) {
      const double turn = std::remainder(turns[bit],1.);
      if (turn == 0.) continue;
      t.rot_mask |= 1u << bit;
      t.factors[bit] = {float(std::cos(tau*turn)),float(std::sin(tau*turn))};
    }
  }
  return local;
}

// Per-block exact template nomination lives in TemplateEngine::propose
// below (shared-scan features in, exact candidates out).

struct TemplateEngine {
  TemplateEngine(std::size_t count, hipStream_t stream,
                 std::vector<compression::TemplateHintRecipe> template_hints,
                 unsigned amplitudes, WorkspaceLayout layout)
      : queue(stream), logical(std::move(template_hints)), amplitudes_(amplitudes),
        block_qubits_(pattern_wire::bits_of(amplitudes)),
        pattern_stride_(unsigned(pattern_wire::phase_packet_bytes(2, amplitudes))),
        layout_(layout), phase(count),
        recipes(count), needed(count),
        decisions(count), reload_items(count), packets(count*pattern_stride_),
        faults(1), h_phase(count), h_recipes(count), h_needed(count), h_decisions(count),
        h_candidate(count), h_reload(count) {}

  hipStream_t queue;
  const unsigned amplitudes_;
  const unsigned block_qubits_;
  const unsigned pattern_stride_;
  const WorkspaceLayout layout_;
  std::vector<compression::TemplateHintRecipe> logical;
  std::size_t stage = 0;
  pinned::Device<pattern::PhaseCandidate> phase;
  pinned::Device<pattern::Recipe> recipes;
  pinned::Device<unsigned> needed;
  pinned::Device<pattern::Selection> decisions;
  pinned::Device<pattern::ReloadItem> reload_items;
  pinned::Device<byte> packets;
  pinned::Device<unsigned> faults;
  std::vector<pattern::PhaseCandidate> h_phase;
  std::vector<pattern::Recipe> h_recipes;
  std::vector<unsigned> h_needed;
  std::vector<pattern::Selection> h_decisions;
  std::vector<double> h_norm_;
  std::vector<char> h_candidate;
  const float2* current_source_ = nullptr;
  std::size_t candidate_blocks_ = 0;
  std::vector<pattern::ReloadItem> h_reload;

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes) {
    const auto stride = unsigned(pattern_wire::phase_packet_bytes(2, amplitudes));
    return count*(sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) + sizeof(unsigned) +
        sizeof(pattern::Selection) + sizeof(pattern::ReloadItem) + stride) + sizeof(unsigned);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(TemplateEngine) + count*(sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) +
        sizeof(unsigned) + sizeof(pattern::Selection) + sizeof(double) +
        sizeof(char) + sizeof(pattern::ReloadItem));
  }

  template<class T>
  void put(T* dst, const T* src, std::size_t n) {
    pinned::check(hipMemcpyAsync(dst,src,n*sizeof(T),hipMemcpyHostToDevice,queue));
  }

  template<class T>
  void get(T* dst, const T* src, std::size_t n) {
    pinned::check(hipMemcpyAsync(dst,src,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }

  void wait() { pinned::check(hipStreamSynchronize(queue)); }

  // 只选不打包:返回结构字节(无结果时 nullopt)。报价与比价由上层在
  // 本函数与 pack() 之间完成,引擎不再回调上层。
  // Per-block exact template nomination from the shared scan features:
  // Zero / Constant (first amplitude) / Sparse (complete nonzero set)
  // are decided on the host from BlockFeatures alone; Phase fits run
  // only for blocks with no exact candidate and are admitted only on
  // the device-side exact reconstruction check. One block without a
  // candidate never revokes another block's.
  std::optional<std::uint64_t> propose(const float2* source, unsigned blocks,
                                       const BlockId* ids,
                                       const std::vector<pattern::BlockFeatures>* rows) {
    current_source_ = source;
    h_candidate.assign(blocks, 0);
    h_norm_.assign(blocks, 0.);
    bool fit_more = false;
    candidate_blocks_ = 0;
    const bool have_rows = rows && rows->size() == blocks;
    for (unsigned i = 0; i < blocks; ++i) {
      auto& selection = h_decisions[i];
      selection = {};
      h_needed[i] = 0;
      if (!have_rows) continue;
      const auto& f = (*rows)[i];
      if (!f.finite) continue;
      h_norm_[i] = f.norm;
      if (f.nonzero_amplitudes == 0) {
        // Exact-zero block: the Zero packet (size 0) is its candidate.
        h_candidate[i] = 1;
        continue;
      }
      if (f.is_constant) {
        selection.kind = pattern_wire::Kind::Constant;
        selection.size = unsigned(pattern_wire::kConstantPacketBytes);
        selection.constant = {f.first_real, f.first_imag};
        h_candidate[i] = 1;
        continue;
      }
      if (f.nonzero_amplitudes <= pattern_wire::kMaxSparseEntries) {
        // Entries are collected at pack time for winning slots only;
        // the scan's complete nonzero count is the exactness proof.
        selection.kind = pattern_wire::Kind::Sparse;
        selection.size = unsigned(pattern_wire::sparse_packet_bytes(f.nonzero_amplitudes));
        selection.count = f.nonzero_amplitudes;
        h_candidate[i] = 1;
        continue;
      }
      h_recipes[i] = ids && stage < logical.size() ? specialize(logical[stage], ids[i], block_qubits_)
                                                   : pattern::Recipe{};
      if (h_recipes[i].count) {
        h_needed[i] = 1;
        fit_more = true;
      }
    }
    if (fit_more) {
      put(needed.data, h_needed.data(), blocks);
      put(recipes.data, h_recipes.data(), blocks);
      hipLaunchKernelGGL(pattern::device::fit, dim3(blocks), dim3(pattern::device::kThreads), 0, queue,
                         source, recipes.data, needed.data, phase.data, amplitudes_);
      pinned::check(hipGetLastError());
      get(h_phase.data(), phase.data, blocks);
      wait();
      for (unsigned i = 0; i < blocks; ++i) {
        if (!h_needed[i]) continue;
        const auto& candidate = h_phase[i];
        if (!candidate.exact) continue;
        auto& selection = h_decisions[i];
        selection.kind = pattern_wire::Kind::Phase;
        selection.size = unsigned(pattern_wire::phase_packet_bytes(candidate.shape.count, amplitudes_));
        selection.phase = candidate.shape;
        h_candidate[i] = 1;
      }
    }
    // Per-block candidates only: blocks without a candidate fall back to
    // Real/Generic in the caller, and the unified ledger re-certifies the
    // combined window moments there.
    std::uint64_t structure = 0;
    for (unsigned i = 0; i < blocks; ++i) {
      if (!h_candidate[i]) continue;
      ++candidate_blocks_;
      structure += compression::kEnvelopePrefixSize + h_decisions[i].size;
    }
    if (!candidate_blocks_) return std::nullopt;
    return structure;
  }

  bool candidate(unsigned i) const { return h_candidate[i] != 0; }
  std::uint64_t candidate_bytes(unsigned i) const {
    return h_candidate[i] ? compression::kEnvelopePrefixSize + h_decisions[i].size : 0;
  }
  std::size_t candidate_blocks() const { return candidate_blocks_; }

  // Unpacked candidate result for one slot: exact meta (envelope-inclusive
  // size = kEnvelopePrefixSize + payload_len) and preview quality moments,
  // identical to what pack() publishes for the slot. Zero candidates carry
  // payload_len 0. Callers select first (template_fact), pack after.
  PlanarEncodeResult preview(unsigned i) const {
    PlanarEncodeResult out;
    const auto& selected = h_decisions[i];
    out.meta.amplitude_count = amplitudes_;
    if (selected.size) {
      out.meta.representation = compqsim::compression::Representation::kStructural;
      out.meta.params = compression::StructuralParams{};
      out.meta.payload_len = selected.size;
    } else {
      out.meta.representation = compqsim::compression::Representation::kZero;
      out.meta.params = compression::ZeroParams{};
    }
    // Exact candidates reconstruct the input, so the preview is the
    // identity moment on the scanned input energy.
    const double nn = i < h_norm_.size() ? h_norm_[i] : 0.;
    out.quality = quality(Initial{nn, {nn, nn, 0., 0.}, 0, 0u});
    out.stats.prepared_quality = true;
    return out;
  }

  // Pack only masked-in candidate slots (selection already decided by the
  // caller): unselected slots keep their (possibly Real) results untouched
  // and the device kernel sees size-0 decisions for them. A mask selecting
  // only Zero candidates launches no kernel at all.
  void pack(unsigned blocks, std::vector<PlanarEncodeResult>& results,
            const std::vector<char>& mask) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<pattern::Selection> masked(h_decisions.begin(), h_decisions.begin() + blocks);
    bool any_payload = false;
    for (unsigned i = 0; i < blocks && i < mask.size(); ++i) {
      if (!mask[i]) masked[i] = {};
      else any_payload = any_payload || masked[i].size != 0;
    }
    unsigned first_selected = blocks;
    for (unsigned i = 0; i < blocks && i < mask.size(); ++i)
      if (mask[i]) { first_selected = i; break; }
    if (any_payload) {
      put(decisions.data,masked.data(),blocks);
      pinned::check(hipMemsetAsync(faults.data,0,sizeof(unsigned),queue));
      bool any_sparse = false;
      for (unsigned i = 0; i < blocks && i < mask.size(); ++i)
        any_sparse = any_sparse || (mask[i] && masked[i].kind == pattern_wire::Kind::Sparse);
      if (any_sparse) {
        if (!current_source_)
          throw std::logic_error("compqsim: sparse pack without a scanned source");
        hipLaunchKernelGGL(pattern::device::collect_sparse,dim3(blocks),dim3(128),0,queue,
                           current_source_,decisions.data,amplitudes_,faults.data);
        pinned::check(hipGetLastError());
      }
      hipLaunchKernelGGL(pattern::device::pack,dim3((blocks+31u)/32u),dim3(32),0,queue,
                        decisions.data,blocks,packets.data,pattern_stride_,faults.data,amplitudes_);
      pinned::check(hipGetLastError());
      unsigned failures = 0;
      get(&failures,faults.data,1);
      wait();
      if (failures) throw std::runtime_error("compqsim: template byte quote disagrees with encoded packet");
    }
    for (unsigned i = 0; i < blocks && i < mask.size(); ++i) {
      if (!mask[i]) continue;
      auto out = preview(i);
      if (h_decisions[i].size) {
        out.device_payload = packets.data + std::size_t(i)*pattern_stride_;
        out.stats.native_compress_calls = 1;
        out.stats.native_streams = 1;
      }
      results[i] = out;
    }
    if (first_selected < blocks)
      results[first_selected].stats.compress_ms =
          std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }

  void decode(const NativeDecodeItem* items, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      const bool valid_output = layout_ == WorkspaceLayout::kAoS
          ? items[i].output.aos != nullptr
          : items[i].output.real && items[i].output.imaginary;
      if (items[i].meta->representation != compqsim::compression::Representation::kStructural || !valid_output ||
          items[i].meta->amplitude_count != amplitudes_)
        throw std::invalid_argument("compqsim: invalid template reload batch");
      h_reload[i] = {static_cast<const byte*>(items[i].device_payload),items[i].meta->payload_len,items[i].output};
    }
    put(reload_items.data,h_reload.data(),count);
    pinned::check(hipMemsetAsync(faults.data,0,sizeof(unsigned),queue));
    const dim3 threads(pattern::device::kThreads);
    const auto launch = [&](auto tiles) {
      constexpr unsigned tiles_value = decltype(tiles)::value;
      if (layout_ == WorkspaceLayout::kAoS) {
        hipLaunchKernelGGL((pattern::device::reload<tiles_value, WorkspaceLayout::kAoS>),
                           dim3(unsigned(count), tiles_value), threads, 0, queue,
                           reload_items.data, faults.data, amplitudes_);
      } else {
        hipLaunchKernelGGL((pattern::device::reload<tiles_value, WorkspaceLayout::kSoA>),
                           dim3(unsigned(count), tiles_value), threads, 0, queue,
                           reload_items.data, faults.data, amplitudes_);
      }
    };
    if (count <= 16) launch(std::integral_constant<unsigned, 16>{});
    else launch(std::integral_constant<unsigned, 8>{});
    pinned::check(hipGetLastError());
    unsigned failed = 0;
    get(&failed,faults.data,1);
    wait();
    if (failed) throw std::runtime_error("compqsim: invalid template packet during normal reload");
  }

};
