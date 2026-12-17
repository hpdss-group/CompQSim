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

Initial pattern_initial(pattern::Moments m) {
  // The direct residual is zero only when the FP32 reconstruction equals the
  // input. Use one energy for the identity moments so independent reductions
  // cannot introduce a spurious projection correction.
  if (m.e == 0. && m.n > 0. && m.q > 0. && std::isfinite(m.n) && std::isfinite(m.q) &&
      std::isfinite(m.mr) && std::isfinite(m.mi))
    return {m.n, {m.n,m.n,0.,0.}, 0, 0u};
  return {m.n, {m.q,m.mr,m.mi,m.e}, 0, 0u};
}


// Per-block template nomination: propose() below decides each block
// independently (constant/sparse need the rejection-screen viable flag,
// phase fits use their own quality check), so one block without a
// candidate never revokes another block's.

struct TemplateEngine {
  TemplateEngine(std::size_t count, hipStream_t stream,
                 std::vector<compression::TemplateHintRecipe> template_hints,
                 unsigned amplitudes, WorkspaceLayout layout)
      : queue(stream), logical(std::move(template_hints)), amplitudes_(amplitudes),
        block_qubits_(pattern_wire::bits_of(amplitudes)),
        pattern_stride_(unsigned(pattern_wire::phase_packet_bytes(2, amplitudes))),
        layout_(layout), simple(count), phase(count),
        recipes(count), needed(count),
        decisions(count), reload_items(count), packets(count*pattern_stride_),
        faults(1), h_simple(count), h_phase(count), h_recipes(count), h_needed(count), h_decisions(count), h_used(count),
        h_candidate(count), h_reload(count) {}

  hipStream_t queue;
  const unsigned amplitudes_;
  const unsigned block_qubits_;
  const unsigned pattern_stride_;
  const WorkspaceLayout layout_;
  std::vector<compression::TemplateHintRecipe> logical;
  std::size_t stage = 0;
  pinned::Device<pattern::BlockProposals> simple;
  pinned::Device<pattern::PhaseCandidate> phase;
  pinned::Device<pattern::Recipe> recipes;
  pinned::Device<unsigned> needed;
  pinned::Device<pattern::Selection> decisions;
  pinned::Device<pattern::ReloadItem> reload_items;
  pinned::Device<byte> packets;
  pinned::Device<unsigned> faults;
  std::vector<pattern::BlockProposals> h_simple;
  std::vector<pattern::PhaseCandidate> h_phase;
  std::vector<pattern::Recipe> h_recipes;
  std::vector<unsigned> h_needed;
  std::vector<pattern::Selection> h_decisions;
  std::vector<pattern::Moments> h_used;
  std::vector<char> h_candidate;
  std::size_t candidate_blocks_ = 0;
  std::vector<pattern::ReloadItem> h_reload;

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes) {
    const auto stride = unsigned(pattern_wire::phase_packet_bytes(2, amplitudes));
    return count*(sizeof(pattern::BlockProposals) + sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) + sizeof(unsigned) +
        sizeof(pattern::Selection) + sizeof(pattern::ReloadItem) + stride) + sizeof(unsigned);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(TemplateEngine) + count*(sizeof(pattern::BlockProposals) + sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) +
        sizeof(unsigned) + sizeof(pattern::Selection) + sizeof(pattern::Moments) +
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
  std::optional<std::uint64_t> propose(const float2* source, unsigned blocks,
                                       [[maybe_unused]] NativeStructureCodec::Offer offer, const BlockId* ids,
                                       const std::vector<pattern::ScreenEnergy>* rows) {
    // Screen verdicts trim device work: viable==2 (exact zero) skips the
    // scan entirely, viable==0 skips the residual second pass (phase
    // fits are unaffected). The flags buffer is reused for the phase
    // needed-mask below, on the same queue.
    for (unsigned i = 0; i < blocks; ++i)
      h_needed[i] = !rows ? 1u : (*rows)[i].norm == 0. ? 2u : ((*rows)[i].viable ? 1u : 0u);
    // No slot may pass Constant/Sparse (every row is exact-zero or
    // screen-rejected): skip the proposal kernel and its readback
    // entirely. The screen proof already bounds what the host loop below
    // could select from a real scan, and Phase fits (own exact quality
    // check, device kernel over the source) never read h_simple beyond
    // valid/nonzero/input_energy, synthesized here from the screen rows.
    // Non-finite inputs are viable by the screen's guards, so they keep
    // the real scan (which marks them invalid).
    const bool any_scan = !rows || rows->size() != blocks ||
        std::any_of(h_needed.begin(), h_needed.begin() + blocks,
                    [](unsigned need) { return need == 1u; });
    if (any_scan) {
      put(needed.data, h_needed.data(), blocks);
      pattern::launch_sparse_constant(source, blocks, simple.data, queue, amplitudes_, needed.data);
      pinned::check(hipGetLastError());
      get(h_simple.data(),simple.data,blocks);
      wait();
    } else {
      for (unsigned i = 0; i < blocks; ++i) {
        h_simple[i] = {};
        h_simple[i].valid = 1;
        h_simple[i].nonzero = (*rows)[i].norm > 0. ? 1u : 0u;
        h_simple[i].sparse.input_energy = (*rows)[i].norm;
      }
    }
    // Exact structural admission (Scheme B): a template candidate is
    // admissible only when its reconstruction is bit-for-bit the input
    // numerically (per-component FP32 equality, -0 == +0), witnessed by
    // a zero FP64 residual sum. The offer direction no longer admits
    // approximate templates; quality certification happens at window
    // level for the lossy transports only.
    const auto local_ok = [](pattern::Moments m) {
      return m.n > 0. && std::isfinite(m.n) && std::isfinite(m.q) && std::isfinite(m.mr) &&
          std::isfinite(m.mi) && std::isfinite(m.e) && m.e == 0.;
    };
    bool fit_more = false;
    candidate_blocks_ = 0;
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& proposals = h_simple[i];
      auto& selection = h_decisions[i];
      selection = {};
      auto& selected = h_used[i];
      selected = pattern::sparse_prefix(proposals.sparse,0);
      h_needed[i] = 0;
      h_candidate[i] = 0;
      if (!proposals.valid) continue;
      if (proposals.nonzero == 0) {
        // Exact-zero block: the Zero packet (size 0) is its candidate.
        h_candidate[i] = 1;
        selected = {};
        continue;
      }
      if (selected.n == 0.) continue;
      // The rejection screen bounds constant/sparse proposals per block;
      // phase fits below use their own exact quality check and run
      // regardless of the screen verdict.
      const bool viable = !rows || (*rows)[i].viable;
      if (viable && proposals.constant_exact && local_ok(proposals.constant.moments)) {
        selection.kind = pattern_wire::Kind::Constant;
        selection.size = pattern_wire::kConstantPacketBytes;
        selection.constant = {proposals.constant.centroid.x,proposals.constant.centroid.y};
        selected = proposals.constant.moments;
        h_candidate[i] = 1;
        continue;
      }
      // Exact sparse: the collected anchors must be the complete
      // nonzero set (count not truncated by the energy ranking), which
      // the zero-residual check then witnesses.
      for (unsigned k = viable && proposals.nonzero <= pattern::kMaxSparse ? 1u
                                                                           : proposals.sparse.count + 1u;
           k <= proposals.sparse.count; ++k) {
        const auto sparse = pattern::sparse_prefix(proposals.sparse,k);
        if (!local_ok(sparse)) continue;
        selection.kind = pattern_wire::Kind::Sparse;
        selection.size = unsigned(pattern_wire::sparse_packet_bytes(k));
        selection.count = k;
        for (unsigned j = 0; j < k; ++j) {
          const auto anchor = proposals.sparse.anchors[j];
          selection.sparse[j] = {anchor.index,{anchor.value.x,anchor.value.y}};
        }
        std::sort(selection.sparse,selection.sparse+k,
                  [](auto a, auto b) { return a.index < b.index; });
        selected = sparse;
        h_candidate[i] = 1;
        break;
      }
      if (selection.size) continue;
      h_recipes[i] = ids && stage < logical.size() ? specialize(logical[stage],ids[i],block_qubits_) : pattern::Recipe{};
      if (h_recipes[i].count) {
        h_needed[i] = 1;
        fit_more = true;
      }
    }
    if (fit_more) {
      put(needed.data,h_needed.data(),blocks);
      put(recipes.data,h_recipes.data(),blocks);
      hipLaunchKernelGGL(pattern::device::fit,dim3(blocks),dim3(pattern::device::kThreads),0,queue,
                         source,recipes.data,needed.data,phase.data,amplitudes_);
      pinned::check(hipGetLastError());
      get(h_phase.data(),phase.data,blocks);
      wait();
      for (unsigned i = 0; i < blocks; ++i) {
        if (!h_needed[i]) continue;
        const auto& candidate = h_phase[i];
        if (!candidate.exact || !local_ok(candidate.quality)) continue;
        auto& selection = h_decisions[i];
        selection.kind = pattern_wire::Kind::Phase;
        selection.size = unsigned(pattern_wire::phase_packet_bytes(candidate.shape.count, amplitudes_));
        selection.phase = candidate.shape;
        h_used[i] = candidate.quality;
        h_candidate[i] = 1;
      }
    }
    // Per-block candidates only: blocks without a candidate fall back to
    // Real/Generic in the caller, and the unified ledger re-certifies the
    // combined window moments there. (Previously one block without a
    // template revoked the whole window's candidates, and this aggregate
    // accepts() check duplicated that revocation.)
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
    out.quality = quality(pattern_initial(h_used[i]));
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
