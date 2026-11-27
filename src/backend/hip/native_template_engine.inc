namespace pattern = compq_template;
namespace pattern_wire = compq_template::wire;
constexpr auto pattern_stride = unsigned(pattern_wire::phase_packet_bytes(2));

std::vector<pattern::Recipe> read_pattern_hints() {
  const char* path = std::getenv("COMPQSIM_TEMPLATE_HINTS");
  if (!path || enabled("COMPQSIM_TEMPLATE_EXTENDED")) return {};
  std::ifstream file(path);
  if (!file) throw std::runtime_error("compqsim: unable to open template hints");
  std::vector<pattern::Recipe> recipes;
  unsigned stage, cut, qubits, count;
  while (file >> stage >> cut >> qubits >> count) {
    if (stage != recipes.size() + 1 || qubits != 28 || count > 2 || !cut)
      throw std::invalid_argument("compqsim: invalid template hint row");
    pattern::Recipe recipe{};
    recipe.count = count;
    for (unsigned j = 0; j < count; ++j) {
      auto& term = recipe.terms[j];
      unsigned mask, value;
      if (!(file >> mask >> value) || (value & ~mask) || (mask >> qubits))
        throw std::invalid_argument("compqsim: invalid template hint support");
      term.support_mask = mask & 65535u;
      term.support_value = value & 65535u;
      for (unsigned bit = 0; bit < qubits; ++bit) {
        double turn;
        if (!(file >> turn) || !std::isfinite(turn) || std::abs(turn) > .5)
          throw std::invalid_argument("compqsim: invalid template hint turn");
        if (bit < 16 && turn != 0.) {
          constexpr double tau = 6.283185307179586476925286766559;
          term.rot_mask |= 1u << bit;
          term.factors[bit] = {float(std::cos(tau * turn)), float(std::sin(tau * turn))};
        }
      }
    }
    recipes.push_back(recipe);
  }
  if (!file.eof() || recipes.empty())
    throw std::invalid_argument("compqsim: incomplete template hint file");
  return recipes;
}


struct LogicalPhase {
  unsigned mask;
  double turn;
};

struct LogicalTerm {
  unsigned support_mask, support_value;
  std::vector<LogicalPhase> phases;
};

struct LogicalRecipe {
  std::vector<LogicalTerm> terms;
};

std::vector<LogicalRecipe> read_logical_hints() {
  const char* path = std::getenv("COMPQSIM_TEMPLATE_HINTS");
  if (!path || !enabled("COMPQSIM_TEMPLATE_EXTENDED")) return {};
  std::ifstream file(path);
  if (!file) throw std::runtime_error("compqsim: unable to open logical template hints");
  std::vector<LogicalRecipe> recipes;
  unsigned stage, cut, qubits, count;
  while (file >> stage >> cut >> qubits >> count) {
    if (stage != recipes.size()+1 || qubits != 28 || !cut || count > 2)
      throw std::invalid_argument("compqsim: invalid logical template hint row");
    LogicalRecipe recipe;
    for (unsigned j = 0; j < count; ++j) {
      LogicalTerm term{};
      unsigned terms;
      if (!(file >> term.support_mask >> term.support_value >> terms) ||
          (term.support_mask >> qubits) || (term.support_value & ~term.support_mask) || terms > 128)
        throw std::invalid_argument("compqsim: invalid logical hint support");
      for (unsigned k = 0; k < terms; ++k) {
        LogicalPhase phase;
        if (!(file >> phase.mask >> phase.turn) || (phase.mask >> qubits) ||
            !std::isfinite(phase.turn) || std::abs(phase.turn) > .5)
          throw std::invalid_argument("compqsim: invalid logical phase");
        const auto local = phase.mask & 65535u;
        if (local && (local & (local-1)))
          throw std::invalid_argument("compqsim: nonseparable low phase in the logical hint");
        term.phases.push_back(phase);
      }
      recipe.terms.push_back(std::move(term));
    }
    recipes.push_back(std::move(recipe));
  }
  if (!file.eof() || recipes.empty())
    throw std::invalid_argument("compqsim: incomplete logical template hints");
  return recipes;
}

bool odd_parity(unsigned value) {
  value ^= value >> 16;
  value ^= value >> 8;
  value ^= value >> 4;
  return ((0x6996u >> (value & 15u)) & 1u) != 0;
}

pattern::Recipe specialize(const LogicalRecipe& recipe, BlockId id) {
  if (id >= 4096) throw std::invalid_argument("compqsim: logical template expects a 28q b16 block");
  const unsigned high = static_cast<unsigned>(id) << 16;
  pattern::Recipe local{};
  for (const auto& term : recipe.terms) {
    if ((high & term.support_mask) != (term.support_value & 0xffff0000u)) continue;
    auto& t = local.terms[local.count++];
    t.support_mask = term.support_mask & 65535u;
    t.support_value = term.support_value & 65535u;
    double turns[16]{};
    for (const auto& phase : term.phases) {
      const auto vary = phase.mask & 65535u & ~t.support_mask;
      if (!vary) continue;
      unsigned bit = 0;
      while ((1u << bit) != vary) ++bit;
      turns[bit] += odd_parity((high | t.support_value) & phase.mask) ? -phase.turn : phase.turn;
    }
    constexpr double tau = 6.283185307179586476925286766559;
    for (unsigned bit = 0; bit < 16; ++bit) {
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
    return {m.n, {m.n,m.n,0.,0.}, 0, 0.};
  return {m.n, {m.q,m.mr,m.mi,m.e}, 0, 0.};
}

struct TemplateEngine {
  TemplateEngine(std::size_t count, hipStream_t stream)
      : queue(stream), hints(read_pattern_hints()), logical(read_logical_hints()), simple(count), phase(count),
        recipes(count), needed(count),
        decisions(count), quote(count*pinned::kChunksPerBlock), reload_items(count), packets(count*pattern_stride),
        faults(1), h_simple(count), h_phase(count), h_recipes(count), h_needed(count), h_decisions(count), h_used(count),
        h_quote(count*pinned::kChunksPerBlock), h_reload(count) {}

  hipStream_t queue;
  std::vector<pattern::Recipe> hints;
  std::vector<LogicalRecipe> logical;
  std::size_t stage = 0;
  pinned::Device<pattern::BlockProposals> simple;
  pinned::Device<pattern::PhaseCandidate> phase;
  pinned::Device<pattern::Recipe> recipes;
  pinned::Device<unsigned> needed;
  pinned::Device<pattern::Selection> decisions;
  pinned::Device<native_pair_rate::Chunk> quote;
  pinned::Device<pattern::ReloadItem> reload_items;
  pinned::Device<byte> packets;
  pinned::Device<unsigned> faults;
  std::vector<pattern::BlockProposals> h_simple;
  std::vector<pattern::PhaseCandidate> h_phase;
  std::vector<pattern::Recipe> h_recipes;
  std::vector<unsigned> h_needed;
  std::vector<pattern::Selection> h_decisions;
  std::vector<pattern::Moments> h_used;
  std::vector<native_pair_rate::Chunk> h_quote;
  std::vector<pattern::ReloadItem> h_reload;
  unsigned attempted = 0, kept = 0, quality_rejected = 0, rate_rejected = 0;
  const bool screen_enabled = enabled("COMPQSIM_TEMPLATE_SCREEN");
  unsigned screen_windows = 0, screen_rejected = 0, stock_zero_quotes = 0;
  unsigned constant_blocks = 0, sparse_blocks = 0, phase_blocks = 0, zero_blocks = 0, phase_proposals = 0;
  std::uint64_t template_bytes = 0, quoted_stock_bytes = 0;

  static std::uint64_t device_bytes(std::size_t count) {
    return count*(sizeof(pattern::BlockProposals) + sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) + sizeof(unsigned) +
        sizeof(pattern::Selection) + pinned::kChunksPerBlock*sizeof(native_pair_rate::Chunk) +
        sizeof(pattern::ReloadItem) + pattern_stride) + sizeof(unsigned);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(TemplateEngine) + count*(sizeof(pattern::BlockProposals) + sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) +
        sizeof(unsigned) + sizeof(pattern::Selection) + sizeof(pattern::Moments) +
        pinned::kChunksPerBlock*sizeof(native_pair_rate::Chunk) + sizeof(pattern::ReloadItem));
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

  bool has_phase_hint() const {
    return (stage < hints.size() && hints[stage].count) ||
           (stage < logical.size() && !logical[stage].terms.empty());
  }

  bool encode(const float2* source, unsigned blocks, NativePairCodec::Offer offer, double bound,
              std::vector<PlanarEncodeResult>& results, const BlockId* ids) {
    ++attempted;
    if (screen_enabled && !has_phase_hint()) {
      ++screen_windows;
      pinned::check(hipMemsetAsync(faults.data,0,sizeof(unsigned),queue));
      pattern::launch_rejection_screen(source,blocks,offer.direction,offer.norm_lo,offer.norm_hi,faults.data,queue);
      pinned::check(hipGetLastError());
      unsigned maybe_viable = 0;
      get(&maybe_viable,faults.data,1);
      wait();
      if (!maybe_viable) {
        ++screen_rejected;
        ++quality_rejected;
        return false;
      }
    }
    pattern::launch_sparse_constant(source,blocks,simple.data,queue);
    pinned::check(hipGetLastError());
    get(h_simple.data(),simple.data,blocks);
    wait();
    const auto local_ok = [offer](pattern::Moments m) {
      return m.n > 0. && std::isfinite(m.n) && std::isfinite(m.q) && std::isfinite(m.mr) &&
          std::isfinite(m.mi) && std::isfinite(m.e) && accepts(pattern_initial(m),offer);
    };
    const auto recipe = stage < hints.size() ? hints[stage] : pattern::Recipe{};
    bool fit_more = false;
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& proposals = h_simple[i];
      if (!proposals.valid) { ++quality_rejected; return false; }
      auto& selection = h_decisions[i];
      selection = {};
      auto& selected = h_used[i];
      selected = pattern::sparse_prefix(proposals.sparse,0);
      h_needed[i] = 0;
      if (selected.n == 0.) continue;
      if (local_ok(proposals.constant.moments)) {
        selection.kind = pattern_wire::Kind::Constant;
        selection.size = pattern_wire::kConstantPacketBytes;
        selection.constant = {proposals.constant.centroid.x,proposals.constant.centroid.y};
        selected = proposals.constant.moments;
        continue;
      }
      for (unsigned k = 1; k <= proposals.sparse.count; ++k) {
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
        break;
      }
      if (selection.size) continue;
      h_recipes[i] = ids && stage < logical.size() ? specialize(logical[stage],ids[i]) : recipe;
      if (h_recipes[i].count) {
        h_needed[i] = 1;
        fit_more = true;
        ++phase_proposals;
      }
    }
    if (fit_more) {
      put(needed.data,h_needed.data(),blocks);
      put(recipes.data,h_recipes.data(),blocks);
      hipLaunchKernelGGL(pattern::device::fit,dim3(blocks),dim3(pattern::device::kThreads),0,queue,
                         source,recipes.data,needed.data,phase.data);
      pinned::check(hipGetLastError());
      get(h_phase.data(),phase.data,blocks);
      wait();
      for (unsigned i = 0; i < blocks; ++i) {
        if (!h_needed[i]) continue;
        const auto& candidate = h_phase[i];
        if (!local_ok(candidate.quality)) continue;
        auto& selection = h_decisions[i];
        selection.kind = pattern_wire::Kind::Phase;
        selection.size = unsigned(pattern_wire::phase_packet_bytes(candidate.shape.count));
        selection.phase = candidate.shape;
        h_used[i] = candidate.quality;
      }
    }
    Initial total{};
    std::uint64_t structure = 0;
    for (unsigned i = 0; i < blocks; ++i) {
      total = add(total,pattern_initial(h_used[i]));
      structure += pinned::kEnvelopeBytes + h_decisions[i].size;
    }
    // Very small blocks may be represented by Zero only when the whole window still fits.
    if (!(total.n > 0.) || !accepts(total,offer)) { ++quality_rejected; return false; }
    float native_bound = 0.f;
    if (!normalize_bound(bound,native_bound)) { ++rate_rejected; return false; }
    const auto chunks = blocks * pinned::kChunksPerBlock;
    hipLaunchKernelGGL(native_pair_rate::quote_chunks,dim3(chunks),dim3(TPB),0,queue,
                       reinterpret_cast<const float*>(source),nullptr,native_bound,quote.data);
    pinned::check(hipGetLastError());
    get(h_quote.data(),quote.data,chunks);
    wait();
    std::uint64_t native = 0;
    for (unsigned i = 0; i < blocks; ++i) {
      const auto* first = h_quote.data() + i * pinned::kChunksPerBlock;
      const auto* end = first + pinned::kChunksPerBlock;
      if (std::any_of(first,end,[](auto row) { return row.live > 1u; })) { ++rate_rejected; return false; }
      const auto nested = quoted_nested(first,pinned::kChunksPerBlock);
      native += pinned::kEnvelopeBytes + nested + (nested && nested != pinned::kBlockBytes ? pinned::kParameterBytes : 0);
    }
    // An all-zero stock label stream for a nonzero window cannot satisfy
    // the offer's positive norm floor. It is not a feasible rate competitor.
    // quote_chunks reports two bytes exactly for a chunk with no live labels.
    const bool stock_invalid_zero = enabled("COMPQSIM_PFPL_ZERO_GUARD") && offer.norm_lo > 0. &&
        std::all_of(h_quote.begin(),h_quote.begin()+chunks,[](auto row) { return row.bytes == 2u; });
    if (stock_invalid_zero) ++stock_zero_quotes;
    if (structure >= native && !stock_invalid_zero) { ++rate_rejected; return false; }
    const auto start = std::chrono::steady_clock::now();
    put(decisions.data,h_decisions.data(),blocks);
    pinned::check(hipMemsetAsync(faults.data,0,sizeof(unsigned),queue));
    hipLaunchKernelGGL(pattern::device::pack,dim3((blocks+31u)/32u),dim3(32),0,queue,
                      decisions.data,blocks,packets.data,pattern_stride,faults.data);
    pinned::check(hipGetLastError());
    unsigned failures = 0;
    get(&failures,faults.data,1);
    wait();
    if (failures) throw std::runtime_error("compqsim: template byte quote disagrees with encoded packet");
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& selected = h_decisions[i];
      auto& out = results[i];
      out = {};
      out.meta.amplitude_count = kIn;
      if (selected.size) {
        out.meta.codec = compression::kCodecTemplate;
        out.meta.payload_len = selected.size;
        out.device_payload = packets.data + std::size_t(i)*pattern_stride;
        constant_blocks += selected.kind == pattern_wire::Kind::Constant;
        sparse_blocks += selected.kind == pattern_wire::Kind::Sparse;
        phase_blocks += selected.kind == pattern_wire::Kind::Phase;
        out.stats.native_compress_calls = 1;
        out.stats.native_streams = 1;
      } else {
        out.meta.codec = compression::kCodecZero;
        out.meta.params = compression::ZeroParams{};
        ++zero_blocks;
      }
      out.quality = quality(pattern_initial(h_used[i]));
      out.stats.prepared_quality = true;
    }
    results[0].stats.compress_ms =
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    ++kept;
    template_bytes += structure;
    quoted_stock_bytes += native;
    return true;
  }

  void decode(const NativeDecodeItem* items, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      if (items[i].meta->codec != compression::kCodecTemplate || !items[i].output.aos)
        throw std::invalid_argument("compqsim: invalid template reload batch");
      h_reload[i] = {static_cast<const byte*>(items[i].device_payload),items[i].meta->payload_len,items[i].output.aos};
    }
    put(reload_items.data,h_reload.data(),count);
    pinned::check(hipMemsetAsync(faults.data,0,sizeof(unsigned),queue));
    hipLaunchKernelGGL(pattern::device::reload,dim3(count),dim3(pattern::device::kThreads),0,queue,
                       reload_items.data,faults.data);
    pinned::check(hipGetLastError());
    unsigned failed = 0;
    get(&failed,faults.data,1);
    wait();
    if (failed) throw std::runtime_error("compqsim: invalid template packet during normal reload");
  }

  void report() {
    if (!attempted) return;
    if (screen_windows)
      std::fprintf(stderr,"TEMPLATE_SCREEN windows=%u rejected=%u\n",screen_windows,screen_rejected);
    screen_windows = screen_rejected = 0;
    if (stock_zero_quotes)
      std::fprintf(stderr,"TEMPLATE_STOCK_QUOTE invalid_zero=%u\n",stock_zero_quotes);
    stock_zero_quotes = 0;
    std::fprintf(stderr,"TEMPLATE_ENCODE windows=%u kept=%u quality_fallback=%u rate_fallback=%u "
      "constant=%u sparse=%u phase=%u zero=%u phase_proposals=%u stored=%llu stock_quote=%llu validation_decodes=0\n",
      attempted,kept,quality_rejected,rate_rejected,constant_blocks,sparse_blocks,phase_blocks,zero_blocks,phase_proposals,
      static_cast<unsigned long long>(template_bytes),static_cast<unsigned long long>(quoted_stock_bytes));
    attempted = kept = quality_rejected = rate_rejected = 0;
    constant_blocks = sparse_blocks = phase_blocks = zero_blocks = phase_proposals = 0;
    template_bytes = quoted_stock_bytes = 0;
  }
};
