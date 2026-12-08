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


unsigned pair_window_reject_mode() {
  static const unsigned mode=[] {
    const auto* value=std::getenv("COMPQSIM_PFPL_BUDGET_PAIR_REJECT");
    if (value && std::strcmp(value,"audit")==0) return 1u;
    if (value && std::strcmp(value,"1")==0) return 2u;
    return 0u;
  }();
  return mode;
}

enum class RealBudgetRoute { kCompare, kReal, kStock };

unsigned real_budget_route_v2_mode() {
  static const unsigned mode=[] {
    const auto* setting=std::getenv("COMPQSIM_PFPL_BUDGET_ROUTE_REAL_V2");
    if (setting && std::strcmp(setting,"audit")==0) return 1u;
    if (setting && std::strcmp(setting,"1")==0) return 2u;
    return 0u;
  }();
  return mode;
}

unsigned real_budget_route_mass_mode() {
  static const unsigned mode=[] {
    const auto* setting=std::getenv("COMPQSIM_PFPL_ABS_RATE_MASS");
    if (setting && std::strcmp(setting,"active")==0) return 1u;
    if (setting && std::strcmp(setting,"slots")==0) return 2u;
    return 0u;
  }();
  return mode;
}

unsigned real_budget_route_v3_mode() {
  static const unsigned mode=[] {
    const auto* setting=std::getenv("COMPQSIM_PFPL_BUDGET_ROUTE_REAL_V3");
    if (setting && std::strcmp(setting,"audit")==0) return 1u;
    if (setting && std::strcmp(setting,"1")==0) return 2u;
    return 0u;
  }();
  return mode;
}

bool shared_prekey_route_enabled() {
  return enabled("COMPQSIM_PROOF_SHARED_QUANT") && enabled("COMPQSIM_ABLATE_PAIR_DIRECTION");
}

unsigned real_budget_route_mode() {
  if (shared_prekey_route_enabled()) return 2u;
  if (const auto v3=real_budget_route_v3_mode()) return v3;
  if (const auto v2=real_budget_route_v2_mode()) return v2;
  static const auto mode=[] {
    const auto* setting=std::getenv("COMPQSIM_PFPL_BUDGET_ROUTE_REAL");
    if (setting && std::strcmp(setting,"audit")==0) return 1u;
    if (setting && std::strcmp(setting,"1")==0) return 2u;
    return 0u;
  }();
  return mode;
}

struct RealBudgetRouteGrids {
  unsigned windows=0, wider=0;
  double ratio_min=std::numeric_limits<double>::infinity(), ratio_max=0.;

  void add(double stock, double real) {
    const double ratio=stock/real;
    ++windows;
    wider+=stock>real;
    ratio_min=std::min(ratio_min,ratio);
    ratio_max=std::max(ratio_max,ratio);
  }
};

RealBudgetRoute choose_real_budget_route(const hippfpl::detail::RealRouteInput* input,
    const hippfpl::detail::RealRouteChunk* quotes,unsigned blocks,
    RealBudgetRouteGrids* grids, bool prekey = false) {
  const auto undecided=prekey ? RealBudgetRoute::kStock : RealBudgetRoute::kCompare;
  constexpr auto samples=hippfpl::detail::real_route_samples;
  constexpr auto records=hippfpl::detail::real_route_records;
  constexpr auto scale=pair::kChunksPerBlock/samples;
  double estimate=0., variation=0.;
  const hippfpl::detail::RealRouteChunk* first=nullptr;
  unsigned active=0;
  for (unsigned i=0;i<blocks;++i) {
    if (input[i].imag!=0. || input[i].viable) return undecided;
    if (!input[i].live) continue;
    double diff[samples]{};
    for (unsigned j=0;j<samples;++j) {
      const auto* row=quotes+i*records+3u*j;
      if (!row[0].valid || !row[1].valid || !row[2].valid || row[0].bytes==CS)
        return undecided;
      if (!first) first=row;
      diff[j]=double(row[1].bytes+row[2].bytes)-row[0].bytes;
      estimate+=scale*diff[j];
    }
    const auto delta=diff[1]-diff[0];
    variation+=delta*delta;
    estimate+=pinned::kNativeHeaderBytes-pair::kNativeHeaderBytes;
    active+=input[i].live;
  }
  // Reserve one stored bit per active scalar for grid and format change,
  // plus four standard errors for two paired draws. This is a rate forecast;
  // the selected candidate still has to pass the original exact certificate.
  const double margin=active/8.+4.*scale*std::sqrt(variation);
  if (grids && first) grids->add(first[1].half,first[0].half);
  if (prekey) {
    // Prefer Real for an eligible exact-real input when the existing
    // two-chunk forecast does not distinguish it from the generic grid.
    return active && -estimate<=margin ? RealBudgetRoute::kReal : RealBudgetRoute::kStock;
  }
  if (active && estimate>margin) return RealBudgetRoute::kReal;
  if (!grids && active && -estimate>margin) return RealBudgetRoute::kStock;
  return RealBudgetRoute::kCompare;
}

enum class TemplateSubtypeMode { kMain, kConstantOff, kSparseOff, kPhaseOff, kLossyZeroOff, kTemplateUseOff };

TemplateSubtypeMode template_subtype_mode() {
  const auto* value=std::getenv("COMPQSIM_TEMPLATE_SUBTYPE_ABLATION");
  if (!value) return TemplateSubtypeMode::kMain;
  std::fprintf(stderr, "COMPQSIM_TEMPLATE_SUBTYPE_ABLATION mode=%s\n",value);
  if (std::strcmp(value, "main")==0) return TemplateSubtypeMode::kMain;
  if (std::strcmp(value, "constant-off")==0) return TemplateSubtypeMode::kConstantOff;
  if (std::strcmp(value, "sparse-off")==0) return TemplateSubtypeMode::kSparseOff;
  if (std::strcmp(value, "phase-off")==0) return TemplateSubtypeMode::kPhaseOff;
  if (std::strcmp(value, "lossy-zero-off")==0) return TemplateSubtypeMode::kLossyZeroOff;
  if (std::strcmp(value, "template-use-off")==0) return TemplateSubtypeMode::kTemplateUseOff;
  throw std::invalid_argument("compqsim: invalid template subtype ablation");
}

#include "prekey_rate_v2.inc"

struct TemplateEngine {
  TemplateEngine(std::size_t count, hipStream_t stream)
      : queue(stream), hints(read_pattern_hints()), logical(read_logical_hints()), simple(count), phase(count),
        recipes(count), needed(count),
        decisions(count), quote(count*pinned::kChunksPerBlock), reload_items(count), packets(count*pattern_stride),
        faults(1), h_simple(count), h_phase(count), h_recipes(count), h_needed(count), h_decisions(count), h_used(count),
        h_quote(count*pinned::kChunksPerBlock), h_reload(count),
        h_screen_energy(pair_window_reject_mode() || real_budget_route_mode() ? count : 0u),
        route_quote(real_budget_route_mode() ? count*hippfpl::detail::real_route_records : 0u),
        h_route_quote(real_budget_route_mode() ? count*hippfpl::detail::real_route_records : 0u) {}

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
  std::vector<pattern::ScreenEnergy> h_screen_energy;
  pinned::Device<hippfpl::detail::RealRouteChunk> route_quote;
  std::vector<hippfpl::detail::RealRouteChunk> h_route_quote;
  RealBudgetRoute real_route=RealBudgetRoute::kCompare;
  bool shared_route_ready=false;
  RealBudgetRouteGrids real_route_grids;
  double route_stage_energy=0.;
  std::uint64_t route_stage_amplitudes=0;
  long double route_stock_affine_direction=0.L, route_stock_credit=0.L;
  SharedRateV2Stats shared_rate_v2_stats;
  struct PendingRealRoute {
    const float2* source=nullptr;
    unsigned blocks=0;
    hippfpl::detail::RealRouteOffer offer{};
  } pending_real_route;
  unsigned route_screen_launches=0, route_preview_launches=0;
  double screened_n=0., screened_imag=0.;
  unsigned attempted = 0, kept = 0, quality_rejected = 0, rate_rejected = 0;
  const bool screen_enabled = enabled("COMPQSIM_TEMPLATE_SCREEN");
  const TemplateSubtypeMode subtype_mode = template_subtype_mode();
  unsigned lossy_zero_kept = 0, lossy_zero_rejected = 0;
  unsigned screen_windows = 0, screen_rejected = 0, stock_zero_quotes = 0;
  unsigned constant_blocks = 0, sparse_blocks = 0, phase_blocks = 0, zero_blocks = 0, phase_proposals = 0;
  std::uint64_t template_bytes = 0, quoted_stock_bytes = 0;
  unsigned batched_phase_windows = 0, batched_phase_missing = 0;

  static std::uint64_t device_bytes(std::size_t count) {
    return count*(sizeof(pattern::BlockProposals) + sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) + sizeof(unsigned) +
        sizeof(pattern::Selection) + pinned::kChunksPerBlock*sizeof(native_pair_rate::Chunk) +
        sizeof(pattern::ReloadItem) + pattern_stride + (real_budget_route_mode() ?
        hippfpl::detail::real_route_records*sizeof(hippfpl::detail::RealRouteChunk) : 0u)) + sizeof(unsigned);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(TemplateEngine) + count*(sizeof(pattern::BlockProposals) + sizeof(pattern::PhaseCandidate) + sizeof(pattern::Recipe) +
        sizeof(unsigned) + sizeof(pattern::Selection) + sizeof(pattern::Moments) +
        pinned::kChunksPerBlock*sizeof(native_pair_rate::Chunk) + sizeof(pattern::ReloadItem) +
        (pair_window_reject_mode() || real_budget_route_mode() ? sizeof(pattern::ScreenEnergy) : 0u) +
        (real_budget_route_mode() ? hippfpl::detail::real_route_records*sizeof(hippfpl::detail::RealRouteChunk) : 0u));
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

  std::size_t budget_prices=0, budget_screened=0, budget_stock_wins=0, budget_kept=0;

  void launch_real_route(const float2* source, unsigned blocks,
                         hippfpl::detail::RealRouteOffer offer,
                         const pattern::ScreenEnergy* totals) {
    hippfpl::detail::submit_real_route(reinterpret_cast<const float*>(source),blocks,offer,
                                      totals,route_quote.data,queue);
    get(h_route_quote.data(),route_quote.data,blocks*hippfpl::detail::real_route_records);
  }

  bool launch_preview_real_route(const float2* source,unsigned blocks) {
    if (pending_real_route.source!=source || pending_real_route.blocks!=blocks) return false;
    // Only rejected templates can leave a pending route. Their input
    // scan still occupies simple and neither Pair nor Real writes it.
    const auto* totals=reinterpret_cast<const pattern::ScreenEnergy*>(simple.data);
    launch_real_route(source,blocks,pending_real_route.offer,totals);
    pending_real_route={};
    ++route_preview_launches;
    return true;
  }

  RealBudgetRoute read_preview_real_route(unsigned blocks) {
    return choose_real_budget_route(h_screen_energy.data(),h_route_quote.data(),blocks,&real_route_grids);
  }

  bool has_phase_hint() const {
    return (stage < hints.size() && hints[stage].count) ||
           (stage < logical.size() && !logical[stage].terms.empty());
  }

  bool encode(const float2* source, unsigned blocks, NativePairCodec::Offer offer, double bound,
              std::vector<PlanarEncodeResult>& results, const BlockId* ids,
              NativePairCodec::BudgetStockQuote budget_quote, void* quote_user) {
    ++attempted;
    screened_n=screened_imag=0.;
    real_route=RealBudgetRoute::kCompare;
    shared_route_ready=false;
    pending_real_route={};
    if (screen_enabled && !has_phase_hint()) {
      ++screen_windows;
      static_assert(sizeof(pattern::ScreenEnergy)<=sizeof(pattern::BlockProposals));
      auto* totals=h_screen_energy.empty() ? nullptr : reinterpret_cast<pattern::ScreenEnergy*>(simple.data);
      if (!totals) pinned::check(hipMemsetAsync(faults.data,0,sizeof(unsigned),queue));
      pattern::launch_rejection_screen(source,blocks,offer.direction,offer.norm_lo,offer.norm_hi,faults.data,queue,totals);
      pinned::check(hipGetLastError());
      const bool nominate=totals && route_quote.data && budget_quote && bound==0.;
      const bool prekey=shared_prekey_route_enabled();
      const bool defer_route=!prekey && real_budget_route_v3_mode()!=0;
      const bool causal_grids=prekey || defer_route || real_budget_route_v2_mode()!=0;
      const hippfpl::detail::RealRouteOffer route_offer{offer.direction,offer.norm_lo,offer.norm_hi,
          route_stage_energy,route_stage_amplitudes,real_budget_route_mass_mode(),causal_grids};
      if (nominate && !defer_route && !prekey) {
        launch_real_route(source,blocks,route_offer,totals);
        ++route_screen_launches;
      }
      unsigned maybe_viable = 0;
      if (totals) get(h_screen_energy.data(),totals,blocks);
      else get(&maybe_viable,faults.data,1);
      wait();
      if (nominate && !defer_route && !prekey)
        real_route=choose_real_budget_route(h_screen_energy.data(),h_route_quote.data(),blocks,
                                            causal_grids ? &real_route_grids : nullptr);
      if (totals)
        for (unsigned i=0; i<blocks; ++i) {
          screened_n+=h_screen_energy[i].norm;
          screened_imag+=h_screen_energy[i].imag;
          maybe_viable|=h_screen_energy[i].viable;
        }
      if (prekey && nominate && !maybe_viable && screened_imag==0. &&
          screened_n>0. && std::isfinite(screened_n)) {
        // The rejection screen made no keyed proposal. Reuse its exact-real
        // and support measurements and sample two fixed chunks per block.
        if (shared_rate_v2_enabled()) {
          unsigned support=0;
          for (unsigned i=0;i<blocks;++i) support+=h_screen_energy[i].live;
          const auto pitch=shared_route_pitch(route_offer,blocks,screened_n,support,
                                              route_stock_affine_direction,route_stock_credit);
          // Reuse the template scratch after a certified structural rejection.
          static_assert(hippfpl::detail::real_route_records<=pinned::kChunksPerBlock);
          hipLaunchKernelGGL(shared_rate_v2_probe,dim3(blocks*hippfpl::detail::real_route_records),dim3(TPB),0,queue,
                             source,blocks,pitch,totals,quote.data,route_quote.data);
          pinned::check(hipGetLastError());
          get(h_route_quote.data(),route_quote.data,blocks*hippfpl::detail::real_route_records);
          wait();
          if (pitch.real>0.f && pitch.stock>0.f) real_route_grids.add(pitch.stock,pitch.real);
          real_route=choose_shared_rate_v2(h_screen_energy.data(),h_route_quote.data(),blocks,shared_rate_v2_stats);
        } else {
          launch_real_route(source,blocks,route_offer,totals);
          wait();
          real_route=choose_real_budget_route(h_screen_energy.data(),h_route_quote.data(),blocks,
                                              &real_route_grids,true);
        }
        ++route_screen_launches;
        shared_route_ready=true;
      }
      if (nominate && defer_route && !maybe_viable && screened_imag==0. && screened_n>0.)
        pending_real_route={source,blocks,route_offer};
      if (!maybe_viable) {
        ++screen_rejected;
        ++quality_rejected;
        return false;
      }
    }
    if (subtype_mode == TemplateSubtypeMode::kTemplateUseOff) {
      ++quality_rejected;
      return false;
    }
    const auto recipe = stage < hints.size() ? hints[stage] : pattern::Recipe{};
    const bool phase_enabled = subtype_mode != TemplateSubtypeMode::kPhaseOff;
    const bool batch_phase = phase_enabled && enabled("COMPQSIM_PFPL_TEMPLATE_DEVICE_BATCH")
        && has_phase_hint();
    if (batch_phase) {
      for (unsigned i = 0; i < blocks; ++i)
        h_recipes[i] = ids && stage < logical.size() ? specialize(logical[stage],ids[i]) : recipe;
      put(recipes.data,h_recipes.data(),blocks);
    }
    pattern::launch_sparse_constant(source,blocks,simple.data,queue);
    if (batch_phase) {
      hipLaunchKernelGGL((pattern::device::fit<true>),dim3(blocks),dim3(pattern::device::kThreads),0,queue,
                         source,recipes.data,nullptr,phase.data,simple.data,
                         offer.direction,offer.norm_lo,offer.norm_hi);
      ++batched_phase_windows;
    }
    pinned::check(hipGetLastError());
    get(h_simple.data(),simple.data,blocks);
    if (batch_phase) get(h_phase.data(),phase.data,blocks);
    wait();
    const auto local_ok = [offer](pattern::Moments m) {
      return m.n > 0. && std::isfinite(m.n) && std::isfinite(m.q) && std::isfinite(m.mr) &&
          std::isfinite(m.mi) && std::isfinite(m.e) && accepts(pattern_initial(m),offer);
    };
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
      if (subtype_mode != TemplateSubtypeMode::kConstantOff &&
          local_ok(proposals.constant.moments)) {
        selection.kind = pattern_wire::Kind::Constant;
        selection.size = pattern_wire::kConstantPacketBytes;
        selection.constant = {proposals.constant.centroid.x,proposals.constant.centroid.y};
        selected = proposals.constant.moments;
        continue;
      }
      for (unsigned k = 1; subtype_mode != TemplateSubtypeMode::kSparseOff &&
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
        break;
      }
      if (selection.size || !phase_enabled) continue;
      if (!batch_phase) h_recipes[i] = ids && stage < logical.size() ? specialize(logical[stage],ids[i]) : recipe;
      if (h_recipes[i].count) {
        h_needed[i] = 1;
        fit_more = true;
        ++phase_proposals;
      }
    }
    if (fit_more) {
      // The host remains authoritative at the local quality boundary.
      // A device/host predicate difference can only cause a retry of that fit.
      if (batch_phase) {
        fit_more = false;
        for (unsigned i = 0; i < blocks; ++i) {
          if (!h_needed[i] || h_phase[i].shape.count) continue;
          fit_more = true;
          ++batched_phase_missing;
        }
      }
      if (fit_more) {
        if (batch_phase) {
          for (unsigned i = 0; i < blocks; ++i)
            if (h_phase[i].shape.count) h_needed[i] = 0;
        }
        put(needed.data,h_needed.data(),blocks);
        if (!batch_phase) put(recipes.data,h_recipes.data(),blocks);
        hipLaunchKernelGGL((pattern::device::fit<false>),dim3(blocks),dim3(pattern::device::kThreads),0,queue,
                           source,recipes.data,needed.data,phase.data,nullptr,0.,0.,0.);
        pinned::check(hipGetLastError());
        get(h_phase.data(),phase.data,blocks);
        wait();
      }
      for (unsigned i = 0; i < blocks; ++i) {
        if (batch_phase ? (h_decisions[i].size || !h_recipes[i].count ||
                           !h_simple[i].nonzero) : !h_needed[i]) continue;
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
      if (subtype_mode == TemplateSubtypeMode::kLossyZeroOff &&
          h_decisions[i].size == 0 && h_simple[i].nonzero != 0) {
        ++lossy_zero_rejected;
        ++quality_rejected;
        return false;
      }
      total = add(total,pattern_initial(h_used[i]));
      structure += pinned::kEnvelopeBytes + h_decisions[i].size;
    }
    // Very small blocks may be represented by Zero only when the whole window still fits.
    if (!(total.n > 0.) || !accepts(total,offer)) { ++quality_rejected; return false; }
    std::uint64_t native=0;
    if (budget_quote) {
      ++budget_prices;
      native=budget_quote(quote_user,structure);
      if (!native) ++budget_screened;
      if (native && structure>=native) {
        ++budget_stock_wins;
        ++rate_rejected;
        return false;
      }
    } else {
      float native_bound = 0.f;
      if (!normalize_bound(bound,native_bound)) { ++rate_rejected; return false; }
      const auto chunks = blocks * pinned::kChunksPerBlock;
      hipLaunchKernelGGL(native_pair_rate::quote_chunks,dim3(chunks),dim3(TPB),0,queue,
                         reinterpret_cast<const float*>(source),nullptr,native_bound,quote.data);
      pinned::check(hipGetLastError());
      get(h_quote.data(),quote.data,chunks);
      wait();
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
    }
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
        lossy_zero_kept += h_simple[i].nonzero != 0;
      }
      out.quality = quality(pattern_initial(h_used[i]));
      out.stats.prepared_quality = true;
    }
    results[0].stats.compress_ms =
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    ++kept;
    if (budget_quote) ++budget_kept;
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
    if (real_budget_route_mode() && screen_windows)
      std::fprintf(stderr,"PFPL_REAL_ROUTE_LAUNCH screen=%u real_preview=%u\n",
                   route_screen_launches,route_preview_launches);
    route_screen_launches=route_preview_launches=0;
    if (shared_rate_v2_stats.windows) {
      const auto& rate=shared_rate_v2_stats;
      std::fprintf(stderr,"PROOF_SHARED_QUANT_RATE windows=%u real=%u stock=%u invalid=%u real_bytes=%llu stock_bytes=%llu\n",
                   rate.windows,rate.real,rate.stock,rate.invalid,
                   static_cast<unsigned long long>(rate.real_bytes),static_cast<unsigned long long>(rate.stock_bytes));
      shared_rate_v2_stats={};
    }
    if (real_route_grids.windows)
      std::fprintf(stderr,"PFPL_REAL_ROUTE_GRIDS windows=%u wider_stock=%u quote_ratio_min=%.9g quote_ratio_max=%.9g\n",
                   real_route_grids.windows,real_route_grids.wider,real_route_grids.ratio_min,real_route_grids.ratio_max);
    real_route_grids={};
    if (screen_windows)
      std::fprintf(stderr,"TEMPLATE_SCREEN windows=%u rejected=%u\n",screen_windows,screen_rejected);
    screen_windows = screen_rejected = 0;
    if (budget_prices)
      std::fprintf(stderr,"TEMPLATE_BUDGET_STOCK candidates=%zu screened=%zu stock_wins=%zu kept=%zu\n",
                   budget_prices,budget_screened,budget_stock_wins,budget_kept);
    budget_prices=budget_screened=budget_stock_wins=budget_kept=0;
    if (stock_zero_quotes)
      std::fprintf(stderr,"TEMPLATE_STOCK_QUOTE invalid_zero=%u\n",stock_zero_quotes);
    stock_zero_quotes = 0;
    std::fprintf(stderr,"TEMPLATE_ENCODE windows=%u kept=%u quality_fallback=%u rate_fallback=%u "
      "constant=%u sparse=%u phase=%u zero=%u phase_proposals=%u stored=%llu stock_quote=%llu validation_decodes=0\n",
      attempted,kept,quality_rejected,rate_rejected,constant_blocks,sparse_blocks,phase_blocks,zero_blocks,phase_proposals,
      static_cast<unsigned long long>(template_bytes),static_cast<unsigned long long>(quoted_stock_bytes));
    std::fprintf(stderr,"TEMPLATE_SUBTYPE_ZERO lossy_zero_kept=%u lossy_zero_rejected=%u\n",
                 lossy_zero_kept,lossy_zero_rejected);
    lossy_zero_kept = lossy_zero_rejected = 0;
    attempted = kept = quality_rejected = rate_rejected = 0;
    if (batched_phase_windows)
      std::fprintf(stderr,"PFPL_TEMPLATE_DEVICE_BATCH windows=%u missing=%u\n",
                   batched_phase_windows,batched_phase_missing);
    batched_phase_windows = batched_phase_missing = 0;
    constant_blocks = sparse_blocks = phase_blocks = zero_blocks = phase_proposals = 0;
    template_bytes = quoted_stock_bytes = 0;
  }
};
