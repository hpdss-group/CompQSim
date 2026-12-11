// Data-only rate estimates. These scratch labels and offsets never enter a
// packet, its quality certificate, or either production key stream.
enum class RealBudgetRoute { kReal, kStock };

bool deterministic_prekey_route_enabled() {
  static const bool active=compression::triangle_comparison_requested() &&
      enabled("COMPQSIM_UNIFIED_CERTIFIED_COMMIT");
  return active;
}

bool shared_prekey_route_enabled() {
  return deterministic_prekey_route_enabled() || enabled("COMPQSIM_PROOF_SHARED_QUANT");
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

struct SharedRoutePitch {
  float real=0.f,stock=0.f;
};

struct RealRouteOffer {
  double direction, norm_lo, stage_energy;
  std::uint64_t stage_amplitudes;
};

SharedRoutePitch shared_route_pitch(RealRouteOffer offer,unsigned blocks,
                                   double norm,unsigned active,long double affine,
                                   NativeStructureCodec::Offer real_offer,bool shifted) {
  if (!active || !std::isfinite(norm) || !(norm>0.)) return {};
  SharedRoutePitch plan;
  if (shifted) {
    if (!real_codec::real_dither_pitch(norm,active,real_offer,plan.real)) plan.real=0.f;
  } else if (!real_codec::real_nearest_pitch(norm,active,real_codec::real_nominal_allowance(real_offer,norm),
                                            plan.real)) {
    plan.real=0.f;
  }

  const long double slots=static_cast<long double>(blocks)*kIn;
  const long double slot_energy=offer.stage_amplitudes
      ? static_cast<long double>(offer.stage_energy)*slots/offer.stage_amplitudes : 0.L;
  long double mass=norm;
  const auto mode=rate_mass_mode();
  if (mode!=RateMassMode::kEnergy && offer.stage_amplitudes && offer.stage_energy>0.)
    mass=mode==RateMassMode::kActive ? static_cast<long double>(offer.stage_energy)*active/(2.L*offer.stage_amplitudes)
                                    : slot_energy;
  const double target=std::min(std::nextafter(1.,0.),double(offer.direction*mass/norm));
  if (!shifted) {
    // Quote the same initial deterministic pitch as the actual Generic
    // encoder. That encoder retains its own safe-grid and exact fallbacks.
    const auto density=static_cast<long double>(target)*norm/active;
    float stock=0.f;
    if (normalize_bound(double(std::sqrt(3.L*density)),stock) && real_codec::label_range(norm,stock))
      plan.stock=stock;
    return plan;
  }
  const auto stock_cap=std::min(static_cast<long double>(target)*norm*offer.norm_lo,
      (affine>0.L ? affine : static_cast<long double>(offer.direction))*norm+std::max(0.L,real_offer.credit));
  const auto support=static_cast<long double>(active);
  const auto moment=support/3.L+std::sqrt(19.L*4.L*support/45.L);
  if (stock_cap>0.L) normalize_bound(double(std::sqrt(stock_cap/moment)),plan.stock);
  return plan;
}

__device__ unsigned shared_label_rate(const unsigned* labels,native_bit_rate::Chunk* bit_rows,
                                      unsigned* bit_scratch,real::RicePlan* rice,unsigned* rice_extent,
                                      bool use_rice) {
  native_bit_rate::quote_label_bytes(labels,bit_rows,bit_scratch);
  __syncthreads();
  const auto bits=bit_rows[blockIdx.x].bytes;
  return use_rice && bits>real::batch_rice_min && bits<CS
      ? min(bits,real::rice_chunk_quote(labels,rice,rice_extent)) : bits;
}

template<bool Shifted>
__global__ __launch_bounds__(TPB) void shared_rate_v2_probe(const float2* source,
    SharedRoutePitch pitch,const pattern::ScreenEnergy* input,native_bit_rate::Chunk* bit_rows,
    compqsim::backend::hip::native_codec::detail::RealRouteChunk* output,bool stock_rice) {
  using namespace compqsim::backend::hip::native_codec::detail;
  constexpr unsigned count=real::kChunkScalars;
  const auto ix=blockIdx.x,block=ix/real_route_records,record=ix%real_route_records;
  const auto sample=record/3u,kind=record%3u;
  const bool stock=kind!=0u;
  const float half=stock ? pitch.stock : pitch.real;
  if (!input[block].live || !(half>0.f)) {
    if (!threadIdx.x) output[ix]={2u,unsigned(half>0.f)};
    return;
  }

  // Two disjoint fixed positions per block. Fixed probe keys in the shifted
  // arm spread the thresholds without observing either production key.
  const unsigned chunk=(5u*block+3u)%8u+8u*sample;
  const unsigned first=block*kIn+chunk*count;
  const bool dense=input[block].live==kIn;
  DGrid probe{sample ? 1306047253u : 815729377u,
              sample ? 413185561u : 795842697u,true,!stock || !dense,
              stock && dense ? dgrid_odd_zero : 0u};
  __shared__ unsigned words[Shifted ? count : 2u*count],bit_scratch[native_bit_rate::kQuoteScratchWords];
  __shared__ real::RicePlan rice[real::batch_rice_groups];
  __shared__ unsigned rice_extent;
  for (unsigned i=threadIdx.x;i<count;i+=TPB) {
    const auto coord=stock ? 2u*first+(kind-1u)*count+i : first+i;
    const auto x=stock && (coord&1u) ? 0.f : source[stock ? coord/2u : coord].x;
    if constexpr (Shifted) words[i]=dgrid_word(x,2.f*half,probe,coord);
    else words[count+i]=__float_as_uint(x);
  }
  __syncthreads();
  if constexpr (!Shifted) {
    int extent=CS;
    d_QABS_4(extent,reinterpret_cast<byte*>(words+count),reinterpret_cast<byte*>(words),
             half,std::numeric_limits<float>::infinity());
    __syncthreads();
  }
  // The deterministic Real carrier uses BIT/RZE. Generic also permits Rice.
  auto bytes=shared_label_rate(words,bit_rows,bit_scratch,rice,&rice_extent,Shifted || (stock && stock_rice));
  // The Real carrier permits unmixed only for a block with no original zeros.
  if (Shifted && !stock && dense) {
    __syncthreads();
    for (unsigned i=threadIdx.x;i<count;i+=TPB)
      if (words[i] && words[i]<0x800000u) --words[i];
    __syncthreads();
    bytes=min(bytes,shared_label_rate(words,bit_rows,bit_scratch,rice,&rice_extent,true));
  }
  if (!threadIdx.x) output[ix]={bytes,1u};
}

struct SharedRateV2Stats {
  unsigned windows=0,real=0,stock=0,invalid=0;
  std::uint64_t real_bytes=0,stock_bytes=0;
};

RealBudgetRoute choose_shared_rate_v2(const pattern::ScreenEnergy* input,
    const compqsim::backend::hip::native_codec::detail::RealRouteChunk* quotes,unsigned blocks,SharedRateV2Stats& stats) {
  constexpr auto records=compqsim::backend::hip::native_codec::detail::real_route_records;
  constexpr auto samples=compqsim::backend::hip::native_codec::detail::real_route_samples;
  constexpr auto scale=real::kChunksPerBlock/samples;
  std::uint64_t real=0,stock=0;
  ++stats.windows;
  for (unsigned i=0;i<blocks;++i) {
    if (!input[i].live) continue;
    unsigned real_bytes=real::kNativeHeaderBytes;
    unsigned stock_bytes=pinned::kNativeHeaderBytes;
    for (unsigned j=0;j<samples;++j) {
      const auto* row=quotes+i*records+3u*j;
      if (!row[0].valid || !row[1].valid || !row[2].valid || row[0].bytes>=CS) {
        ++stats.invalid;
        return RealBudgetRoute::kStock;
      }
      real_bytes+=scale*row[0].bytes;
      stock_bytes+=scale*(row[1].bytes+row[2].bytes);
    }
    real+=std::min(real_bytes,real::kBlockBytes);
    stock+=std::min(stock_bytes,pinned::kBlockBytes);
  }
  stats.real_bytes+=real;
  stats.stock_bytes+=stock;
  // Compare the two estimates on a common scale. A one-bit-per-active-slot
  // Real preference can hide the entire actual benefit of a good stock grid.
  if (real && real<stock) {
    ++stats.real;
    return RealBudgetRoute::kReal;
  }
  ++stats.stock;
  return RealBudgetRoute::kStock;
}

// The structure dispatcher shares one ordered screening pass between route
// selection and the template codec. Standalone Real owns only the small
// energy summaries; template-enabled calls reuse the template scratch.
struct RealPrekeyRoute {
  using Chunk = native_codec::detail::RealRouteChunk;
  static constexpr auto records = native_codec::detail::real_route_records;

  static std::size_t capacity(std::size_t count, bool templates, bool real_enabled) {
    return real_enabled && shared_prekey_route_enabled() &&
        (!templates || enabled("COMPQSIM_TEMPLATE_SCREEN")) ? count : 0;
  }

  RealPrekeyRoute(std::size_t count, hipStream_t queue, bool templates, bool real_enabled)
      : queue(queue), host_energy(capacity(count, templates, real_enabled)),
        standalone_energy(templates ? 0 : host_energy.size()),
        quotes(host_energy.size()*records), host_quotes(host_energy.size()*records) {}

  static std::uint64_t device_bytes(std::size_t count, bool templates, bool real_enabled) {
    return capacity(count, templates, real_enabled) *
        (records*sizeof(Chunk)+(templates ? 0 : sizeof(pattern::ScreenEnergy)));
  }

  static std::uint64_t host_bytes(std::size_t count, bool templates, bool real_enabled) {
    return capacity(count, templates, real_enabled) *
        (sizeof(pattern::ScreenEnergy)+records*sizeof(Chunk));
  }

  bool can_quote() const { return !host_energy.empty(); }
  pattern::ScreenEnergy* standalone_screen() const { return standalone_energy.data; }

  struct Screen {
    Initial input{};
    bool maybe_viable = false;
  };

  Screen screen(const float2* source, unsigned blocks, NativeStructureCodec::Offer offer,
                unsigned* flag, pattern::ScreenEnergy* energy) {
    if (!energy) pinned::check(hipMemsetAsync(flag,0,sizeof(unsigned),queue));
    pattern::launch_rejection_screen(source,blocks,offer.direction,offer.norm_lo,offer.norm_hi,flag,queue,energy);
    pinned::check(hipGetLastError());
    unsigned viable = 0;
    if (energy) copy(host_energy.data(),energy,blocks);
    else copy(&viable,flag,1);
    pinned::check(hipStreamSynchronize(queue));
    Screen result;
    if (energy) {
      for (unsigned i=0; i<blocks; ++i) {
        const auto& row=host_energy[i];
        result.input.n+=row.norm;
        result.input.imaginary_bits|=unsigned(row.imag!=0.);
        result.input.active+=row.live;
        viable|=row.viable;
      }
    }
    result.maybe_viable=viable!=0;
    return result;
  }

  RealBudgetRoute quote(const float2* source, unsigned blocks, NativeStructureCodec::Offer offer,
                        Initial input, const pattern::ScreenEnergy* energy, native_bit_rate::Chunk* scratch) {
    const bool shifted=!deterministic_prekey_route_enabled();
    const RealRouteOffer route_offer{offer.direction,offer.norm_lo,stage_energy,stage_amplitudes};
    const auto pitch=shared_route_pitch(route_offer,blocks,input.n,unsigned(input.active),stock_affine_direction,
                                        offer,shifted);
    static_assert(records<=pinned::kChunksPerBlock);
    const dim3 samples(blocks*records);
    if (shifted) {
      hipLaunchKernelGGL((shared_rate_v2_probe<true>),samples,dim3(TPB),0,queue,
                         source,pitch,energy,scratch,quotes.data,true);
    } else {
      static const bool stock_rice=enabled("COMPQSIM_PFPL_RICE");
      hipLaunchKernelGGL((shared_rate_v2_probe<false>),samples,dim3(TPB),0,queue,
                         source,pitch,energy,scratch,quotes.data,stock_rice);
    }
    pinned::check(hipGetLastError());
    copy(host_quotes.data(),quotes.data,blocks*records);
    pinned::check(hipStreamSynchronize(queue));
    if (pitch.real>0.f && pitch.stock>0.f) grids.add(pitch.stock,pitch.real);
    return choose_shared_rate_v2(host_energy.data(),host_quotes.data(),blocks,stats);
  }

  void report(bool templates_screened) {
    if (stats.windows || (templates_screened && can_quote()))
      std::fprintf(stderr,"PFPL_REAL_ROUTE_LAUNCH screen=%u real_preview=0\n",stats.windows);
    if (stats.windows) {
      std::fprintf(stderr,"%s windows=%u real=%u stock=%u invalid=%u real_bytes=%llu stock_bytes=%llu\n",
                   deterministic_prekey_route_enabled() ? "REAL_PREKEY_RATE" : "PROOF_SHARED_QUANT_RATE",
                   stats.windows,stats.real,stats.stock,stats.invalid,
                   static_cast<unsigned long long>(stats.real_bytes),static_cast<unsigned long long>(stats.stock_bytes));
      stats={};
    }
    if (grids.windows)
      std::fprintf(stderr,"PFPL_REAL_ROUTE_GRIDS windows=%u wider_stock=%u quote_ratio_min=%.9g quote_ratio_max=%.9g\n",
                   grids.windows,grids.wider,grids.ratio_min,grids.ratio_max);
    grids={};
  }

  double stage_energy=0.;
  std::uint64_t stage_amplitudes=0;
  long double stock_affine_direction=0.L;

 private:
  template<class T> void copy(T* host, const T* device, std::size_t count) const {
    pinned::check(hipMemcpyAsync(host,device,count*sizeof(T),hipMemcpyDeviceToHost,queue));
  }

  hipStream_t queue;
  std::vector<pattern::ScreenEnergy> host_energy;
  pinned::Device<pattern::ScreenEnergy> standalone_energy;
  pinned::Device<Chunk> quotes;
  std::vector<Chunk> host_quotes;
  RealBudgetRouteGrids grids;
  SharedRateV2Stats stats;
};
