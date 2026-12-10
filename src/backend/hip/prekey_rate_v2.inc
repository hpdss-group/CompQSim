// Data-only rate estimates. These scratch labels and offsets never enter a
// packet, its quality certificate, or either production key stream.
struct SharedRoutePitch {
  float real=0.f,stock=0.f;
};

SharedRoutePitch shared_route_pitch(compqsim::backend::hip::native_codec::detail::RealRouteOffer offer,unsigned blocks,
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
  if (offer.mass_mode && offer.stage_amplitudes && offer.stage_energy>0.)
    mass=offer.mass_mode==1 ? static_cast<long double>(offer.stage_energy)*active/(2.L*offer.stage_amplitudes)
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
    if (!threadIdx.x) output[ix]={2u,unsigned(half>0.f),half};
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
  if (!threadIdx.x) output[ix]={bytes,1u,half};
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
