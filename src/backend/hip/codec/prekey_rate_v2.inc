// Data-only rate estimates. These scratch labels and offsets never enter a
// packet, its quality certificate, or either production key stream.

struct SharedRoutePitch {
  float real=0.f,stock=0.f;
};

struct RealRouteOffer {
  double direction, norm_lo, stage_energy;
  std::uint64_t stage_amplitudes;
};

SharedRoutePitch shared_route_pitch(RealRouteOffer offer,unsigned blocks,
                                   double norm,unsigned active,long double affine,
                                   NativeStructureCodec::Offer real_offer,unsigned amplitudes) {
  if (!active || !std::isfinite(norm) || !(norm>0.)) return {};
  SharedRoutePitch plan;
  if (!real_codec::real_dither_pitch(norm,active,real_offer,plan.real)) plan.real=0.f;

  const long double slots=static_cast<long double>(blocks)*amplitudes;
  const long double slot_energy=offer.stage_amplitudes
      ? static_cast<long double>(offer.stage_energy)*slots/offer.stage_amplitudes : 0.L;
  long double mass=norm;
  if (offer.stage_amplitudes && offer.stage_energy>0.)
    mass=slot_energy;
  const double target=std::min(std::nextafter(1.,0.),double(offer.direction*mass/norm));
  const auto stock_cap=std::min(static_cast<long double>(target)*norm*offer.norm_lo,
      (affine>0.L ? affine : static_cast<long double>(offer.direction))*norm+std::max(0.L,real_offer.credit));
  const auto support=static_cast<long double>(active);
  const auto moment=support/3.L+std::sqrt(19.L*4.L*support/45.L);
  if (stock_cap>0.L) normalize_bound(double(std::sqrt(stock_cap/moment)),plan.stock);
  return plan;
}

__device__ unsigned shared_label_rate(const unsigned* labels,native_bit_rate::Chunk* bit_rows,
                                      unsigned* bit_scratch,real::RicePlan* rice,unsigned* rice_extent) {
  native_bit_rate::quote_label_bytes(labels,bit_rows,bit_scratch);
  __syncthreads();
  const auto bits=bit_rows[blockIdx.x].bytes;
  return bits>real::batch_rice_min && bits<CS
      ? min(bits,real::rice_chunk_quote(labels,rice,rice_extent)) : bits;
}

__global__ __launch_bounds__(TPB) void shared_rate_v2_probe(const float2* source,
    SharedRoutePitch pitch,const pattern::ScreenEnergy* input,native_bit_rate::Chunk* bit_rows,
    compqsim::backend::hip::native_codec::detail::RealRouteChunk* output,
    unsigned amplitudes,unsigned chunks) {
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
  unsigned chunk=(5u*block+3u)%8u+8u*sample;
  if (chunks) chunk%=chunks;
  const std::size_t first=std::size_t(block)*amplitudes+std::size_t(chunk)*count;
  const bool dense=input[block].live==amplitudes;
  DGrid probe{sample ? 1306047253u : 815729377u,
              sample ? 413185561u : 795842697u,true,!stock || !dense,
              stock && dense ? dgrid_odd_zero : 0u};
  __shared__ unsigned words[count],bit_scratch[native_bit_rate::kQuoteScratchWords];
  __shared__ real::RicePlan rice[real::batch_rice_groups];
  __shared__ unsigned rice_extent;
  for (unsigned i=threadIdx.x;i<count;i+=TPB) {
    const auto coord=stock ? 2u*first+(kind-1u)*count+i : first+i;
    const auto x=stock && (coord&1u) ? 0.f : source[stock ? coord/2u : coord].x;
    words[i]=dgrid_word(x,2.f*half,probe,coord);
  }
  __syncthreads();
  // The deterministic Real carrier uses BIT/RZE. Generic also permits Rice.
  auto bytes=shared_label_rate(words,bit_rows,bit_scratch,rice,&rice_extent);
  // The Real carrier permits unmixed only for a block with no original zeros.
  if (!stock && dense) {
    __syncthreads();
    for (unsigned i=threadIdx.x;i<count;i+=TPB)
      if (words[i] && words[i]<0x800000u) --words[i];
    __syncthreads();
    bytes=min(bytes,shared_label_rate(words,bit_rows,bit_scratch,rice,&rice_extent));
  }
  if (!threadIdx.x) output[ix]={bytes,1u};
}

// Per-block form of the shared-rate choice: one block at a time, on the
// same capped estimates. A block with any imaginary component, no live
// scalars, or an invalid probe row never prefers Real; other blocks in
// the same window are judged independently.
inline bool block_prefers_real(const pattern::ScreenEnergy& row,
    const compqsim::backend::hip::native_codec::detail::RealRouteChunk* quotes,
    real::Geometry g) {
  constexpr auto samples=compqsim::backend::hip::native_codec::detail::real_route_samples;
  if (!row.live || row.imag != 0.) return false;
  const double scale=double(g.chunks)/double(samples);
  const unsigned stock_header=16u+2u*(2u*g.amplitudes/4096u);
  const std::uint64_t stock_cap=2ull*g.block_bytes;
  double real_est=g.header_bytes,stock_est=stock_header;
  for (unsigned j=0;j<samples;++j) {
    const auto* probe=quotes+3u*j;
    if (!probe[0].valid || !probe[1].valid || !probe[2].valid || probe[0].bytes>=CS) {
      return false;
    }
    real_est+=scale*probe[0].bytes;
    stock_est+=scale*(probe[1].bytes+probe[2].bytes);
  }
  const auto real_capped=std::min<std::uint64_t>(std::uint64_t(real_est),g.block_bytes);
  const auto stock_capped=std::min<std::uint64_t>(std::uint64_t(stock_est),stock_cap);
  // Compare the two estimates on a common scale. A one-bit-per-active-slot
  // Real preference can hide the entire actual benefit of a good stock grid.
  return real_capped && real_capped<stock_capped;
}


// The structure dispatcher shares one ordered screening pass between route
// selection and the template codec.
struct RealPrekeyRoute {
  using Chunk = native_codec::detail::RealRouteChunk;
  static constexpr auto records = native_codec::detail::real_route_records;

  RealPrekeyRoute(std::size_t count, hipStream_t queue, unsigned amplitudes)
      : queue(queue), amplitudes_(amplitudes), host_energy(count),
        quotes(count*records), host_quotes(count*records), energy_rows(count) {}

  static std::uint64_t device_bytes(std::size_t count) {
    return count * (records*sizeof(Chunk) + sizeof(pattern::ScreenEnergy));
  }

  // Independent device rows for the screen (previously aliased onto the
  // template proposal buffer, which later kernels overwrite): Real
  // nomination now runs after template nomination and must not read
  // rows another kernel has since replaced.
  void upload_energy(const std::vector<pattern::ScreenEnergy>& rows, unsigned blocks) {
    pinned::check(hipMemcpyAsync(energy_rows.data, rows.data(),
                                 blocks * sizeof(pattern::ScreenEnergy),
                                 hipMemcpyHostToDevice, queue));
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return count * (sizeof(pattern::ScreenEnergy)+records*sizeof(Chunk));
  }

  bool can_quote() const { return !host_energy.empty(); }

  struct Screen {
    Initial input{};
    bool maybe_viable = false;
    // Per-block rows (empty on the flag-only path): norm/imag/live/viable
    // per block, retained for per-block Real nomination.
    std::vector<pattern::ScreenEnergy> rows;
  };

  Screen screen(const float2* source, unsigned blocks, NativeStructureCodec::Offer offer,
                unsigned* flag, pattern::ScreenEnergy* energy) {
    if (!energy) pinned::check(hipMemsetAsync(flag,0,sizeof(unsigned),queue));
    pattern::launch_rejection_screen(source,blocks,offer.direction,offer.norm_lo,offer.norm_hi,flag,queue,energy,amplitudes_);
    pinned::check(hipGetLastError());
    unsigned viable = 0;
    if (energy) copy(host_energy.data(),energy,blocks);
    else copy(&viable,flag,1);
    pinned::check(hipStreamSynchronize(queue));
    Screen result;
    if (energy) {
      result.rows.assign(host_energy.begin(), host_energy.begin()+blocks);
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

  // Per-block Real nomination: same shared probe pitch as the former
  // whole-window quote, but each block's Real/Stock estimate is compared
  // on its own so one complex block cannot veto the others.
  std::vector<char> quote_per_block(const float2* source, unsigned blocks,
                                    NativeStructureCodec::Offer offer,
                                    Initial input, const pattern::ScreenEnergy* energy,
                                    native_bit_rate::Chunk* scratch) {
    // No purely-real live block: skip the probe launch entirely instead
    // of sampling blocks that can never take the Real route.
    bool any_pure_real=false;
    for (unsigned i=0;i<blocks && i<host_energy.size();++i)
      any_pure_real |= host_energy[i].live && host_energy[i].imag==0.;
    if (!any_pure_real) return std::vector<char>(blocks,0);
    const RealRouteOffer route_offer{offer.direction,offer.norm_lo,stage_energy,stage_amplitudes};
    const auto pitch=shared_route_pitch(route_offer,blocks,input.n,unsigned(input.active),stock_affine_direction,
                                        offer,amplitudes_);
    const dim3 samples(blocks*records);
    hipLaunchKernelGGL(shared_rate_v2_probe,samples,dim3(TPB),0,queue,
                       source,pitch,energy,scratch,quotes.data,amplitudes_,
                       real::geometry_for(amplitudes_).chunks);
    pinned::check(hipGetLastError());
    copy(host_quotes.data(),quotes.data,blocks*records);
    pinned::check(hipStreamSynchronize(queue));
    std::vector<char> selected(blocks,0);
    const auto g=real::geometry_for(amplitudes_);
    for (unsigned i=0;i<blocks;++i)
      selected[i]=block_prefers_real(host_energy[i],host_quotes.data()+std::size_t(i)*records,g);
    return selected;
  }

  double stage_energy=0.;
  std::uint64_t stage_amplitudes=0;
  long double stock_affine_direction=0.L;
  pinned::Device<pattern::ScreenEnergy> energy_rows;

 private:
  template<class T> void copy(T* host, const T* device, std::size_t count) const {
    pinned::check(hipMemcpyAsync(host,device,count*sizeof(T),hipMemcpyDeviceToHost,queue));
  }

  hipStream_t queue;
  unsigned amplitudes_;
  std::vector<pattern::ScreenEnergy> host_energy;
  pinned::Device<Chunk> quotes;
  std::vector<Chunk> host_quotes;
};
