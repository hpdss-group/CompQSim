// Data-only rate estimates. These scratch labels and offsets never enter a
// packet, its quality certificate, or either production key stream.
enum class RealBudgetRoute { kReal, kStock };

struct SharedRoutePitch {
  float real=0.f,stock=0.f;
};

struct RealRouteOffer {
  double direction, norm_lo, stage_energy;
  std::uint64_t stage_amplitudes;
};

SharedRoutePitch shared_route_pitch(RealRouteOffer offer,unsigned blocks,
                                   double norm,unsigned active,long double affine,
                                   NativeStructureCodec::Offer real_offer) {
  if (!active || !std::isfinite(norm) || !(norm>0.)) return {};
  SharedRoutePitch plan;
  if (!real_codec::real_dither_pitch(norm,active,real_offer,plan.real)) plan.real=0.f;

  const long double slots=static_cast<long double>(blocks)*kIn;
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
    compqsim::backend::hip::native_codec::detail::RealRouteChunk* output) {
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

RealBudgetRoute choose_shared_rate_v2(const pattern::ScreenEnergy* input,
    const compqsim::backend::hip::native_codec::detail::RealRouteChunk* quotes,unsigned blocks) {
  constexpr auto records=compqsim::backend::hip::native_codec::detail::real_route_records;
  constexpr auto samples=compqsim::backend::hip::native_codec::detail::real_route_samples;
  constexpr auto scale=real::kChunksPerBlock/samples;
  std::uint64_t real=0,stock=0;
  for (unsigned i=0;i<blocks;++i) {
    if (!input[i].live) continue;
    unsigned real_bytes=real::kNativeHeaderBytes;
    unsigned stock_bytes=pinned::kNativeHeaderBytes;
    for (unsigned j=0;j<samples;++j) {
      const auto* row=quotes+i*records+3u*j;
      if (!row[0].valid || !row[1].valid || !row[2].valid || row[0].bytes>=CS) {
        return RealBudgetRoute::kStock;
      }
      real_bytes+=scale*row[0].bytes;
      stock_bytes+=scale*(row[1].bytes+row[2].bytes);
    }
    real+=std::min(real_bytes,real::kBlockBytes);
    stock+=std::min(stock_bytes,pinned::kBlockBytes);
  }
  // Compare the two estimates on a common scale. A one-bit-per-active-slot
  // Real preference can hide the entire actual benefit of a good stock grid.
  if (real && real<stock) return RealBudgetRoute::kReal;
  return RealBudgetRoute::kStock;
}

// Screen only the immutable suffix of this group. Rate probes, credit and
// dither draws remain local to the window that is about to be encoded.
struct RealPrekeyRoute {
  using Chunk = native_codec::detail::RealRouteChunk;
  static constexpr auto records = native_codec::detail::real_route_records;

  static constexpr unsigned span = 16;
  using Moment = pattern::screen_detail::Moments;
  static constexpr unsigned tiles = pattern::screen_detail::kTiles;
  RealPrekeyRoute(std::size_t count, hipStream_t queue)
      : queue(queue), host_energy(span * count), rows(host_energy.size()),
        parts(host_energy.size() * tiles), quotes(count * records), host_quotes(count * records) {}

  static std::uint64_t device_bytes(std::size_t count) {
    return count * (records * sizeof(Chunk) +
                    span * (sizeof(pattern::ScreenEnergy) + tiles * sizeof(Moment)));
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return count * (span * sizeof(pattern::ScreenEnergy) + records * sizeof(Chunk));
  }

  const NativeInputStats* inputs() const { return host_energy.data() + first; }
  const Moment* partial() const { return parts.data + first * tiles; }
  void reset() { expected = nullptr; }

  void submit_screen(const float2* source, std::size_t count, NativeStructureCodec::Offer offer) {
    namespace detail = pattern::screen_detail;
    expected = source;
    next = 0;
    end = static_cast<unsigned>(std::min(host_energy.size(), count));
    hipLaunchKernelGGL(detail::screen, dim3(end, tiles), dim3(detail::kThreads), 0,
                       queue, source, parts.data);
    pinned::check(hipGetLastError());
    hipLaunchKernelGGL(detail::finish_screen, dim3(end), dim3(tiles), 0, queue,
                       parts.data, offer.direction, offer.norm_lo, offer.norm_hi, rows.data);
    pinned::check(hipGetLastError());
  }

  struct Screen {
    Initial input{};
    bool maybe_viable = false;
    bool impossible = false;
    bool dominant = true;
  };

  Screen screen(const float2* source, unsigned blocks, NativeStructureCodec::Offer offer,
                std::size_t consecutive) {
    if (!consecutive || source != expected || blocks > end - next)
      submit_screen(source, std::max(consecutive, std::size_t(blocks)), offer);
    if (!next) {
      copy(host_energy.data(), rows.data, end);
      pinned::check(hipStreamSynchronize(queue));
    }
    first = next;
    next += blocks;
    expected = source + std::size_t(blocks) * kIn;
    Screen result;
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& row = inputs()[i];
      result.input.n += row.norm;
      result.input.imaginary_bits |= row.imag;
      result.input.active += row.live;
      result.maybe_viable |= row.viable != 0;
      result.dominant &= row.dominant != 0;
      result.impossible |= !row.viable && row.norm > 0.;
    }
    return result;
  }

  RealBudgetRoute quote(const float2* source, unsigned blocks, NativeStructureCodec::Offer offer,
                        Initial input, native_bit_rate::Chunk* scratch) {
    const RealRouteOffer route_offer{offer.direction,offer.norm_lo,stage_energy,stage_amplitudes};
    const auto pitch=shared_route_pitch(route_offer,blocks,input.n,unsigned(input.active),stock_affine_direction,
                                        offer);
    // Only pay for the rate probe where either carrier can plausibly win.
    // The pitch comparison never changes the quality allowance.
    if (pitch.real > 0.f && pitch.stock > 0.f) {
      if (pitch.stock <= 2. * pitch.real) return RealBudgetRoute::kReal;
      if (pitch.stock >= 4. * pitch.real) return RealBudgetRoute::kStock;
    }
    static_assert(records<=pinned::kChunksPerBlock);
    const dim3 samples(blocks*records);
    hipLaunchKernelGGL(shared_rate_v2_probe,samples,dim3(TPB),0,queue,
                       source,pitch,rows.data+first,scratch,quotes.data);
    pinned::check(hipGetLastError());
    copy(host_quotes.data(),quotes.data,blocks*records);
    pinned::check(hipStreamSynchronize(queue));
    return choose_shared_rate_v2(inputs(),host_quotes.data(),blocks);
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
  pinned::Device<pattern::ScreenEnergy> rows;
  pinned::Device<Moment> parts;
  unsigned first = 0, next = 0, end = 0;
  const float2* expected = nullptr;
  pinned::Device<Chunk> quotes;
  std::vector<Chunk> host_quotes;
};
