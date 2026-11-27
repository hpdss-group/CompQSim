#include "backend/hip/native_pair_codec.hpp"
#include "backend/hip/planar_bound.hpp"
#include "compression/native_packet.hpp"
#include "backend/hip/native_pair_pfpl.hpp"
#include "backend/hip/native_pair_period.hpp"
#include "backend/hip/native_pair_rate.hpp"
#include "backend/hip/native_template_hip.hpp"
#include "compression/native_real_wire.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <fstream>
#include <stdexcept>

namespace compqsim::backend::hip {
namespace {
namespace pair = native_pair_pfpl;
namespace pinned = pfpl_relax_native;

bool enabled(const char* key) {
  const auto* value=std::getenv(key);
  return value && std::strcmp(value,"1")==0;
}

constexpr unsigned kPilotTiles = 8, kTiles = compression::kPairSpinors;
constexpr unsigned kIn = compression::kPairOriginalComplex;
constexpr unsigned kReps = kIn/2u;
constexpr unsigned kStride = compression::kPairRepresentativeOffset+pair::kStride;
static_assert(kStride % 8u == 0);

struct Moment { double q, mr, mi, e; };
struct Initial { double n; Moment m; std::uint64_t active; double imag_energy; };

__host__ __device__ Initial add(Initial a, Initial b) {
  return {a.n+b.n,{a.m.q+b.m.q,a.m.mr+b.m.mr,a.m.mi+b.m.mi,a.m.e+b.m.e},a.active+b.active,a.imag_energy+b.imag_energy};
}

__device__ void observe(Initial& data, float2 x, float2 q, bool measure_imag = false) {
  const double xr=x.x, xi=x.y, qr=q.x, qi=q.y;
  const double dr=xr-qr, di=xi-qi;
  data.n+=xr*xr+xi*xi;
  if (measure_imag) data.imag_energy+=xi*xi;
  data.m.q+=qr*qr+qi*qi;
  data.m.mr+=xr*qr+xi*qi;
  data.m.mi+=xr*qi-xi*qr;
  data.m.e+=dr*dr+di*di;
  data.active+=unsigned(x.x!=0.f)+unsigned(x.y!=0.f);
  return;
}

#include "backend/hip/pair_direction_kernels.inc"

struct PacketHeader {
  std::uint64_t magic;
  std::uint32_t source_complex;
  std::uint16_t bit, version;
  std::uint32_t nested, reserved;
};
static_assert(sizeof(PacketHeader)==compression::kPairHeaderBytes);

__device__ void reconstruct(Spinor v, float2 a, float2& x, float2& y) {
  x=make_float2(v.x*a.x,v.x*a.y);
  y=make_float2(v.yr*a.x-v.yi*a.y,v.yr*a.y+v.yi*a.x);
  return;
}

__global__ void measure_selected(const float2* x, const SpinorCode* codes, unsigned bit,
    const float2* reps, const unsigned* labels, float bound, const pair::Chunk* sizes,
    const pair::Block* blocks, Initial* output, bool measure_imag) {
  const auto tile=blockIdx.x;
  const unsigned p=tile*kPairs+threadIdx.x;
  const auto i=expand(p,bit);
  __shared__ Spinor v;
  __shared__ Initial moments[kPairs];
  if (!threadIdx.x) v=from_code(codes[tile]);
  __syncthreads();
  float2 a=reps[p];
  if (labels) {
    if (blocks) {
      auto* raw=reinterpret_cast<const float*>(reps);
      a=make_float2(pair::accepted_scalar(raw,labels,sizes,blocks,2u*p,bound),
                    pair::accepted_scalar(raw,labels,sizes,blocks,2u*p+1u,bound));
    } else {
      a=make_float2(pinned::decode_label(labels[2u*p],bound),
                    pinned::decode_label(labels[2u*p+1u],bound));
    }
  }
  float2 q,r;
  reconstruct(v,a,q,r);
  Initial result{};
  observe(result,x[i],q,measure_imag);
  observe(result,x[i|(1u<<bit)],r,measure_imag);
  moments[threadIdx.x]=result;
  __syncthreads();
  for (unsigned stride=kPairs/2;stride;stride/=2u) {
    if (threadIdx.x<stride) moments[threadIdx.x]=add(moments[threadIdx.x],moments[threadIdx.x+stride]);
    __syncthreads();
  }
  if (!threadIdx.x) output[tile]=moments[0];
  return;
}

__global__ void scale_representatives(float2* coefficients,unsigned count,float gain) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i<count) {
    auto a=coefficients[i];
    coefficients[i]=make_float2(a.x*gain,a.y*gain);
  }
  return;
}

__global__ void reduce_block_moments(const Initial* tiles, Initial* blocks) {
  __shared__ Initial sums[128];
  const unsigned lane=threadIdx.x;
  Initial local{};
  for (unsigned i=lane;i<kTiles;i+=128u) local=add(local,tiles[blockIdx.x*kTiles+i]);
  sums[lane]=local;
  __syncthreads();
  for (unsigned stride=64u;stride;stride/=2u) {
    if (lane<stride) sums[lane]=add(sums[lane],sums[lane+stride]);
    __syncthreads();
  }
  if (!lane) blocks[blockIdx.x]=sums[0];
  return;
}

__global__ void pack_outer(const SpinorCode* spinors,const byte* inner,const pair::Block* sizes,
                           const std::uint16_t* periods,unsigned bit,byte* output) {
  const auto block=blockIdx.x;
  if (sizes[block].kind!=pair::native_block) return;
  auto* packet=output+std::size_t(block)*kStride;
  const auto n=sizes[block].stored;
  const unsigned period=periods ? periods[block] : kTiles;
  const bool compact=period<kTiles;
  if (!threadIdx.x) *reinterpret_cast<PacketHeader*>(packet)={
      compression::kPairMagic,kIn,std::uint16_t(bit),
      std::uint16_t(compact ? compression::kPairPeriodicVersion : compression::kPairVersion),
      n,compact ? period : 0u};
  auto* fields=reinterpret_cast<SpinorCode*>(packet+compression::kPairHeaderBytes);
  for (unsigned i=threadIdx.x;i<period;i+=blockDim.x) fields[i]=spinors[block*kTiles+i];
  const auto offset=compression::pair_representative_offset(period);
  for (unsigned i=threadIdx.x;i<n;i+=blockDim.x)
    packet[offset+i]=inner[std::size_t(block)*pair::kStride+i];
  return;
}

struct Reload { const byte* packet; unsigned length; float bound; float2* output; bool real_gain = false; };

__global__ void inspect_reload(const Reload* items, unsigned count, float* reps,
    pair::DecodeItem* decoded, unsigned* bits, unsigned* failures) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  const auto v=items[i];
  const bool valid=compression::pair_packet_valid(v.packet,v.length,__float_as_uint(v.bound));
  if (!valid) atomicAdd(failures,1u);
  const unsigned period=valid ? compression::pair_descriptor_period(v.packet,v.length) : 0u;
  const auto offset=unsigned(compression::pair_representative_offset(period));
  bits[i]=valid ? (period<<16u)|unsigned(compression::native_packet_le(v.packet+12u,2u)) : kBits;
  decoded[i]={valid ? v.packet+offset : nullptr,
              reps+std::size_t(i)*pair::kBlockScalars,
              valid ? pair::Block{v.length-offset,pair::native_block} :
                      pair::Block{0u,pair::zero_block},v.bound};
  return;
}

__global__ void scatter_pairs(const Reload* items,const unsigned* bits,const float2* representatives) {
  const unsigned tile=blockIdx.x, block=tile/kTiles;
  const auto selection=bits[block];
  const unsigned bit=selection&0xffffu, period=selection>>16u;
  if (bit>=kBits) return;
  const auto* fields=reinterpret_cast<const SpinorCode*>(items[block].packet+compression::kPairHeaderBytes);
  __shared__ Spinor v;
  if (!threadIdx.x) v=from_code(fields[tile&(period-1u)]);
  __syncthreads();
  const unsigned p=tile*kPairs+threadIdx.x;
  const unsigned i=expand(p%kReps,bit);
  float2 q,r;
  reconstruct(v,representatives[p],q,r);
  auto* output=items[block].output;
  output[i]=q;
  output[i|(1u<<bit)]=r;
  return;
}

compression::BlockQuality quality(Initial input) {
  compression::BlockQuality out;
  auto& m=out.moments;
  m={input.n,input.m.q,input.m.mr,input.m.mi,input.m.e,0};
  if (m.n>0.) {
    const std::complex<double> overlap{m.d_re,m.d_im};
    out.projection=overlap/m.n;
    out.residual=std::max(0.,m.e-std::norm(overlap-m.n)/m.n);
    out.residual_overlap=overlap-out.projection*m.n;
  }
  return out;
}

// The common coefficient one gives an additive bound for projected windows.
// Stock PFPL windows still participate in the outer measured stage gate.
double distortion(Initial m) { return m.m.q>0. ? m.m.e/m.m.q : INFINITY; }
bool accepts(Initial m,NativePairCodec::Offer offer) {
  return distortion(m)<=offer.direction && m.m.q>=offer.norm_lo*m.n && m.m.q<=offer.norm_hi*m.n;
}

unsigned quoted_nested(const native_pair_rate::Chunk* chunks,unsigned count) {
  unsigned length=16u+2u*count, live=0u;
  for (unsigned i=0;i<count;++i) {
    length+=chunks[i].bytes;
    live|=chunks[i].live;
  }
  if (!live) return 0u;
  return length+pinned::kParameterBytes < count*CS ? length : count*CS;
}
#include "backend/hip/native_template_engine.inc"
#include "backend/hip/native_real_wire.inc"

}  // namespace

struct NativePairCodec::Impl {
  std::unique_ptr<TemplateEngine> templates;
  Impl(std::size_t count,hipStream_t queue) : count(count), queue(queue),
    reps(count*kReps), labels(count*pair::kBlockScalars), spinors(count*kTiles),
    totals(count*kTiles), reduced(count), pilot(count*kPilotTiles*kBits), chunks(count*pair::kChunksPerBlock),
    sizes(count), scratch(count*pair::kBlockBytes), nested(count*pair::kStride), packets(count*kStride),
    reload(count), decode_items(count), bits(count), failures(1), periods(count),
    quotes(rate_guard || real_enabled || lowrank_front ? count*pinned::kChunksPerBlock : 0),
    host_totals(count), host_pilot(count*kPilotTiles*kBits), host_sizes(count), host_reload(count),
    host_periods(count,kTiles), host_quotes(rate_guard || real_enabled || lowrank_front ? count*pinned::kChunksPerBlock : 0),
    expected(count), results(count) {}

  template<class T> void get(T* host,const T* device,std::size_t n) const {
    pinned::check(hipMemcpyAsync(host,device,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }
  void wait() const { pinned::check(hipStreamSynchronize(queue)); }

  const std::size_t count;
  hipStream_t queue;
  bool paced=enabled("COMPQSIM_PAIR_PACING");
  bool center=enabled("COMPQSIM_PAIR_CENTER");
  bool compact_descriptors=enabled("COMPQSIM_PAIR_PERIOD");
  bool rate_guard=enabled("COMPQSIM_PAIR_RATE");
  const bool lowrank_front=enabled("COMPQSIM_LOWRANK_FRONT");
  const bool real_enabled=enabled("COMPQSIM_REAL_WIRE");
  const bool real_direct=real_enabled && enabled("COMPQSIM_REAL_WIRE_DIRECT");
  const bool real_joint=real_direct && enabled("COMPQSIM_REAL_WIRE_JOINT");
  const bool real_gain=real_direct && enabled("COMPQSIM_REAL_WIRE_GAIN");
  const bool real_grid_after_single = enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI_AFTER_SINGLE");
  const bool real_grid_multi = real_grid_after_single || enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI");
  std::unique_ptr<real_codec::LocalGridWorkspace> real_local_grid =
      real_direct && (real_grid_multi || enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID"))
      ? std::make_unique<real_codec::LocalGridWorkspace>(
            real_grid_multi ? real_codec::max_local_grid_blocks : 1u) : nullptr;
  const bool real_gain_audit=real_gain && enabled("COMPQSIM_REAL_GAIN_AUDIT");
  const bool real_local_raw=real_direct && enabled("COMPQSIM_REAL_WIRE_LOCAL_RAW");
  const bool real_preview=real_enabled && (real_direct || enabled("COMPQSIM_REAL_WIRE_PREVIEW"));
  std::uint64_t real_stock_quote = 0;
  std::uint64_t real_source_active = 0;
  double real_source_n = 0., real_source_imag = 0.;
  real_codec::Stats real_stats;
  Offer offer{0.,1.,1.};
  pinned::Device<float2> reps;
  pinned::Device<unsigned> labels;
  pinned::Device<SpinorCode> spinors;
  pinned::Device<Initial> totals,reduced;
  pinned::Device<double> pilot;
  pinned::Device<pair::Chunk> chunks;
  pinned::Device<pair::Block> sizes;
  pinned::Device<byte> scratch,nested,packets;
  pinned::Device<Reload> reload;
  pinned::Device<pair::DecodeItem> decode_items;
  pinned::Device<unsigned> bits,failures;
  pinned::Device<std::uint16_t> periods;
  pinned::Device<native_pair_rate::Chunk> quotes;
  std::vector<Initial> host_totals;
  std::vector<double> host_pilot;
  std::vector<pair::Block> host_sizes;
  std::vector<Reload> host_reload;
  std::vector<std::uint16_t> host_periods;
  std::vector<native_pair_rate::Chunk> host_quotes;
  std::vector<unsigned> expected;
  std::vector<PlanarEncodeResult> results;
  unsigned tried=0, kept=0, projected=0, norm_fits=0, quant_probes=0, centered=0;
  unsigned shape_fallback=0, quality_fallback=0, wire_fallback=0, rate_fallback=0, limited=0;
  unsigned periodic=0;
  unsigned axes[kBits]{};
  double work_ms=0.,fallback_ms=0.;
  std::uint64_t stored=0, directions=0;
};

NativePairCodec::NativePairCodec(std::size_t capacity,hipStream_t stream)
    : impl_(std::make_unique<Impl>(capacity,stream)) {
  if (enabled("COMPQSIM_INDEX_TEMPLATE"))
    impl_->templates=std::make_unique<TemplateEngine>(capacity,stream);
}
NativePairCodec::~NativePairCodec()=default;

std::uint64_t NativePairCodec::device_bytes(std::size_t count) {
  const bool multi = enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI") ||
      enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI_AFTER_SINGLE");
  const auto grid_capacity = multi ? real_codec::max_local_grid_blocks :
      unsigned(enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID"));
  return real_codec::LocalGridWorkspace::device_bytes(grid_capacity) +
      (enabled("COMPQSIM_INDEX_TEMPLATE") ? TemplateEngine::device_bytes(count) : 0u) +
      count*(2*pair::kBlockBytes+kTiles*(sizeof(SpinorCode)+sizeof(Initial))+sizeof(Initial)+
                 kPilotTiles*kBits*sizeof(double)+pair::kChunksPerBlock*sizeof(pair::Chunk)+sizeof(pair::Block)+
                 pair::kBlockBytes+pair::kStride+kStride+sizeof(Reload)+sizeof(pair::DecodeItem)+sizeof(unsigned)+
                 sizeof(std::uint16_t)+(enabled("COMPQSIM_PAIR_RATE") || enabled("COMPQSIM_REAL_WIRE") || enabled("COMPQSIM_LOWRANK_FRONT") ?
                  pinned::kChunksPerBlock*sizeof(native_pair_rate::Chunk) : 0u))+
      sizeof(unsigned);
}
std::uint64_t NativePairCodec::host_bytes(std::size_t count) {
  return (enabled("COMPQSIM_INDEX_TEMPLATE") ? TemplateEngine::host_bytes(count) : 0u) +
      sizeof(Impl)+count*(sizeof(Initial)+kPilotTiles*kBits*sizeof(double)+sizeof(pair::Block)+
                            sizeof(Reload)+sizeof(PlanarEncodeResult)+sizeof(std::uint16_t)+sizeof(unsigned)+
                            (enabled("COMPQSIM_PAIR_RATE") || enabled("COMPQSIM_REAL_WIRE") || enabled("COMPQSIM_LOWRANK_FRONT") ? pinned::kChunksPerBlock*sizeof(native_pair_rate::Chunk) : 0u));
}
void NativePairCodec::quote_lowrank_stock(const std::vector<ConstComplexView>& views,
    const unsigned char* eligible,double stock_bound,std::size_t* prices) {
  auto& p=*impl_;
  if (!p.lowrank_front || views.size()>p.count)
    throw std::logic_error("compqsim: invalid low-rank stock quote extent");
  std::fill_n(prices,views.size(),std::size_t{0});
  float bound=0.f;
  if (!normalize_bound(stock_bound,bound)) return;
  constexpr auto chunks=pinned::kChunksPerBlock;
  for (std::size_t i=0;i<views.size();++i) {
    if (!eligible[i]) continue;
    hipLaunchKernelGGL(native_pair_rate::quote_chunks,dim3(chunks),dim3(TPB),0,p.queue,
                       reinterpret_cast<const float*>(views[i].aos),nullptr,bound,p.quotes.data+i*chunks);
  }
  pinned::check(hipGetLastError());
  p.get(p.host_quotes.data(),p.quotes.data,views.size()*chunks);
  p.wait();
  for (std::size_t i=0;i<views.size();++i) {
    if (!eligible[i]) continue;
    const auto* first=p.host_quotes.data()+i*chunks;
    if (std::any_of(first,first+chunks,[](const auto& c) { return c.live>1; })) continue;
    const auto bytes=quoted_nested(first,chunks);
    prices[i]=pinned::kEnvelopeBytes+bytes+
        (bytes && bytes!=pinned::kBlockBytes ? pinned::kParameterBytes : 0u);
  }
}

void NativePairCodec::configure(Offer offer, std::size_t stage) {
  impl_->offer=offer;
  if (impl_->templates) impl_->templates->stage=stage;
}

bool NativePairCodec::encode_batch(const std::vector<ConstComplexView>& views,double stock_bound,const BlockId* ids) {
  auto& p = *impl_;
  if (p.real_preview) {
    p.real_stock_quote = 0;
    p.real_source_n = p.real_source_imag = 0.;
    p.real_source_active = 0;
  }
  const bool incumbent = encode_direction_batch(views, stock_bound, ids);
  if (!p.real_enabled || !(p.offer.direction > 0.)) return incumbent;
  if (incumbent && std::any_of(p.results.begin(), p.results.begin() + views.size(), [](const auto& block) {
        return block.meta.codec == compression::kCodecTemplate;
      })) return true;
  return real_codec::encode(p, views.front().aos, unsigned(views.size()), stock_bound, incumbent) || incumbent;
}

bool NativePairCodec::encode_direction_batch(const std::vector<ConstComplexView>& views,double stock_bound,const BlockId* ids) {
  auto& p=*impl_;
  if (!(p.offer.direction>0.)) return false;
  if (views.empty() || views.size()>p.count || !views.front().aos)
    throw std::invalid_argument("compqsim: invalid pair views");
  for (std::size_t i=0;i<views.size();++i)
    if (views[i].aos!=views.front().aos+i*kIn)
      throw std::invalid_argument("compqsim: pair views must be contiguous b16");
  ++p.tried;
  const auto start=std::chrono::steady_clock::now();
  const auto time=[&] {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  };
  const auto reject=[&](unsigned& reason) {
    ++reason;
    p.fallback_ms+=time();
    return false;
  };
  const auto blocks=unsigned(views.size()), tiles=blocks*kTiles, samples=blocks*kPilotTiles;
  const auto* source=views.front().aos;
  if (p.templates && p.templates->encode(source,blocks,p.offer,stock_bound,p.results,ids)) {
    ++p.kept;
    p.results[0].stats.compress_ms = time();
    p.work_ms += p.results[0].stats.compress_ms;
    for (unsigned i=0;i<blocks;++i) p.stored += p.results[i].meta.payload_len;
    return true;
  }
  hipLaunchKernelGGL((pair_model<false>),dim3(samples,kBits),dim3(kPairs),0,p.queue,
                     source,0u,p.pilot.data,nullptr,nullptr);
  pinned::check(hipGetLastError());
  p.get(p.host_pilot.data(),p.pilot.data,samples*kBits);
  p.wait();
  unsigned bit=0;
  double best_loss=INFINITY;
  for (unsigned i=0;i<kBits;++i) {
    double estimate=0.;
    for (unsigned j=0;j<samples;++j) estimate+=p.host_pilot[std::size_t(i)*samples+j];
    if (estimate<best_loss) {
      best_loss=estimate;
      bit=i;
    }
  }
  hipLaunchKernelGGL((pair_model<true>),dim3(tiles),dim3(kPairs),0,p.queue,
                     source,bit,nullptr,p.spinors.data,p.reps.data);
  pinned::check(hipGetLastError());
  const auto measure=[&](float bound,bool packed) {
    hipLaunchKernelGGL(measure_selected,dim3(tiles),dim3(kPairs),0,p.queue,source,p.spinors.data,bit,p.reps.data,
                       bound>0.f ? p.labels.data : nullptr,bound,packed ? p.chunks.data : nullptr,
                       packed ? p.sizes.data : nullptr,p.totals.data,
                       p.real_enabled && (!p.real_preview || p.real_source_n == 0.));
    hipLaunchKernelGGL(reduce_block_moments,dim3(blocks),dim3(128),0,p.queue,p.totals.data,p.reduced.data);
    pinned::check(hipGetLastError());
    p.get(p.host_totals.data(),p.reduced.data,blocks);
    p.wait();
    Initial sum{};
    for (unsigned i=0;i<blocks;++i) sum=add(sum,p.host_totals[i]);
    return sum;
  };
  auto projected=measure(0.f,false);
  if (p.real_preview) {
    p.real_source_n = projected.n;
    p.real_source_imag = projected.imag_energy;
    p.real_source_active = projected.active;
  }
  auto offer=p.offer;
  if (p.paced && projected.n>0.) {
    // A first-run rate scale from the live support and configured resolution.
    // The cell model sets a proposal, while exact expanded moments still
    // enforce the chosen direction and norm limits before commit.
    const double native_scale=projected.active*stock_bound*stock_bound/(3.*projected.n);
    if (native_scale<offer.direction) {
      ++p.limited;
      offer.direction=native_scale;
    }
  }
  const double ratio=projected.m.q/projected.n;
  const double re=projected.m.mr-projected.m.q;
  const double orthogonal=std::max(0.,(projected.m.e-(re*re+projected.m.mi*projected.m.mi)/
                                                  projected.m.q)/projected.n);
  if (!(projected.n>0. && projected.m.q>0. && orthogonal<offer.direction))
    return reject(p.shape_fallback);
  ++p.projected;
  if (ratio<offer.norm_lo || ratio>offer.norm_hi) {
    const float gain=float(std::sqrt((.5*(1.+std::clamp(ratio,offer.norm_lo,offer.norm_hi)))/ratio));
    hipLaunchKernelGGL(scale_representatives,dim3((blocks*kReps+255u)/256u),dim3(256),0,p.queue,
                       p.reps.data,blocks*kReps,gain);
    pinned::check(hipGetLastError());
    projected=measure(0.f,false);
    ++p.norm_fits;
  }
  const double remaining=offer.direction*projected.m.q-projected.m.e;
  if (!(remaining>0.)) return reject(p.shape_fallback);
  const std::size_t scalars=std::size_t(blocks)*pair::kBlockScalars;
  const auto* compact=reinterpret_cast<const float*>(p.reps.data);
  const auto preview=[&](float bound) {
    ++p.quant_probes;
    pinned::generate_labels(compact,scalars,bound,p.labels.data,p.queue);
    return measure(bound,false);
  };
  float bound=float(.97*std::sqrt(3.*remaining/scalars)), best=0.f;
  Initial best_quality{};
  for (unsigned i=0;i<5u && bound>=FLT_MIN;++i) {
    const auto value=preview(bound);
    const double projected_error=(value.m.e-projected.m.e)/remaining;
    if (accepts(value,offer)) {
      if (bound>best) { best=bound; best_quality=value; }
      if (projected_error>.985) break;
    }
    const auto next=float(bound*std::sqrt(.985/std::clamp(projected_error,.0625,16.)));
    bound=accepts(value,offer) || projected_error>1. ? next : std::min(next,bound*.75f);
  }
  if (!(best>0.f)) return reject(p.quality_fallback);
  // A positive or negative radial drift can consume the next stock
  // forecast's allowance even when this window passes. Recenter only when
  // the measured drift exceeds the current directional spending limit.
  // Transform the grid along with the coefficients and recheck FP32 output
  // moments after the normal packet decision.
  const auto signed_drift=std::log(best_quality.m.q/best_quality.n);
  if (p.center && std::abs(signed_drift)>offer.direction) {
    const auto gain=float(std::exp(-.5*signed_drift));
    hipLaunchKernelGGL(scale_representatives,dim3((blocks*kReps+255u)/256u),dim3(256),0,p.queue,
                       p.reps.data,blocks*kReps,gain);
    pinned::check(hipGetLastError());
    best*=gain;
    ++p.centered;
  }
  // The native BIT/RZE stream is produced once. Its raw-chunk decisions are
  // applied directly to the known labels before collecting the final moments.
  pinned::generate_labels(compact,scalars,best,p.labels.data,p.queue);
  if (p.compact_descriptors) {
    compq_pair::launch_spinor_periods(p.spinors.data,blocks,p.periods.data,p.queue);
    p.get(p.host_periods.data(),p.periods.data,blocks);
  }
  if (p.rate_guard) {
    float normalized_bound=0.f;
    if (!normalize_bound(stock_bound,normalized_bound)) return reject(p.rate_fallback);
    const auto quote=[&](const float* data,const unsigned* labels,float step,unsigned chunks_per_block) {
      const unsigned chunks=blocks*chunks_per_block;
      hipLaunchKernelGGL(native_pair_rate::quote_chunks,dim3(chunks),dim3(TPB),0,p.queue,
                         data,labels,step,p.quotes.data);
      pinned::check(hipGetLastError());
      p.get(p.host_quotes.data(),p.quotes.data,chunks);
      p.wait();
    };
    constexpr auto frame=pinned::kEnvelopeBytes;
    constexpr auto params=pinned::kParameterBytes;
    std::uint64_t candidate=0, stock=0;
    quote(compact,p.labels.data,best,pair::kChunksPerBlock);
    for (unsigned i=0;i<blocks;++i) {
      const auto quoted=quoted_nested(p.host_quotes.data()+i*pair::kChunksPerBlock,pair::kChunksPerBlock);
      p.expected[i]=quoted;
      if (quoted==pair::kBlockBytes) return reject(p.wire_fallback);
      candidate+=frame+(quoted ? params+compression::pair_representative_offset(p.host_periods[i])+quoted : 0u);
    }
    quote(reinterpret_cast<const float*>(source),nullptr,normalized_bound,pinned::kChunksPerBlock);
    if (std::any_of(p.host_quotes.begin(),p.host_quotes.begin()+blocks*pinned::kChunksPerBlock,
                    [](auto chunk) { return chunk.live>1u; })) {
      if (p.real_preview) p.real_stock_quote = real_codec::invalid_stock_quote;
      return reject(p.rate_fallback);
    }
    for (unsigned i=0;i<blocks;++i) {
      const auto quoted=quoted_nested(p.host_quotes.data()+i*pinned::kChunksPerBlock,pinned::kChunksPerBlock);
      stock+=frame+quoted+(quoted && quoted!=pinned::kBlockBytes ? params : 0u);
    }
    if (p.real_preview) p.real_stock_quote = stock;
    if (candidate>=stock) return reject(p.rate_fallback);
  }
  pair::pack_labels(compact,p.labels.data,blocks,best,p.scratch.data,p.chunks.data,p.sizes.data,p.nested.data,p.queue);
  const auto selected=measure(best,true);
  p.get(p.host_sizes.data(),p.sizes.data,blocks);
  p.wait();
  if (p.rate_guard)
    for (unsigned i=0;i<blocks;++i)
      if (p.expected[i]!=p.host_sizes[i].stored)
        throw std::runtime_error("compqsim: pair byte quote disagrees with BIT/RZE packet");
  if (!accepts(selected,offer)) return reject(p.wire_fallback);
  for (unsigned i=0;i<blocks;++i)
    if (p.host_sizes[i].kind!=pair::native_block && !(p.host_sizes[i].kind==pair::zero_block && p.host_totals[i].n==0.))
      return reject(p.wire_fallback);
  hipLaunchKernelGGL(pack_outer,dim3(blocks),dim3(256),0,p.queue,
                     p.spinors.data,p.nested.data,p.sizes.data,p.compact_descriptors ? p.periods.data : nullptr,
                     bit,p.packets.data);
  pinned::check(hipGetLastError());
  p.wait();
  const auto elapsed=time();
  ++p.kept;
  ++p.axes[bit];
  p.work_ms+=elapsed;
  for (unsigned i=0;i<blocks;++i) {
    auto& out=p.results[i];
    out={};
    out.meta.layout=compression::PayloadLayout::kAoS;
    out.meta.amplitude_count=kIn;
    if (p.host_sizes[i].kind==pair::zero_block) {
      out.meta.codec=compression::kCodecZero;
      out.meta.params=compression::ZeroParams{};
    } else {
      out.meta.codec=compression::kCodecPair;
      const auto period=p.host_periods[i];
      out.meta.payload_len=unsigned(compression::pair_representative_offset(period))+p.host_sizes[i].stored;
      out.meta.params=compression::InterleavedParams{double(best)};
      out.device_payload=p.packets.data+std::size_t(i)*kStride;
      out.quality=quality(p.host_totals[i]);
      out.stats.native_compress_calls=1;
      out.stats.native_streams=1;
      p.periodic+=period<kTiles;
      p.directions+=4u*period;
    }
    out.stats.prepared_quality=true;
    out.stats.compress_ms=i==0 ? elapsed : 0.;
    p.stored+=out.meta.payload_len;
  }
  return true;
}

const PlanarEncodeResult& NativePairCodec::at(std::size_t index) const {
  return impl_->results.at(index);
}

void NativePairCodec::decode(const NativeDecodeItem* items,std::size_t count) {
  auto& p=*impl_;
  if (!count || count>p.count) throw std::invalid_argument("compqsim: invalid pair reload batch");
  if (compression::is_real_projection_codec(items[0].meta->codec)) {
    real_codec::decode(p, items, unsigned(count));
    return;
  }
  if (items[0].meta->codec == compression::kCodecTemplate) {
    if (!p.templates) throw std::runtime_error("compqsim: template runtime is disabled");
    p.templates->decode(items,count);
    return;
  }
  for (std::size_t i=0;i<count;++i) {
    const auto& item=items[i];
    p.host_reload[i]={static_cast<const byte*>(item.device_payload),item.meta->payload_len,
        float(std::get<compression::InterleavedParams>(item.meta->params).error_bound),item.output.aos};
  }
  pinned::check(hipMemcpyAsync(p.reload.data,p.host_reload.data(),count*sizeof(Reload),hipMemcpyHostToDevice,p.queue));
  pinned::check(hipMemsetAsync(p.failures.data,0,sizeof(unsigned),p.queue));
  auto* rep=reinterpret_cast<float*>(p.reps.data);
  hipLaunchKernelGGL(inspect_reload,dim3((count+127u)/128u),dim3(128),0,p.queue,
                     p.reload.data,unsigned(count),rep,p.decode_items.data,p.bits.data,p.failures.data);
  pinned::check(hipGetLastError());
  pair::decode(p.decode_items.data,unsigned(count),p.failures.data,p.queue);
  hipLaunchKernelGGL(scatter_pairs,dim3(count*kTiles),dim3(kPairs),0,p.queue,
                     p.reload.data,p.bits.data,p.reps.data);
  pinned::check(hipGetLastError());
  unsigned failures=0;
  p.get(&failures,p.failures.data,1);
  p.wait();
  if (failures) throw std::runtime_error("compqsim: pair packet failed normal reload");
}

void NativePairCodec::report_trial() {
  auto& p=*impl_;
  if (p.templates) p.templates->report();
  real_codec::report(p.real_stats);
  if (!p.tried) return;
  std::fprintf(stderr,"PAIR_ENCODE windows=%u kept=%u projected=%u norm=%u centered=%u probes=%u shape_fallback=%u "
      "quality_fallback=%u wire_fallback=%u rate_fallback=%u model_limited=%u periodic=%u direction_bytes=%llu payload=%llu "
      "pair_ms=%.6f fallback_ms=%.6f validation_decodes=0 axes=",
      p.tried,p.kept,p.projected,p.norm_fits,p.centered,p.quant_probes,p.shape_fallback,p.quality_fallback,p.wire_fallback,
      p.rate_fallback,p.limited,p.periodic,static_cast<unsigned long long>(p.directions),
      static_cast<unsigned long long>(p.stored),p.work_ms,p.fallback_ms);
  for (unsigned i=0;i<kBits;++i) std::fprintf(stderr,"%s%u",i?",":"",p.axes[i]);
  std::fputc('\n',stderr);
  p.tried=p.kept=p.projected=p.norm_fits=p.quant_probes=p.centered=0;
  p.shape_fallback=p.quality_fallback=p.wire_fallback=p.rate_fallback=0;
  p.limited=0;
  std::fill(std::begin(p.axes),std::end(p.axes),0u);
  p.work_ms=p.fallback_ms=0.;
  p.stored=p.directions=0;
  p.periodic=0;
}

}  // namespace compqsim::backend::hip
