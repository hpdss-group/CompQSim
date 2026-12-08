#include "backend/hip/native_pair_codec.hpp"
#include "backend/hip/planar_bound.hpp"
#include "compression/native_packet.hpp"
#include "backend/hip/native_pair_pfpl.hpp"
#include "backend/hip/native_pair_period.hpp"
#include "backend/hip/native_pair_rate.hpp"
#include "backend/hip/native_template_hip.hpp"
#include "compression/native_real_wire.hpp"
#include "communication/wire_format.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <fstream>
#include <cerrno>
#include <sys/random.h>
#include <stdexcept>
#include <string>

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
    const pair::Block* blocks, Initial* output, bool measure_imag, bool measure_output_imag) {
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
  if (measure_output_imag) {
    // The input imaginary energy has already been cached for this window.
    result.imag_energy=double(q.y)*q.y+double(r.y)*r.y;
  }
  moments[threadIdx.x]=result;
  __syncthreads();
  for (unsigned stride=kPairs/2;stride;stride/=2u) {
    if (threadIdx.x<stride) moments[threadIdx.x]=add(moments[threadIdx.x],moments[threadIdx.x+stride]);
    __syncthreads();
  }
  if (!threadIdx.x) output[tile]=moments[0];
  return;
}


__global__ void pair_ablation_source_moments(const float2* source, Initial* blocks) {
  __shared__ Initial sums[256];
  const unsigned lane=threadIdx.x;
  const auto* x=source+std::size_t(blockIdx.x)*kIn;
  Initial data{};
  for (unsigned i=lane;i<kIn;i+=256u) observe(data,x[i],x[i],true);
  sums[lane]=data;
  __syncthreads();
  for (unsigned stride=128u;stride;stride/=2u) {
    if (lane<stride) sums[lane]=add(sums[lane],sums[lane+stride]);
    __syncthreads();
  }
  if (lane==0) blocks[blockIdx.x]=sums[0];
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

using Reload=pair::RealDecodeItem;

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

struct ParallelRealReload {
  hipStream_t queue = nullptr;
  hipEvent_t ready = nullptr;
  Reload* descriptors = nullptr;
  unsigned* failures = nullptr;
  bool active = false;

  explicit ParallelRealReload(std::size_t capacity) {
    try {
      pinned::check(hipStreamCreateWithFlags(&queue, hipStreamNonBlocking));
      pinned::check(hipEventCreateWithFlags(&ready, hipEventDisableTiming));
      void* metadata = nullptr;
      pinned::check(hipHostMalloc(&metadata, capacity * sizeof(Reload) + sizeof(unsigned),
                                  hipHostMallocDefault));
      descriptors = static_cast<Reload*>(metadata);
      failures = reinterpret_cast<unsigned*>(descriptors + capacity);
    } catch (...) {
      release();
      throw;
    }
  }
  ~ParallelRealReload() { release(); }
  void release() noexcept {
    if (queue) static_cast<void>(hipStreamSynchronize(queue));
    if (descriptors) static_cast<void>(hipHostFree(descriptors));
    if (ready) static_cast<void>(hipEventDestroy(ready));
    if (queue) static_cast<void>(hipStreamDestroy(queue));
  }
};

struct NativePairCodec::Impl {
  std::unique_ptr<TemplateEngine> templates;
  std::unique_ptr<ParallelRealReload> parallel_reload;
  Impl(std::size_t count,hipStream_t queue) : count(count), queue(queue),
    reps(count*kReps), labels(count*pair::kBlockScalars),
    spinors(direction_ablated ? 0 : count*kTiles), totals(direction_ablated ? 0 : count*kTiles),
    reduced(count), pilot(count*kPilotTiles*kBits), chunks(count*pair::kChunksPerBlock),
    sizes(count), scratch(count*pair::kBlockBytes), nested(count*pair::kStride),
    packets(direction_ablated ? 0 : count*kStride),
    reload(count), decode_items(count), bits(count), failures(1), periods(direction_ablated ? 0 : count),
    quotes(rate_guard || real_enabled || lowrank_front ? count*pinned::kChunksPerBlock : 0),
    real_dither_rice_masks((enabled("COMPQSIM_PROOF_REAL_DITHER_RICE") ||
             enabled("COMPQSIM_PROOF_REAL_DITHER_RECODE")) ? count : 0),
    real_rice_plans(enabled("COMPQSIM_PROOF_REAL_DITHER_FAST_RATE") ? count*pair::kChunksPerBlock : 0),
    host_totals(count), host_pilot(count*kPilotTiles*kBits), host_sizes(count), host_reload(count),
    host_periods(direction_ablated ? 0 : count,kTiles),
    host_quotes(rate_guard || real_enabled || lowrank_front ? count*pinned::kChunksPerBlock : 0),
    expected(count), results(count) {}

  template<class T> void get(T* host,const T* device,std::size_t n) const {
    pinned::check(hipMemcpyAsync(host,device,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }
  void wait() const { pinned::check(hipStreamSynchronize(queue)); }

  const std::size_t count;
  hipStream_t queue;
  const bool direction_ablated=enabled("COMPQSIM_ABLATE_PAIR_DIRECTION");
  bool paced=enabled("COMPQSIM_PAIR_PACING");
  bool center=enabled("COMPQSIM_PAIR_CENTER");
  bool compact_descriptors=enabled("COMPQSIM_PAIR_PERIOD");
  bool rate_guard=enabled("COMPQSIM_PAIR_RATE");
  const bool lowrank_front=enabled("COMPQSIM_LOWRANK_FRONT");
  const bool real_enabled=enabled("COMPQSIM_REAL_WIRE");
  const bool real_direct=real_enabled && enabled("COMPQSIM_REAL_WIRE_DIRECT");
  const bool real_budget_quote=real_direct && enabled("COMPQSIM_PFPL_REAL_BUDGET_QUOTE");
  const bool real_quote_refit=real_budget_quote && enabled("COMPQSIM_PFPL_REAL_QUOTE_REFIT");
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
  std::unique_ptr<real_codec::RealPreviewReadback> real_preview_readback =
      real_preview && (enabled("COMPQSIM_REAL_PREVIEW_READBACK") ||
       enabled("COMPQSIM_REAL_PREVIEW_SPLIT"))
      ? std::make_unique<real_codec::RealPreviewReadback>(count) : nullptr;
  std::uint64_t real_stock_quote = 0;
  std::uint64_t real_source_active = 0;
  double real_source_n = 0., real_source_imag = 0.;
  const bool real_priority=enabled("COMPQSIM_PFPL_PAIR_REAL_PRIORITY");
  std::uint64_t live_real_reference=0;
  bool live_real_reference_raw=false;
  bool defer_real_stock=false, live_real_stock_deferred=false;
  LiveRealStockWins live_real_stock_wins=nullptr;
  bool live_stock_selected_before_pack=false;
  RealBudgetRoute live_real_route=RealBudgetRoute::kCompare;
  bool route_at_real_preview=false;
  bool shared_route_scope=false, shared_prekey_real=false;
  unsigned shared_real=0, shared_generic=0, shared_unpriced=0;
  unsigned shared_no_plan=0, shared_real_fallback=0, shared_real_encoded=0;
  unsigned route_real=0, route_stock=0, routed_real=0, routed_stock=0;
  bool pair_output_realness_checked=false;
  double pair_output_imag_fraction=0., max_pair_output_imag_fraction=0.;
  unsigned real_priority_checked=0, real_priority_leaky=0, real_priority_replaced=0;
  std::int64_t real_priority_added_bytes=0;

  bool check_pair_output_realness() const {
    return real_priority && real_preview && real_source_n>0. && real_source_imag==0.;
  }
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
  pinned::Device<unsigned> real_dither_rice_masks;
  pinned::Device<pair::RealRicePlanCache> real_rice_plans;
  std::vector<Initial> host_totals;
  std::vector<double> host_pilot;
  std::vector<pair::Block> host_sizes;
  std::vector<Reload> host_reload;
  std::vector<std::uint16_t> host_periods;
  std::vector<native_pair_rate::Chunk> host_quotes;
  std::vector<unsigned> expected;
  std::vector<PlanarEncodeResult> results;
  const bool shadow_structure=enabled("COMPQSIM_SHADOW_DEBIT");
  std::size_t shadow_stage=std::numeric_limits<std::size_t>::max(), shadow_window=0;
  std::vector<Initial> shadow_projection;
  std::vector<std::uint64_t> shadow_pair_stock;
  unsigned shadow_bit=0;
  unsigned tried=0, kept=0, projected=0, norm_fits=0, quant_probes=0, centered=0;
  unsigned shape_fallback=0, quality_fallback=0, wire_fallback=0, rate_fallback=0, limited=0;
  unsigned periodic=0;
  const bool rescue_shape=enabled("COMPQSIM_PFPL_PAIR_SHAPE_RESCUE");
  const bool preserve_shape=enabled("COMPQSIM_PFPL_PAIR_SHAPE_PRESERVE");
  const bool preserve_periodic=enabled("COMPQSIM_PFPL_PAIR_SHAPE_PRESERVE_PERIODIC");
  bool prefer_safe_stock=false;
  const bool template_budget_quote=enabled("COMPQSIM_PFPL_TEMPLATE_BUDGET_QUOTE");
  BudgetStockQuote budget_stock_quote=nullptr;
  void* budget_stock_quote_user=nullptr;
  const bool budget_pace=enabled("COMPQSIM_PFPL_PAIR_BUDGET_PACE");
  const bool rate_knee=enabled("COMPQSIM_PFPL_PAIR_RATE_KNEE");
  const bool descriptor_pace=enabled("COMPQSIM_PFPL_PAIR_DESCRIPTOR_PACE");
  unsigned descriptor_limited=0;
  double descriptor_fraction_sum=0.;
  const bool rate_knee_period=enabled("COMPQSIM_PFPL_PAIR_RATE_KNEE_PERIOD");
  unsigned knee_tested=0, knee_kept=0, knee_rate_reject=0, knee_quality_reject=0, knee_packed_reject=0;
  unsigned knee_range_reject=0;
  unsigned knee_period_skipped=0;
  double knee_octaves=0.;
  const bool budget_quote=enabled("COMPQSIM_PFPL_PAIR_BUDGET_QUOTE");
  const bool budget_quote_safe=enabled("COMPQSIM_PFPL_PAIR_BUDGET_QUOTE_SAFE");
  double stage_energy=0.;
  std::uint64_t stage_amplitudes=0;
  unsigned direct_paces=0, direct_quotes=0;
  unsigned direct_quote_declines=0;
  unsigned paced_shape_rejected=0, offer_shape_rejected=0, shape_rescued=0;
  unsigned pilot_reject_candidates=0, pilot_reject_skipped=0, pilot_reject_audited=0, pilot_reject_missed=0;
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
  const auto real_preview_bytes = (enabled("COMPQSIM_REAL_PREVIEW_READBACK") ||
       enabled("COMPQSIM_REAL_PREVIEW_SPLIT")) && enabled("COMPQSIM_REAL_WIRE") &&
      (enabled("COMPQSIM_REAL_WIRE_DIRECT") || enabled("COMPQSIM_REAL_WIRE_PREVIEW"))
      ? count*(sizeof(real_codec::RealPreviewRecord)+
          (enabled("COMPQSIM_REAL_PREVIEW_SPLIT") ?
           real_codec::preview_split_parts*sizeof(real_codec::RealPreviewPartial) : 0u)) : 0u;
  const bool multi = enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI") ||
      enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI_AFTER_SINGLE");
  const auto grid_capacity = multi ? real_codec::max_local_grid_blocks :
      unsigned(enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID"));
  const auto joint_bytes=real_preview_bytes && real_codec::real_joint_readback_enabled(count)
      ? sizeof(real_codec::RealJointRecords) : 0u;
  const auto real_rice_cache_bytes=enabled("COMPQSIM_PROOF_REAL_DITHER_FAST_RATE")
      ? count*pair::kChunksPerBlock*sizeof(pair::RealRicePlanCache) : 0u;
  const auto direction_bytes=enabled("COMPQSIM_ABLATE_PAIR_DIRECTION") ? 0u :
      count*(kTiles*(sizeof(SpinorCode)+sizeof(Initial))+kStride+sizeof(std::uint16_t));
  return joint_bytes + real_preview_bytes + real_rice_cache_bytes + direction_bytes +
      real_codec::LocalGridWorkspace::device_bytes(grid_capacity) +
      (enabled("COMPQSIM_INDEX_TEMPLATE") ? TemplateEngine::device_bytes(count) : 0u) +
      count*(2*pair::kBlockBytes+sizeof(Initial)+
                 kPilotTiles*kBits*sizeof(double)+pair::kChunksPerBlock*sizeof(pair::Chunk)+sizeof(pair::Block)+
                 pair::kBlockBytes+pair::kStride+sizeof(Reload)+sizeof(pair::DecodeItem)+sizeof(unsigned)+
                 (enabled("COMPQSIM_PAIR_RATE") || enabled("COMPQSIM_REAL_WIRE") || enabled("COMPQSIM_LOWRANK_FRONT") ?
                  pinned::kChunksPerBlock*sizeof(native_pair_rate::Chunk) : 0u))+
      sizeof(unsigned);
}
std::uint64_t NativePairCodec::host_bytes(std::size_t count) {
  const auto real_preview_bytes = (enabled("COMPQSIM_REAL_PREVIEW_READBACK") ||
       enabled("COMPQSIM_REAL_PREVIEW_SPLIT")) && enabled("COMPQSIM_REAL_WIRE") &&
      (enabled("COMPQSIM_REAL_WIRE_DIRECT") || enabled("COMPQSIM_REAL_WIRE_PREVIEW"))
      ? sizeof(real_codec::RealPreviewReadback)+count*sizeof(real_codec::RealPreviewRecord) : 0u;
  const auto reload_bytes=enabled("COMPQSIM_PFPL_PARALLEL_BUCKET_RELOAD") ?
      sizeof(ParallelRealReload)+count*sizeof(Reload)+sizeof(unsigned) : 0u;
  const auto joint_bytes=real_preview_bytes && real_codec::real_joint_readback_enabled(count)
      ? sizeof(real_codec::RealJointRecords)+sizeof(real_codec::RealJointReadback) : 0u;
  const auto direction_bytes=enabled("COMPQSIM_ABLATE_PAIR_DIRECTION") ? 0u : count*sizeof(std::uint16_t);
  return joint_bytes + reload_bytes + real_preview_bytes + direction_bytes +
      (enabled("COMPQSIM_INDEX_TEMPLATE") ? TemplateEngine::host_bytes(count) : 0u) +
      sizeof(Impl)+count*(sizeof(Initial)+kPilotTiles*kBits*sizeof(double)+sizeof(pair::Block)+
                            sizeof(Reload)+sizeof(PlanarEncodeResult)+sizeof(unsigned)+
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
  if (stage==0 && std::getenv("COMPQSIM_ABLATE_PAIR_DIRECTION"))
    std::fprintf(stderr,"COMPQSIM_PAIR_DIRECTION_ABLATION mode=%s\n",impl_->direction_ablated ? "off" : "on");
  impl_->offer=offer;
  if (impl_->shadow_structure && impl_->shadow_stage!=stage) {
    impl_->shadow_stage=stage;
    impl_->shadow_window=0;
  }
  if (impl_->templates) impl_->templates->stage=stage;
}

bool NativePairCodec::encode_batch(const std::vector<ConstComplexView>& views,double stock_bound,
                                   const BlockId* ids,BudgetStockQuote stock_quote,void* stock_quote_user,
                                   bool defer_real_stock,LiveRealStockWins live_real_stock_wins) {
  auto& p = *impl_;
  std::size_t shadow_call=0;
  if (p.shadow_structure) {
    shadow_call=p.shadow_window++;
    p.shadow_projection.clear();
    p.shadow_pair_stock.clear();
  }
  const auto report_structure=[&](bool returned) {
    if (p.shadow_structure && returned) {
      for (std::size_t i=0;i<views.size();++i) {
        const auto& out=p.results[i];
        const auto& m=out.quality.moments;
        const auto& meta=out.meta;
        const bool is_pair=meta.codec==compression::kCodecPair;
        const bool have_projection=is_pair && i<p.shadow_projection.size();
        const bool have_quote=i<p.shadow_pair_stock.size();
        const auto proj=have_projection ? p.shadow_projection[i] : Initial{};
        const auto bytes=communication::envelope_header_size(meta)+meta.payload_len;
        std::fprintf(stderr,
            "SHADOW_STRUCTURE stage=%zu window=%zu id_valid=%u block=%llu slot=%zu kind=%s"
            " n=%.17g q=%.17g mr=%.17g mi=%.17g e=%.17g bytes=%llu"
            " projection_valid=%u axis=%u proj_n=%.17g proj_q=%.17g proj_mr=%.17g"
            " proj_mi=%.17g proj_e=%.17g quote_valid=%u stock_quote=%llu\n",
            p.shadow_stage,shadow_call,unsigned(ids!=nullptr),
            static_cast<unsigned long long>(ids ? ids[i] : 0),i,meta.codec.c_str(),
            m.n,m.o,m.d_re,m.d_im,m.e,static_cast<unsigned long long>(bytes),
            unsigned(have_projection),have_projection ? p.shadow_bit : 0u,proj.n,
            proj.m.q,proj.m.mr,proj.m.mi,proj.m.e,unsigned(have_quote),
            static_cast<unsigned long long>(have_quote ? p.shadow_pair_stock[i] : 0u));
      }
    }
    return returned;
  };
  p.budget_stock_quote=stock_quote;
  p.budget_stock_quote_user=stock_quote_user;
  p.defer_real_stock=defer_real_stock && stock_quote;
  p.live_real_stock_wins=p.defer_real_stock ? live_real_stock_wins : nullptr;
  p.live_stock_selected_before_pack=false;
  p.live_real_route=RealBudgetRoute::kCompare;
  p.route_at_real_preview=false;
  p.shared_prekey_real=false;
  p.shared_route_scope=shared_prekey_route_enabled() && stock_quote && stock_bound==0. &&
      p.real_enabled && p.real_direct && p.real_budget_quote;
  struct ResetBudgetStockQuote {
    Impl& impl;
    ~ResetBudgetStockQuote() {
      impl.budget_stock_quote=nullptr;
      impl.budget_stock_quote_user=nullptr;
      impl.defer_real_stock=false;
      impl.live_real_stock_wins=nullptr;
    }
  } reset_stock_quote{p};
  p.prefer_safe_stock=false;
  p.pair_output_realness_checked=false;
  p.live_real_reference=0;
  p.live_real_reference_raw=false;
  p.live_real_stock_deferred=false;
  p.pair_output_imag_fraction=0.;
  if (p.real_preview) {
    p.real_stock_quote = 0;
    p.real_source_n = p.real_source_imag = 0.;
    p.real_source_active = 0;
  }
  const bool incumbent = encode_direction_batch(views, stock_bound, ids);
  if (!p.real_enabled || !(p.offer.direction > 0.)) return report_structure(incumbent);
  if (incumbent && std::any_of(p.results.begin(), p.results.begin() + views.size(), [](const auto& block) {
        return block.meta.codec == compression::kCodecTemplate;
      })) return report_structure(true);
  if (p.shared_route_scope && !incumbent) {
    if (!p.templates || !p.templates->shared_route_ready ||
        p.templates->real_route!=RealBudgetRoute::kReal) {
      ++p.shared_generic;
      p.shared_unpriced+=!p.templates || !p.templates->shared_route_ready;
      return false;
    }
    p.shared_prekey_real=true;
    ++p.shared_real;
  }
  if (!p.shared_route_scope && !incumbent && p.defer_real_stock && p.real_direct &&
      p.real_budget_quote && p.templates && p.real_source_n>0. && p.real_source_imag==0.) {
    p.route_at_real_preview=real_budget_route_v3_mode()!=0;
    p.live_real_route=p.templates->real_route;
    p.route_real+=p.live_real_route==RealBudgetRoute::kReal;
    p.route_stock+=p.live_real_route==RealBudgetRoute::kStock;
    if (real_budget_route_mode()==2 && p.live_real_route==RealBudgetRoute::kStock) {
      ++p.routed_stock;
      return false;  // Native stock still runs the unchanged exact certificate.
    }
  }
  const bool checked=incumbent && p.pair_output_realness_checked;
  const bool prefer_real=checked && p.pair_output_imag_fraction>0.;
  const auto packet_bytes=[&] {
    std::uint64_t bytes=0;
    for (unsigned i=0;i<views.size();++i) {
      const auto& meta=p.results[i].meta;
      bytes+=pinned::kEnvelopeBytes+meta.payload_len+
          (std::holds_alternative<compression::InterleavedParams>(meta.params) ? pinned::kParameterBytes : 0u);
    }
    return bytes;
  };
  const auto pair_bytes=prefer_real ? packet_bytes() : 0u;
  const bool accepted_real=real_codec::encode(p, views.front().aos, unsigned(views.size()), stock_bound,
                                              incumbent,prefer_real,ids);
  if (p.shared_prekey_real) {
    p.shared_real_encoded+=accepted_real;
    p.shared_real_fallback+=!accepted_real;
  }
  // A certified stock win replaces both the Real candidate and its Pair
  // incumbent, just as the post-pack live comparison would.
  if (p.live_stock_selected_before_pack) return false;
  p.real_priority_checked+=checked;
  p.real_priority_leaky+=prefer_real;
  if (prefer_real) {
    p.max_pair_output_imag_fraction=std::max(p.max_pair_output_imag_fraction,p.pair_output_imag_fraction);
    if (accepted_real) {
      ++p.real_priority_replaced;
      p.real_priority_added_bytes+=std::int64_t(packet_bytes())-std::int64_t(pair_bytes);
    }
  }
  return report_structure(accepted_real || incumbent);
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
  if (p.templates && pair_window_reject_mode())
    p.templates->screened_n=p.templates->screened_imag=0.;
  if (p.templates && (!p.template_budget_quote || p.budget_stock_quote) &&
      p.templates->encode(source,blocks,p.offer,stock_bound,p.results,ids,
                          p.template_budget_quote ? p.budget_stock_quote : nullptr,
                          p.budget_stock_quote_user)) {
    ++p.kept;
    p.results[0].stats.compress_ms = time();
    p.work_ms += p.results[0].stats.compress_ms;
    for (unsigned i=0;i<blocks;++i) p.stored += p.results[i].meta.payload_len;
    return true;
  }
  if (p.shared_route_scope) {
    if (p.templates && p.templates->shared_route_ready) {
      p.real_source_n=p.templates->screened_n;
      p.real_source_imag=p.templates->screened_imag;
      for (unsigned i=0; i<blocks; ++i) p.real_source_active+=p.templates->h_screen_energy[i].live;
    }
    return false;
  }
  if (p.direction_ablated) {
    if (p.real_enabled) {
      // Supply the source-only stats the unchanged Real path normally obtains
      // alongside the Pair projection. No Pair axis, fit or labels are made.
      hipLaunchKernelGGL(pair_ablation_source_moments,dim3(blocks),dim3(256),0,p.queue,
                         source,p.reduced.data);
      pinned::check(hipGetLastError());
      p.get(p.host_totals.data(),p.reduced.data,blocks);
      p.wait();
      Initial source_moments{};
      for (unsigned i=0;i<blocks;++i) source_moments=add(source_moments,p.host_totals[i]);
      p.real_source_n=source_moments.n;
      p.real_source_imag=source_moments.imag_energy;
      p.real_source_active=source_moments.active;
    }
    return false;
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

  const auto reject_mode=pair_window_reject_mode();
  bool pilot_can_reject=false;
  if (reject_mode && p.templates) {
    const double n=p.templates->screened_n;
    const double imag=p.templates->screened_imag;
    // The sampled tiles are disjoint for this bit. The sum of their small
    // Gram eigenvalues bounds the residual of any exact rank-one fit from
    // below. Protect FP64 reductions and the FP32 projection/writeback
    // separately, in energy and angle units respectively.
    constexpr double sum_slack=0x1p-35;
    constexpr double angle_slack=0x1p-14;
    if (n>=0x1p-128 && n<=0x1p128 && std::isfinite(imag) &&
        std::isfinite(best_loss) && std::isfinite(p.offer.norm_hi)) {
      const double upper_n=n*(1.+sum_slack);
      const bool real_unavailable=!p.real_enabled || (p.real_preview &&
          imag*(1.-sum_slack)>p.offer.direction*p.offer.norm_hi*upper_n*(1.+2e-10));
      const double limit=std::sqrt(p.offer.direction)+angle_slack;
      pilot_can_reject=real_unavailable && best_loss-sum_slack*upper_n>limit*limit*upper_n;
      if (pilot_can_reject) {
        ++p.pilot_reject_candidates;
        if (reject_mode==2) {
          // A rejected Real entry only reads source norm and imaginary
          // energy. It never reaches its active-support grid estimator.
          if (p.real_preview) {
            p.real_source_n=n;
            p.real_source_imag=imag;
          }
          ++p.pilot_reject_skipped;
          ++p.offer_shape_rejected;
          return reject(p.shape_fallback);
        }
      }
    }
  }
  hipLaunchKernelGGL((pair_model<true>),dim3(tiles),dim3(kPairs),0,p.queue,
                     source,bit,nullptr,p.spinors.data,p.reps.data);
  pinned::check(hipGetLastError());
  const auto measure=[&](float bound,bool packed) {
    hipLaunchKernelGGL(measure_selected,dim3(tiles),dim3(kPairs),0,p.queue,source,p.spinors.data,bit,p.reps.data,
                       bound>0.f ? p.labels.data : nullptr,bound,packed ? p.chunks.data : nullptr,
                       packed ? p.sizes.data : nullptr,p.totals.data,
                       p.real_enabled && (!p.real_preview || p.real_source_n == 0.),
                       packed && p.check_pair_output_realness());
    hipLaunchKernelGGL(reduce_block_moments,dim3(blocks),dim3(128),0,p.queue,p.totals.data,p.reduced.data);
    pinned::check(hipGetLastError());
    p.get(p.host_totals.data(),p.reduced.data,blocks);
    p.wait();
    Initial sum{};
    for (unsigned i=0;i<blocks;++i) sum=add(sum,p.host_totals[i]);
    return sum;
  };
  if (p.descriptor_pace && p.compact_descriptors) {
    compq_pair::launch_spinor_periods(p.spinors.data,blocks,p.periods.data,p.queue);
    p.get(p.host_periods.data(),p.periods.data,blocks);
  }
  auto projected=measure(0.f,false);
  if (p.shadow_structure) {
    p.shadow_bit=bit;
    p.shadow_projection.assign(p.host_totals.begin(),p.host_totals.begin()+blocks);
  }
  if (p.real_preview) {
    p.real_source_n = projected.n;
    p.real_source_imag = projected.imag_energy;
    p.real_source_active = projected.active;
  }
  auto offer=p.offer;
  if (p.budget_pace) ++p.direct_paces;
  if (p.paced && !p.budget_pace && !p.descriptor_pace && projected.n>0.) {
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
  bool rescued_shape=false;
  const auto admit_floor=[&](double floor) {
    if (!(floor<p.offer.direction)) {
      ++p.offer_shape_rejected;
      return false;
    }
    if (floor<offer.direction) return true;
    ++p.paced_shape_rejected;
    if (!p.rescue_shape) return false;
    // Retain the cell-scale limit on incremental quantization after paying
    // for projection. All output checks use this bounded offer.
    offer.direction=std::min(p.offer.direction,floor+offer.direction);
    rescued_shape=true;
    return floor<offer.direction;
  };
  if (pilot_can_reject) {
    ++p.pilot_reject_audited;
    const bool pair_unavailable=!(projected.n>0. && projected.m.q>0. && orthogonal<p.offer.direction);
    const bool real_unavailable=!p.real_enabled || !(projected.n>0.) || (projected.imag_energy >
        p.offer.direction*p.offer.norm_hi*projected.n*(1.+2e-10));
    if (!pair_unavailable || !real_unavailable) ++p.pilot_reject_missed;
  }
  if (!(projected.n>0. && projected.m.q>0.)) {
    ++p.offer_shape_rejected;
    return reject(p.shape_fallback);
  }
  if (!admit_floor(orthogonal)) return reject(p.shape_fallback);
  ++p.projected;
  if (ratio<offer.norm_lo || ratio>offer.norm_hi) {
    const float gain=float(std::sqrt((.5*(1.+std::clamp(ratio,offer.norm_lo,offer.norm_hi)))/ratio));
    hipLaunchKernelGGL(scale_representatives,dim3((blocks*kReps+255u)/256u),dim3(256),0,p.queue,
                       p.reps.data,blocks*kReps,gain);
    pinned::check(hipGetLastError());
    projected=measure(0.f,false);
    ++p.norm_fits;
  }
  double remaining=offer.direction*projected.m.q-projected.m.e;
  if (!(remaining>0.)) {
    if (!(projected.m.q>0.) || !admit_floor(projected.m.e/projected.m.q))
      return reject(p.shape_fallback);
    remaining=offer.direction*projected.m.q-projected.m.e;
    if (!(remaining>0.)) return reject(p.shape_fallback);
  }
  if (p.descriptor_pace && p.compact_descriptors) {
    // The projection already passed the full offer. A short exact
    // descriptor leaves room to protect its coefficient geometry.
    double weighted_period=0.;
    for (unsigned i=0;i<blocks;++i) {
      const auto period=std::clamp(unsigned(p.host_periods[i]),1u,kTiles);
      weighted_period+=p.host_totals[i].n*(double(period)/kTiles);
    }
    const double fraction=std::clamp(weighted_period/projected.n,1./kTiles,1.);
    if (fraction<1.) {
      const double cap=(projected.m.e + remaining*fraction)/projected.m.q;
      offer.direction=std::min(offer.direction,cap);
      remaining=offer.direction*projected.m.q-projected.m.e;
      ++p.descriptor_limited;
      p.descriptor_fraction_sum+=fraction;
      if (!(remaining>0.)) return reject(p.shape_fallback);
    }
  }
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
  if (p.compact_descriptors && !p.descriptor_pace) {
    compq_pair::launch_spinor_periods(p.spinors.data,blocks,p.periods.data,p.queue);
    p.get(p.host_periods.data(),p.periods.data,blocks);
  }
  float coarse_bound=0.f;
  std::vector<unsigned> coarse_sizes;
  if (p.rate_guard) {
    float normalized_bound=0.f;
    double quote_half=stock_bound;
    if (p.budget_quote) {
      if (!(projected.n>0.) || !projected.active) return reject(p.rate_fallback);
      // Quote the nearest PFPL seed at this window's slot-weighted share.
      // The real fallback can use a different realized pitch or Rice plan.
      const double mass=p.stage_energy>0. && p.stage_amplitudes
          ? p.stage_energy*(double(blocks)*kIn/p.stage_amplitudes) : projected.n;
      // Expected rounding and worst-cell envelopes are different quotes.
      const double cell_factor=p.budget_quote_safe ? p.offer.norm_lo : 3.;
      quote_half=std::sqrt(cell_factor*p.offer.direction*mass/projected.active);
      ++p.direct_quotes;
    }
    if (!normalize_bound(quote_half,normalized_bound)) return reject(p.rate_fallback);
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
      if (p.real_preview && !p.budget_quote) p.real_stock_quote = real_codec::invalid_stock_quote;
      return reject(p.rate_fallback);
    }
    if (p.shadow_structure) p.shadow_pair_stock.resize(blocks);
    for (unsigned i=0;i<blocks;++i) {
      const auto quoted=quoted_nested(p.host_quotes.data()+i*pinned::kChunksPerBlock,pinned::kChunksPerBlock);
      const auto wire_quote=frame+quoted+(quoted && quoted!=pinned::kBlockBytes ? params : 0u);
      if (p.shadow_structure) p.shadow_pair_stock[i]=wire_quote;
      stock+=wire_quote;
    }
    if (p.real_preview && !p.budget_quote) p.real_stock_quote = stock;
    if (candidate>=stock) {
      if (p.budget_quote) ++p.direct_quote_declines;
      // This projection and its quantized representative satisfy the
      // quality preview. Only the wire-rate comparison rejected it.
      const bool repeated=p.preserve_periodic && p.compact_descriptors &&
          std::all_of(p.host_periods.begin(),p.host_periods.begin()+blocks,
                      [](uint16_t period) { return period < kTiles; });
      p.prefer_safe_stock=p.preserve_shape && (!p.preserve_periodic || repeated);
      return reject(p.rate_fallback);
    }

    if (p.rate_knee) {
      // An extra label plane costs at most one byte per eight representatives
      // plus the three RZE bitmap levels. Use that scale to nominate one grid.
      const double bytes_per_octave=double(scalars)/8. +
          (64.+8.+1.)*blocks*pair::kChunksPerBlock;
      double octaves=double(stock-candidate)/bytes_per_octave;
      if (p.rate_knee_period) {
        // Descriptor words already omitted by exact repetition are evidence
        // for preserving a reusable relationship between blocks.
        std::uint64_t omitted=0;
        if (p.compact_descriptors) {
          for (unsigned i=0;i<blocks;++i)
            omitted+=kTiles-std::min(unsigned(p.host_periods[i]),kTiles);
        }
        if (!omitted) ++p.knee_period_skipped;
        octaves*=double(omitted)/(double(blocks)*kTiles);
      }
      float finer=0.f;
      // Floating-point labels eventually escape to literals. Keep the trial
      // above the corresponding approximate mantissa pitch to avoid extremes.
      const double max_octaves=double(std::numeric_limits<float>::digits);
      if (normalize_bound(double(best)*std::exp2(-std::min(octaves,max_octaves)),finer) && finer<best) {
        ++p.knee_tested;
        // Source-mode quotes check the bin range before invoking QABS.
        // A rejected quote leaves the original device labels available.
        quote(compact,nullptr,finer,pair::kChunksPerBlock);
        const auto end=p.host_quotes.begin()+blocks*pair::kChunksPerBlock;
        if (std::any_of(p.host_quotes.begin(),end,[](const auto& chunk) { return chunk.live>1u; })) {
          ++p.knee_range_reject;
        } else {
          std::uint64_t finer_bytes=0;
          bool wire_ok=true;
          std::vector<unsigned> finer_sizes(blocks);
          for (unsigned i=0;i<blocks;++i) {
            const auto size=quoted_nested(p.host_quotes.data()+i*pair::kChunksPerBlock,pair::kChunksPerBlock);
            finer_sizes[i]=size;
            wire_ok &= size!=pair::kBlockBytes;
            finer_bytes+=frame+(size ? params+compression::pair_representative_offset(p.host_periods[i])+size : 0u);
          }
          if (wire_ok && finer_bytes<stock) {
            pinned::generate_labels(compact,scalars,finer,p.labels.data,p.queue);
            const auto finer_quality=measure(finer,false);
            if (accepts(finer_quality,offer)) {
              coarse_bound=best;
              coarse_sizes.assign(p.expected.begin(),p.expected.begin()+blocks);
              std::copy(finer_sizes.begin(),finer_sizes.end(),p.expected.begin());
              best=finer;
            } else {
              ++p.knee_quality_reject;
              pinned::generate_labels(compact,scalars,best,p.labels.data,p.queue);
            }
          } else ++p.knee_rate_reject;
        }
      }
    }
  }
  const auto pack_and_measure=[&] {
    pair::pack_labels(compact,p.labels.data,blocks,best,p.scratch.data,p.chunks.data,p.sizes.data,p.nested.data,p.queue);
    const auto selected=measure(best,true);
    if (p.check_pair_output_realness()) {
      p.pair_output_realness_checked=true;
      p.pair_output_imag_fraction=selected.imag_energy/selected.n;
    }
    p.get(p.host_sizes.data(),p.sizes.data,blocks);
    p.wait();
    if (p.rate_guard)
      for (unsigned i=0;i<blocks;++i)
        if (p.expected[i]!=p.host_sizes[i].stored)
          throw std::runtime_error("compqsim: pair byte quote disagrees with BIT/RZE packet");
    if (!accepts(selected,offer)) return false;
    for (unsigned i=0;i<blocks;++i)
      if (p.host_sizes[i].kind!=pair::native_block && !(p.host_sizes[i].kind==pair::zero_block && p.host_totals[i].n==0.))
        return false;
    return true;
  };
  bool packed=pack_and_measure();
  if (!packed && coarse_bound>0.f) {
    ++p.knee_packed_reject;
    best=coarse_bound;
    coarse_bound=0.f;
    std::copy(coarse_sizes.begin(),coarse_sizes.end(),p.expected.begin());
    pinned::generate_labels(compact,scalars,best,p.labels.data,p.queue);
    packed=pack_and_measure();
  }
  if (!packed) return reject(p.wire_fallback);
  if (coarse_bound>0.f) {
    ++p.knee_kept;
    p.knee_octaves+=std::log2(double(coarse_bound)/best);
  }
  hipLaunchKernelGGL(pack_outer,dim3(blocks),dim3(256),0,p.queue,
                     p.spinors.data,p.nested.data,p.sizes.data,p.compact_descriptors ? p.periods.data : nullptr,
                     bit,p.packets.data);
  pinned::check(hipGetLastError());
  p.wait();
  const auto elapsed=time();
  ++p.kept;
  if (rescued_shape) ++p.shape_rescued;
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
    real_codec::decode(p, items, unsigned(count), p.queue, p.host_reload.data(), nullptr);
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

void NativePairCodec::configure_budget_baseline(double energy, std::uint64_t amplitudes) {
  impl_->stage_energy=energy;
  impl_->stage_amplitudes=amplitudes;
}

std::uint64_t NativePairCodec::real_comparison_quote() const {
  return impl_->live_real_reference;
}

bool NativePairCodec::real_comparison_was_raw() const {
  return impl_->live_real_reference_raw;
}

void NativePairCodec::configure_budget_route_window(long double direction, long double credit) {
  if (auto* templates=impl_->templates.get()) {
    templates->route_stock_affine_direction=direction;
    templates->route_stock_credit=credit;
  }
}

void NativePairCodec::configure_budget_route_stage(double energy,std::uint64_t amplitudes) {
  if (auto* templates=impl_->templates.get()) {
    templates->route_stage_energy=energy;
    templates->route_stage_amplitudes=amplitudes;
  }
}

int NativePairCodec::live_budget_real_route() const {
  if (real_budget_route_mode()!=1) return 0;
  if (impl_->live_real_route==RealBudgetRoute::kReal) return 1;
  if (impl_->live_real_route==RealBudgetRoute::kStock) return -1;
  return 0;
}

bool NativePairCodec::real_comparison_deferred() const {
  return impl_->live_real_stock_deferred;
}

bool NativePairCodec::prefer_safe_stock() const {
  return impl_->prefer_safe_stock;
}

void NativePairCodec::start_parallel_real_reload(const NativeDecodeItem* items, std::size_t count) {
  auto& p=*impl_;
  if (!count || count>p.count) throw std::invalid_argument("compqsim: invalid parallel Real reload batch");
  if (!p.parallel_reload) p.parallel_reload=std::make_unique<ParallelRealReload>(p.count);
  auto& async=*p.parallel_reload;
  if (async.active) throw std::logic_error("compqsim: parallel Real reload already active");
  pinned::check(hipEventRecord(async.ready,p.queue));
  pinned::check(hipStreamWaitEvent(async.queue,async.ready,0));
  async.active=true;
  try {
    real_codec::decode(p,items,unsigned(count),async.queue,async.descriptors,async.failures);
  } catch (...) {
    static_cast<void>(hipStreamSynchronize(async.queue));
    async.active=false;
    throw;
  }
}

void NativePairCodec::finish_parallel_real_reload() {
  auto& async=*impl_->parallel_reload;
  if (!async.active) return;
  const auto status=hipStreamSynchronize(async.queue);
  async.active=false;
  pinned::check(status);
  if (*async.failures) throw std::runtime_error("compqsim: real-only packet failed normal reload");
}

void NativePairCodec::report_trial() {
  auto& p=*impl_;
  if (p.templates) p.templates->report();
  if (p.route_real || p.route_stock)
    std::fprintf(stderr,"PFPL_REAL_ROUTE real=%u stock=%u real_only=%u stock_only=%u\n",
                 p.route_real,p.route_stock,p.routed_real,p.routed_stock);
  p.route_real=p.route_stock=p.routed_real=p.routed_stock=0;
  if (p.shared_real || p.shared_generic)
    std::fprintf(stderr,"SHARED_PREKEY_ROUTE real=%u generic=%u unpriced=%u no_plan=%u "
                        "real_fallback=%u real_encoded=%u\n",
                 p.shared_real,p.shared_generic,p.shared_unpriced,p.shared_no_plan,
                 p.shared_real_fallback,p.shared_real_encoded);
  p.shared_real=p.shared_generic=p.shared_unpriced=0;
  p.shared_no_plan=p.shared_real_fallback=p.shared_real_encoded=0;
  real_codec::report(p.real_stats);
  if (p.real_priority_checked)
    std::fprintf(stderr,"PAIR_REAL_PRIORITY checked=%u leaky=%u replaced=%u retained_leaky=%u "
                        "added_bytes=%lld max_imag_fraction=%.12g\n",
                 p.real_priority_checked,p.real_priority_leaky,p.real_priority_replaced,
                 p.real_priority_leaky-p.real_priority_replaced,
                 static_cast<long long>(p.real_priority_added_bytes),p.max_pair_output_imag_fraction);
  p.real_priority_checked=p.real_priority_leaky=p.real_priority_replaced=0;
  p.real_priority_added_bytes=0;
  p.max_pair_output_imag_fraction=0.;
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
  std::fprintf(stderr,"PAIR_SHAPE_BUDGET paced_reject=%u offer_reject=%u rescued=%u\n",
               p.paced_shape_rejected,p.offer_shape_rejected,p.shape_rescued);
  if (p.direct_paces || p.direct_quotes)
    std::fprintf(stderr,"PAIR_DIRECT_BUDGET paces=%u quotes=%u rate_declines=%u\n",
                 p.direct_paces,p.direct_quotes,p.direct_quote_declines);
  if (p.knee_tested || p.knee_period_skipped)
    std::fprintf(stderr,"PAIR_RATE_KNEE tested=%u kept=%u rate_reject=%u quality_reject=%u packed_reject=%u octaves=%.6f range_reject=%u period_skipped=%u\n",
                 p.knee_tested,p.knee_kept,p.knee_rate_reject,p.knee_quality_reject,p.knee_packed_reject,p.knee_octaves,
                 p.knee_range_reject,p.knee_period_skipped);
  p.knee_tested=p.knee_kept=p.knee_rate_reject=p.knee_quality_reject=p.knee_packed_reject=0;
  p.knee_range_reject=0;
  if (p.descriptor_limited)
    std::fprintf(stderr,"PAIR_DESCRIPTOR_PACE limited=%u mean_fraction=%.9f\n",
                 p.descriptor_limited,p.descriptor_fraction_sum/p.descriptor_limited);
  p.descriptor_limited=0;
  p.descriptor_fraction_sum=0.;
  p.knee_period_skipped=0;
  p.knee_octaves=0.;
  p.direct_paces=p.direct_quotes=p.direct_quote_declines=0;
  if (p.pilot_reject_candidates)
    std::fprintf(stderr,"PFPL_BUDGET_PAIR_REJECT candidates=%u skipped=%u audited=%u disagreed=%u\n",
                 p.pilot_reject_candidates,p.pilot_reject_skipped,p.pilot_reject_audited,p.pilot_reject_missed);
  p.pilot_reject_candidates=p.pilot_reject_skipped=p.pilot_reject_audited=p.pilot_reject_missed=0;
  p.paced_shape_rejected=p.offer_shape_rejected=p.shape_rescued=0;
  p.shape_fallback=p.quality_fallback=p.wire_fallback=p.rate_fallback=0;
  p.limited=0;
  std::fill(std::begin(p.axes),std::end(p.axes),0u);
  p.work_ms=p.fallback_ms=0.;
  p.stored=p.directions=0;
  p.periodic=0;
}

}  // namespace compqsim::backend::hip
