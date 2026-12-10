#include "backend/hip/native_structure_codec.hpp"
#include "backend/hip/planar_bound.hpp"
#include "backend/hip/native_real_pfpl.hpp"
#include "backend/hip/native_bit_rate.hpp"
#include "backend/hip/native_template_hip.hpp"
#include "compression/fidelity_policy.hpp"
#include "compression/native_real_wire.hpp"
#include "compression/unified_window_budget.hpp"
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
namespace real_pfpl = native_real_pfpl;
namespace pinned = pfpl_relax_native;

bool enabled(const char* key) {
  const auto* value=std::getenv(key);
  return value && std::strcmp(value,"1")==0;
}

constexpr unsigned kIn = compression::real_wire::amplitudes;
using Reload = real_pfpl::RealDecodeItem;

struct Moment { double q, mr, mi, e; };
struct Initial { double n; Moment m; std::uint64_t active; unsigned imaginary_bits; };

__host__ __device__ Initial add(Initial a, Initial b) {
  return {a.n+b.n,{a.m.q+b.m.q,a.m.mr+b.m.mr,a.m.mi+b.m.mi,a.m.e+b.m.e},a.active+b.active,a.imaginary_bits|b.imaginary_bits};
}

__device__ void observe(Initial& data, float2 x, float2 q) {
  const double xr=x.x, xi=x.y, qr=q.x, qi=q.y;
  const double dr=xr-qr, di=xi-qi;
  data.n+=xr*xr+xi*xi;
  data.m.q+=qr*qr+qi*qi;
  data.m.mr+=xr*qr+xi*qi;
  data.m.mi+=xr*qi-xi*qr;
  data.m.e+=dr*dr+di*di;
  data.active+=unsigned(x.x!=0.f)+unsigned(x.y!=0.f);
  return;
}

__global__ void measure_real_source(const float2* source, Initial* blocks) {
  __shared__ Initial sums[256];
  const unsigned lane=threadIdx.x;
  const auto* x=source+std::size_t(blockIdx.x)*kIn;
  Initial data{};
  for (unsigned i=lane;i<kIn;i+=256u) {
    const auto value=x[i];
    observe(data,value,value);
    data.imaginary_bits|=__float_as_uint(value.y)&0x7fffffffu;
  }
  sums[lane]=data;
  __syncthreads();
  for (unsigned stride=128u;stride;stride/=2u) {
    if (lane<stride) sums[lane]=add(sums[lane],sums[lane+stride]);
    __syncthreads();
  }
  if (lane==0) blocks[blockIdx.x]=sums[0];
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
bool accepts(Initial m,NativeStructureCodec::Offer offer) {
  return distortion(m)<=offer.direction && m.m.q>=offer.norm_lo*m.n && m.m.q<=offer.norm_hi*m.n;
}

namespace real_codec {
double real_residual_allowance(NativeStructureCodec::Offer offer,double n) {
  return double(compression::unified_window::allowance(offer.residual_cap,n,offer.credit));
}

double real_nominal_allowance(NativeStructureCodec::Offer offer,double n) {
  const double target=n*std::clamp(1.,offer.norm_lo,offer.norm_hi);
  const double radial=std::sqrt(target)-std::sqrt(n);
  const double nominal=offer.direction*target-radial*radial;
  return offer.residual_cap>=0.L ? std::min(nominal,real_residual_allowance(offer,n)) : nominal;
}

bool real_dither_pitch(double n,long double active,NativeStructureCodec::Offer offer,float& half) {
  if (!(n>0. && active>0.)) return false;
  const double budget=offer.residual_cap>=0.L ? real_nominal_allowance(offer,n)
      : std::min(offer.direction*offer.norm_lo,offer.norm_hi-1.)*n;
  const auto second_moment=active/3.L+std::sqrt(19.L*4.L*active/45.L);
  return budget>0. && normalize_bound(double(std::sqrt(budget/second_moment)),half) &&
      std::sqrt(n)/(2.*double(half))<double((1u<<22)-2u);
}

bool real_accepts(Initial m,NativeStructureCodec::Offer offer) {
  if (!std::isfinite(m.m.mr) || !std::isfinite(m.m.mi)) return false;
  if (offer.residual_cap<0.L) return accepts(m,offer);
  // Use the same outward-rounded residual and incoming credit as the stage.
  return m.n>0. && m.m.q>0. && compression::unified_window::guarded_proposal_accepts(
      {m.n,m.m.q,m.m.e},0.L,0.L,offer.norm_lo,offer.norm_hi,offer.credit,offer.residual_cap);
}
}

unsigned quoted_nested(const native_bit_rate::Chunk* chunks,unsigned count) {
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

struct NativeStructureCodec::Impl {
  std::unique_ptr<TemplateEngine> templates;
  Impl(std::size_t count,hipStream_t queue) : count(count), queue(queue),
    reps(count*kIn/2u), labels(count*real_pfpl::kBlockScalars),
    reduced(count), pilot(count*real_codec::kPilotValuesPerBlock), chunks(count*real_pfpl::kChunksPerBlock),
    sizes(count), scratch(count*real_pfpl::kBlockBytes), nested(count*real_pfpl::kStride),
    reload(count), decode_items(count), bits(count), failures(1),
    quotes(real_enabled ? count*pinned::kChunksPerBlock : 0),
    real_dither_rice_masks(enabled("COMPQSIM_PROOF_REAL_DITHER_RECODE") ? count : 0),
    real_rice_plans(enabled("COMPQSIM_PROOF_REAL_DITHER_FAST_RATE") ? count*real_pfpl::kChunksPerBlock : 0),
    host_totals(count), host_pilot(count*real_codec::kPilotValuesPerBlock), host_sizes(count), host_reload(count),
    host_quotes(real_enabled ? count*pinned::kChunksPerBlock : 0),
    expected(count), results(count) {}

  template<class T> void get(T* host,const T* device,std::size_t n) const {
    pinned::check(hipMemcpyAsync(host,device,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }
  void wait() const { pinned::check(hipStreamSynchronize(queue)); }

  const std::size_t count;
  hipStream_t queue;
  const bool real_enabled=enabled("COMPQSIM_REAL_WIRE");
  const bool real_direct=real_enabled && enabled("COMPQSIM_REAL_WIRE_DIRECT");
  const bool real_budget_quote=real_direct && enabled("COMPQSIM_PFPL_REAL_BUDGET_QUOTE");
  const bool real_joint=real_direct && enabled("COMPQSIM_REAL_WIRE_JOINT");
  const bool real_grid_after_single = enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI_AFTER_SINGLE");
  const bool real_grid_multi = real_grid_after_single || enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI");
  const unsigned real_grid_capacity = !real_direct ? 0u : real_grid_multi
      ? real_codec::max_local_grid_blocks : unsigned(enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID"));
  const bool defer_real_local_grid=shared_prekey_route_enabled() &&
      enabled("COMPQSIM_UNIFIED_CERTIFIED_COMMIT") && !compression::triangle_comparison_requested();
  std::unique_ptr<real_codec::LocalGridWorkspace> real_local_grid =
      real_grid_capacity && !defer_real_local_grid
      ? std::make_unique<real_codec::LocalGridWorkspace>(real_grid_capacity) : nullptr;
  const bool real_preview=real_enabled && (real_direct || enabled("COMPQSIM_REAL_WIRE_PREVIEW"));
  std::unique_ptr<real_codec::RealPreviewReadback> real_preview_readback =
      real_preview && enabled("COMPQSIM_REAL_PREVIEW_READBACK")
      ? std::make_unique<real_codec::RealPreviewReadback>(count) : nullptr;
  std::uint64_t real_source_active = 0;
  double real_source_n = 0.;
  bool real_source_has_imaginary = false;
  std::uint64_t live_real_reference=0;
  bool live_real_reference_raw=false;
  bool defer_real_stock=false, live_real_stock_deferred=false;
  LiveRealStockWins live_real_stock_wins=nullptr;
  bool live_stock_selected_before_pack=false;
  RealBudgetRoute live_real_route=RealBudgetRoute::kCompare;
  bool route_at_real_preview=false;
  bool shared_prekey_real=false;
  unsigned shared_real=0, shared_generic=0, shared_unpriced=0;
  unsigned shared_no_plan=0, shared_real_fallback=0, shared_real_encoded=0;
  unsigned route_real=0, routed_real=0;
  real_codec::Stats real_stats;
  Offer offer{0.,1.,1.};
  pinned::Device<float2> reps;
  pinned::Device<unsigned> labels;
  pinned::Device<Initial> reduced;
  pinned::Device<double> pilot;
  pinned::Device<real_pfpl::Chunk> chunks;
  pinned::Device<real_pfpl::Block> sizes;
  pinned::Device<byte> scratch,nested;
  pinned::Device<Reload> reload;
  pinned::Device<real_pfpl::DecodeItem> decode_items;
  pinned::Device<unsigned> bits,failures;
  pinned::Device<native_bit_rate::Chunk> quotes;
  pinned::Device<unsigned> real_dither_rice_masks;
  pinned::Device<real_pfpl::RealRicePlanCache> real_rice_plans;
  std::vector<Initial> host_totals;
  std::vector<double> host_pilot;
  std::vector<real_pfpl::Block> host_sizes;
  std::vector<Reload> host_reload;
  std::vector<native_bit_rate::Chunk> host_quotes;
  std::vector<unsigned> expected;
  std::vector<PlanarEncodeResult> results;
  const bool shadow_structure=enabled("COMPQSIM_SHADOW_DEBIT");
  std::size_t shadow_stage=std::numeric_limits<std::size_t>::max(), shadow_window=0;
  const bool template_budget_quote=enabled("COMPQSIM_PFPL_TEMPLATE_BUDGET_QUOTE");
  BudgetStockQuote budget_stock_quote=nullptr;
  void* budget_stock_quote_user=nullptr;
};

NativeStructureCodec::NativeStructureCodec(std::size_t capacity,hipStream_t stream)
    : impl_(std::make_unique<Impl>(capacity,stream)) {
  if (enabled("COMPQSIM_INDEX_TEMPLATE"))
    impl_->templates=std::make_unique<TemplateEngine>(capacity,stream);
}
NativeStructureCodec::~NativeStructureCodec()=default;

std::uint64_t NativeStructureCodec::device_bytes(std::size_t count) {
  const auto real_preview_bytes = enabled("COMPQSIM_REAL_PREVIEW_READBACK") && enabled("COMPQSIM_REAL_WIRE") &&
      (enabled("COMPQSIM_REAL_WIRE_DIRECT") || enabled("COMPQSIM_REAL_WIRE_PREVIEW"))
      ? count*(sizeof(real_codec::RealPreviewRecord)+
          real_codec::preview_split_parts*sizeof(real_codec::RealPreviewPartial)) : 0u;
  const bool multi = enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI") ||
      enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID_MULTI_AFTER_SINGLE");
  const auto grid_capacity = multi ? real_codec::max_local_grid_blocks :
      unsigned(enabled("COMPQSIM_REAL_WIRE_LOCAL_GRID"));
  const auto real_rice_cache_bytes=enabled("COMPQSIM_PROOF_REAL_DITHER_FAST_RATE")
      ? count*real_pfpl::kChunksPerBlock*sizeof(real_pfpl::RealRicePlanCache) : 0u;
  return real_preview_bytes + real_rice_cache_bytes +
      real_codec::LocalGridWorkspace::device_bytes(grid_capacity) +
      (enabled("COMPQSIM_INDEX_TEMPLATE") ? TemplateEngine::device_bytes(count) : 0u) +
      count*(2*real_pfpl::kBlockBytes+sizeof(Initial)+
                 real_codec::kPilotValuesPerBlock*sizeof(double)+real_pfpl::kChunksPerBlock*sizeof(real_pfpl::Chunk)+sizeof(real_pfpl::Block)+
                 real_pfpl::kBlockBytes+real_pfpl::kStride+sizeof(Reload)+sizeof(real_pfpl::DecodeItem)+sizeof(unsigned)+
                 (enabled("COMPQSIM_REAL_WIRE") ?
                  pinned::kChunksPerBlock*sizeof(native_bit_rate::Chunk) : 0u))+
      sizeof(unsigned);
}
std::uint64_t NativeStructureCodec::host_bytes(std::size_t count) {
  const auto real_preview_bytes = enabled("COMPQSIM_REAL_PREVIEW_READBACK") && enabled("COMPQSIM_REAL_WIRE") &&
      (enabled("COMPQSIM_REAL_WIRE_DIRECT") || enabled("COMPQSIM_REAL_WIRE_PREVIEW"))
      ? sizeof(real_codec::RealPreviewReadback)+count*sizeof(real_codec::RealPreviewRecord) : 0u;
  return real_preview_bytes +
      (enabled("COMPQSIM_INDEX_TEMPLATE") ? TemplateEngine::host_bytes(count) : 0u) +
      sizeof(Impl)+count*(sizeof(Initial)+real_codec::kPilotValuesPerBlock*sizeof(double)+sizeof(real_pfpl::Block)+
                            sizeof(Reload)+sizeof(PlanarEncodeResult)+sizeof(unsigned)+
                            (enabled("COMPQSIM_REAL_WIRE") ? pinned::kChunksPerBlock*sizeof(native_bit_rate::Chunk) : 0u));
}
void NativeStructureCodec::configure(Offer offer, std::size_t stage) {
  auto& p=*impl_;
  p.offer=offer;
  if (p.shadow_structure && p.shadow_stage!=stage) {
    p.shadow_stage=stage;
    p.shadow_window=0;
  }
  if (p.templates) p.templates->stage=stage;
}

bool NativeStructureCodec::encode_batch(const std::vector<ConstComplexView>& views,double stock_bound,
                                   const BlockId* ids,BudgetStockQuote stock_quote,void* stock_quote_user,
                                   bool defer_real_stock,LiveRealStockWins live_real_stock_wins) {
  auto& p=*impl_;
  const auto shadow_call=p.shadow_structure ? p.shadow_window++ : 0;
  const auto report_structure=[&](bool returned) {
    if (p.shadow_structure && returned) {
      for (std::size_t i=0;i<views.size();++i) {
        const auto& out=p.results[i];
        const auto& m=out.quality.moments;
        const auto& meta=out.meta;
        const auto bytes=communication::envelope_header_size(meta)+meta.payload_len;
        std::fprintf(stderr,
            "SHADOW_STRUCTURE stage=%zu window=%zu id_valid=%u block=%llu slot=%zu kind=%s"
            " n=%.17g q=%.17g mr=%.17g mi=%.17g e=%.17g bytes=%llu"
            " projection_valid=0 axis=0 proj_n=0 proj_q=0 proj_mr=0 proj_mi=0 proj_e=0"
            " quote_valid=0 stock_quote=0\n",
            p.shadow_stage,shadow_call,unsigned(ids!=nullptr),
            static_cast<unsigned long long>(ids ? ids[i] : 0),i,meta.codec.c_str(),
            m.n,m.o,m.d_re,m.d_im,m.e,static_cast<unsigned long long>(bytes));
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
  struct ResetBudgetStockQuote {
    Impl& impl;
    ~ResetBudgetStockQuote() {
      impl.budget_stock_quote=nullptr;
      impl.budget_stock_quote_user=nullptr;
      impl.defer_real_stock=false;
      impl.live_real_stock_wins=nullptr;
    }
  } reset_stock_quote{p};
  p.live_real_reference=0;
  p.live_real_reference_raw=false;
  p.live_real_stock_deferred=false;
  p.real_source_n=0.;
  p.real_source_has_imaginary=false;
  p.real_source_active=0;
  if (!(p.offer.direction>0.)) return false;
  if (views.empty() || views.size()>p.count || !views.front().aos)
    throw std::invalid_argument("compqsim: invalid structure codec views");
  for (std::size_t i=0;i<views.size();++i)
    if (views[i].aos!=views.front().aos+i*kIn)
      throw std::invalid_argument("compqsim: structure codec views must be contiguous b16");
  const auto blocks=unsigned(views.size());
  const auto* source=views.front().aos;
  const auto start=std::chrono::steady_clock::now();
  if (p.templates && (!p.template_budget_quote || p.budget_stock_quote) &&
      p.templates->encode(source,blocks,p.offer,stock_bound,p.results,ids,
                          p.template_budget_quote ? p.budget_stock_quote : nullptr,
                          p.budget_stock_quote_user)) {
    p.results[0].stats.compress_ms=
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return report_structure(true);
  }
  if (!p.real_enabled) return false;
  const bool shared_route_scope=shared_prekey_route_enabled() && stock_quote && stock_bound==0. &&
      p.real_direct && p.real_budget_quote;
  if (shared_route_scope) {
    if (!p.templates || !p.templates->shared_route_ready ||
        p.templates->real_route!=RealBudgetRoute::kReal) {
      ++p.shared_generic;
      p.shared_unpriced+=!p.templates || !p.templates->shared_route_ready;
      return false;
    }
    p.real_source_n=p.templates->screened_n;
    p.real_source_has_imaginary=p.templates->screened_has_imaginary;
    p.real_source_active=p.templates->screened_active;
    p.shared_prekey_real=true;
    ++p.shared_real;
  } else {
    hipLaunchKernelGGL(measure_real_source,dim3(blocks),dim3(256),0,p.queue,source,p.reduced.data);
    pinned::check(hipGetLastError());
    p.get(p.host_totals.data(),p.reduced.data,blocks);
    p.wait();
    Initial source_moments{};
    for (unsigned i=0;i<blocks;++i) source_moments=add(source_moments,p.host_totals[i]);
    p.real_source_n=source_moments.n;
    p.real_source_has_imaginary=source_moments.imaginary_bits!=0u;
    p.real_source_active=source_moments.active;
    if (p.defer_real_stock && p.real_direct && p.real_budget_quote && p.templates &&
        p.real_source_n>0. && !p.real_source_has_imaginary) {
      p.route_at_real_preview=real_budget_route_v3_enabled();
      p.live_real_route=p.templates->real_route;
      p.route_real+=p.live_real_route==RealBudgetRoute::kReal;
    }
  }
  const bool accepted_real=real_codec::encode(p,source,blocks,stock_bound,ids);
  if (p.shared_prekey_real) {
    p.shared_real_encoded+=accepted_real;
    p.shared_real_fallback+=!accepted_real;
  }
  return report_structure(accepted_real && !p.live_stock_selected_before_pack);
}

const PlanarEncodeResult& NativeStructureCodec::at(std::size_t index) const {
  return impl_->results.at(index);
}

void NativeStructureCodec::decode(const NativeDecodeItem* items,std::size_t count) {
  auto& p=*impl_;
  if (!count || count>p.count) throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  if (compression::is_real_projection_codec(items[0].meta->codec)) {
    real_codec::decode(p, items, unsigned(count));
    return;
  }
  if (items[0].meta->codec == compression::kCodecTemplate) {
    if (!p.templates) throw std::runtime_error("compqsim: template runtime is disabled");
    p.templates->decode(items,count);
    return;
  }
  throw std::invalid_argument("compqsim: unsupported structure codec reload");
}

std::uint64_t NativeStructureCodec::real_comparison_quote() const {
  return impl_->live_real_reference;
}

bool NativeStructureCodec::real_comparison_was_raw() const {
  return impl_->live_real_reference_raw;
}

void NativeStructureCodec::configure_budget_route_window(long double direction) {
  if (auto* templates=impl_->templates.get()) {
    templates->route_stock_affine_direction=direction;
  }
}

void NativeStructureCodec::configure_real_residual(long double cap, long double credit) {
  impl_->offer.residual_cap=cap;
  impl_->offer.credit=credit;
}

void NativeStructureCodec::configure_budget_route_stage(double energy,std::uint64_t amplitudes) {
  if (auto* templates=impl_->templates.get()) {
    templates->route_stage_energy=energy;
    templates->route_stage_amplitudes=amplitudes;
  }
}

bool NativeStructureCodec::real_comparison_deferred() const {
  return impl_->live_real_stock_deferred;
}

void NativeStructureCodec::report_trial() {
  auto& p=*impl_;
  if (p.templates) p.templates->report();
  if (p.route_real)
    std::fprintf(stderr,"PFPL_REAL_ROUTE real=%u stock=0 real_only=%u stock_only=0\n",
                 p.route_real,p.routed_real);
  p.route_real=p.routed_real=0;
  if (p.shared_real || p.shared_generic)
    std::fprintf(stderr,"SHARED_PREKEY_ROUTE real=%u generic=%u unpriced=%u no_plan=%u "
                        "real_fallback=%u real_encoded=%u\n",
                 p.shared_real,p.shared_generic,p.shared_unpriced,p.shared_no_plan,
                 p.shared_real_fallback,p.shared_real_encoded);
  p.shared_real=p.shared_generic=p.shared_unpriced=0;
  p.shared_no_plan=p.shared_real_fallback=p.shared_real_encoded=0;
  real_codec::report(p.real_stats);
}

}  // namespace compqsim::backend::hip
