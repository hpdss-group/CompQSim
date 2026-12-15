#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/codec/planar_bound.hpp"
#include "backend/hip/codec/native_real_codec.hpp"
#include "backend/hip/codec/native_bit_rate.hpp"
#include "backend/hip/codec/native_template_hip.hpp"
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
#include <string_view>

namespace compqsim::backend::hip {
namespace {
namespace real = native_real_codec;
namespace pinned = native_codec::bit_packets;
namespace pattern = compq_template;
using native_codec::detail::byte;
using native_codec::detail::CS;
using native_codec::detail::TPB;
using native_codec::detail::d_QABS_4;

bool enabled(const char* key) {
  // Production algorithm selection is compiled in. Environment variables remain
  // only for diagnostics (receipts/key replay) and A/B study toggles.
  const std::string_view name(key);
  static constexpr std::string_view production[] = {
      "COMPQSIM_REAL_WIRE", "COMPQSIM_INDEX_TEMPLATE", "COMPQSIM_TEMPLATE_SCREEN",
      "COMPQSIM_PROOF_REAL_DITHER", "COMPQSIM_PROOF_REAL_DITHER_FAST_RATE",
      "COMPQSIM_PROOF_REAL_DITHER_FUSE_RELOAD", "COMPQSIM_PROOF_REAL_DITHER_RECODE",
      "COMPQSIM_PROOF_SHARED_QUANT", "COMPQSIM_PFPL_RICE", "COMPQSIM_PFPL_PREDICT",
      "COMPQSIM_DITHER_MOMENT_NOMINATION"};
  for (const auto entry : production)
    if (name == entry) return true;
  const auto* value=std::getenv(key);
  return value && std::strcmp(value,"1")==0;
}

constexpr unsigned kIn = compression::real_wire::amplitudes;
using Reload = real::RealDecodeItem;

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
// General codec windows still participate in the outer measured stage gate.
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
  return std::min(nominal,real_residual_allowance(offer,n));
}

inline bool label_range(double source_norm, float bound) {
  return std::sqrt(source_norm) * double(.5f / bound) < 0x1p31 * (1. - 0x1p-20);
}

bool real_nearest_pitch(double n,std::uint64_t active,double budget,float& half) {
  if (!(budget>0.) || !active) return false;
  // Guard the rounded reciprocal and the signed integer conversion in QABS.
  const double grid_floor=std::max(double(std::numeric_limits<float>::min()),
                                 std::sqrt(n)/(2.*0x1p31*(1.-0x1p-18)));
  return normalize_bound(std::max(std::sqrt(3.*budget/double(active)),grid_floor),half) &&
      label_range(n,half);
}

bool real_dither_pitch(double n,long double active,NativeStructureCodec::Offer offer,float& half) {
  if (!(n>0. && active>0.)) return false;
  const double budget=real_nominal_allowance(offer,n);
  const auto second_moment=active/3.L+std::sqrt(19.L*4.L*active/45.L);
  return budget>0. && normalize_bound(double(std::sqrt(budget/second_moment)),half) &&
      std::sqrt(n)/(2.*double(half))<double((1u<<22)-2u);
}

bool real_accepts(Initial m,NativeStructureCodec::Offer offer) {
  if (!std::isfinite(m.m.mr) || !std::isfinite(m.m.mi)) return false;
  // Use the same outward-rounded residual and incoming credit as the stage.
  return m.n>0. && m.m.q>0. && compression::unified_window::guarded_proposal_accepts(
      {m.n,m.m.q,m.m.e},0.L,0.L,offer.norm_lo,offer.norm_hi,offer.credit,offer.residual_cap,
      nullptr,offer.bound);
}
}

#include "backend/hip/codec/prekey_rate_v2.inc"
#include "backend/hip/codec/native_template_engine.inc"
#include "backend/hip/codec/native_real_wire.inc"

}  // namespace

struct NativeStructureCodec::Impl {
  std::unique_ptr<TemplateEngine> templates;
  Impl(std::size_t count,hipStream_t queue,
       std::vector<compression::TemplateHintRecipe> template_hints)
      : count(count), real_workspace(count,queue,enabled("COMPQSIM_REAL_WIRE")),
        prekey_route(count,queue,enabled("COMPQSIM_INDEX_TEMPLATE"),bool(real_workspace.encoder)),
        results(count), template_hints(std::move(template_hints)) {}

  const std::size_t count;
  real_codec::Workspace real_workspace;
  RealPrekeyRoute prekey_route;
  unsigned shared_real=0, shared_generic=0, shared_unpriced=0;
  unsigned shared_real_fallback=0, shared_real_encoded=0;
  Offer offer{0.,1.,1.,-1.L,0.L,{}};
  std::vector<PlanarEncodeResult> results;
  std::vector<compression::TemplateHintRecipe> template_hints;
  std::size_t shadow_stage=std::numeric_limits<std::size_t>::max(), shadow_window=0;
};

NativeStructureCodec::NativeStructureCodec(std::size_t capacity,hipStream_t stream,
                                           std::vector<compression::TemplateHintRecipe> template_hints)
    : impl_(std::make_unique<Impl>(capacity,stream,std::move(template_hints))) {
  if (enabled("COMPQSIM_INDEX_TEMPLATE"))
    impl_->templates=std::make_unique<TemplateEngine>(capacity,stream,std::move(impl_->template_hints));
}
NativeStructureCodec::~NativeStructureCodec()=default;

std::uint64_t NativeStructureCodec::device_bytes(std::size_t count) {
  const bool templates=enabled("COMPQSIM_INDEX_TEMPLATE");
  const bool real_enabled=enabled("COMPQSIM_REAL_WIRE");
  return real_codec::Workspace::device_bytes(count,real_enabled) +
      RealPrekeyRoute::device_bytes(count,templates,real_enabled) +
      (templates ? TemplateEngine::device_bytes(count) : 0u);
}
std::uint64_t NativeStructureCodec::host_bytes(std::size_t count) {
  const bool templates=enabled("COMPQSIM_INDEX_TEMPLATE");
  const bool real_enabled=enabled("COMPQSIM_REAL_WIRE");
  return real_codec::Workspace::host_bytes(count,real_enabled) +
      RealPrekeyRoute::host_bytes(count,templates,real_enabled) +
      (templates ? TemplateEngine::host_bytes(count) : 0u) +
      sizeof(Impl)+count*sizeof(PlanarEncodeResult);
}
void NativeStructureCodec::configure(Offer offer, std::size_t stage) {
  auto& p=*impl_;
  p.offer=offer;
  if (compression::shadow_debit_enabled() && p.shadow_stage!=stage) {
    p.shadow_stage=stage;
    p.shadow_window=0;
  }
  if (p.templates) p.templates->stage=stage;
}

bool NativeStructureCodec::encode_batch(const std::vector<ConstComplexView>& views,const BlockId* ids,
                                        BudgetStockQuote stock_quote,void* stock_quote_user) {
  auto& p=*impl_;
  const bool shadow=compression::shadow_debit_enabled();
  const auto shadow_call=shadow ? p.shadow_window++ : 0;
  const auto report_structure=[&](bool returned) {
    if (shadow && returned) {
      for (std::size_t i=0;i<views.size();++i) {
        const auto& out=p.results[i];
        const auto& m=out.quality.moments;
        const auto& meta=out.meta;
        const auto bytes=communication::envelope_header_size(meta)+meta.payload_len;
        std::fprintf(stderr,
            "SHADOW_STRUCTURE stage=%zu window=%zu id_valid=%u block=%llu slot=%zu kind=%s"
            " n=%.17g q=%.17g mr=%.17g mi=%.17g e=%.17g bytes=%llu\n",
            p.shadow_stage,shadow_call,unsigned(ids!=nullptr),
            static_cast<unsigned long long>(ids ? ids[i] : 0),i,meta.codec.c_str(),
            m.n,m.o,m.d_re,m.d_im,m.e,static_cast<unsigned long long>(bytes));
      }
    }
    return returned;
  };
  if (!stock_quote || !(p.offer.direction>0.)) return false;
  if (views.empty() || views.size()>p.count || !views.front().aos)
    throw std::invalid_argument("compqsim: invalid structure codec views");
  for (std::size_t i=0;i<views.size();++i)
    if (views[i].aos!=views.front().aos+i*kIn)
      throw std::invalid_argument("compqsim: structure codec views must be contiguous b16");
  const auto blocks=unsigned(views.size());
  const auto* source=views.front().aos;
  const auto start=std::chrono::steady_clock::now();
  auto screen=TemplateScreen::kSkipped;
  RealPrekeyRoute::Screen screened;
  auto route=RealBudgetRoute::kStock;
  bool priced=false;
  auto* const real_encoder=p.real_workspace.encoder.get();
  const bool can_quote=real_encoder && p.prekey_route.can_quote() && p.offer.residual_cap>=0.L;
  const bool screen_templates=p.templates && p.templates->screen_enabled && !p.templates->has_phase_hint();
  if (screen_templates || (!p.templates && can_quote)) {
    static_assert(sizeof(pattern::ScreenEnergy)<=sizeof(pattern::BlockProposals));
    static_assert(alignof(pattern::ScreenEnergy)<=alignof(pattern::BlockProposals));
    auto* totals=p.templates ? (p.prekey_route.can_quote()
        ? reinterpret_cast<pattern::ScreenEnergy*>(p.templates->simple.data) : nullptr)
        : p.prekey_route.standalone_screen();
    screened=p.prekey_route.screen(source,blocks,p.offer,p.templates ? p.templates->faults.data : nullptr,totals);
    if (p.templates)
      screen=screened.maybe_viable ? TemplateScreen::kViable : TemplateScreen::kRejected;
    // Keep the original template-first ordering, even for the use-off
    // ablation. Standalone Real has no template proposal to rule out.
    if (can_quote && (!p.templates || screen==TemplateScreen::kRejected) &&
        !screened.input.imaginary_bits && screened.input.n>0. && std::isfinite(screened.input.n)) {
      route=p.prekey_route.quote(source,blocks,p.offer,screened.input,totals,real_encoder->quotes.data);
      priced=true;
    }
  }
  if (p.templates && p.templates->encode(source,blocks,p.offer,p.results,ids,stock_quote,stock_quote_user,screen)) {
    p.results[0].stats.compress_ms=
        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    return report_structure(true);
  }
  if (!real_encoder || !shared_prekey_route_enabled() || p.offer.residual_cap<0.L) return false;
  if (route!=RealBudgetRoute::kReal) {
    ++p.shared_generic;
    p.shared_unpriced+=!priced;
    return false;
  }
  ++p.shared_real;
  const bool accepted_real=real_codec::encode(p.real_workspace,source,blocks,ids,screened.input,
                                              p.offer,p.results);
  p.shared_real_encoded+=accepted_real;
  p.shared_real_fallback+=!accepted_real;
  return report_structure(accepted_real);
}

const PlanarEncodeResult& NativeStructureCodec::at(std::size_t index) const {
  return impl_->results.at(index);
}

void NativeStructureCodec::decode(const NativeDecodeItem* items,std::size_t count) {
  auto& p=*impl_;
  if (!count || count>p.count) throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  if (compression::is_real_projection_codec(items[0].meta->codec)) {
    real_codec::decode(p.real_workspace, items, unsigned(count));
    return;
  }
  if (items[0].meta->codec == compression::kCodecTemplate) {
    if (!p.templates) throw std::runtime_error("compqsim: template runtime is disabled");
    p.templates->decode(items,count);
    return;
  }
  throw std::invalid_argument("compqsim: unsupported structure codec reload");
}

void NativeStructureCodec::configure_budget_route_window(long double direction) {
  impl_->prekey_route.stock_affine_direction=direction;
}

void NativeStructureCodec::configure_real_residual(long double cap, long double credit) {
  impl_->offer.residual_cap=cap;
  impl_->offer.credit=credit;
}

void NativeStructureCodec::configure_budget_route_stage(double energy,std::uint64_t amplitudes) {
  impl_->prekey_route.stage_energy=energy;
  impl_->prekey_route.stage_amplitudes=amplitudes;
}

void NativeStructureCodec::report_trial() {
  auto& p=*impl_;
  p.prekey_route.report(p.templates && p.templates->screen_windows);
  if (p.templates) p.templates->report();
  if (p.shared_real || p.shared_generic) {
    const auto* encoder=p.real_workspace.encoder.get();
    std::fprintf(stderr,"%s real=%u generic=%u unpriced=%u no_plan=%u "
                        "real_fallback=%u real_encoded=%u\n",
                 deterministic_prekey_route_enabled() ? "REAL_PREKEY_ROUTE" : "SHARED_PREKEY_ROUTE",
                 p.shared_real,p.shared_generic,p.shared_unpriced,encoder ? encoder->no_plan : 0u,
                 p.shared_real_fallback,p.shared_real_encoded);
  }
  p.shared_real=p.shared_generic=p.shared_unpriced=0;
  p.shared_real_fallback=p.shared_real_encoded=0;
  if (auto* encoder=p.real_workspace.encoder.get()) {
    encoder->no_plan=0;
    real_codec::report(encoder->stats);
  }
}

}  // namespace compqsim::backend::hip
