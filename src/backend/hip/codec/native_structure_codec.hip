#include "compression/quality/pitch_nomination.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/codec/planar_bound.hpp"
#include "backend/hip/codec/native_real_codec.hpp"
#include "backend/hip/codec/native_bit_rate.hpp"
#include "backend/hip/codec/native_template_hip.hpp"
#include "compression/envelope_format.hpp"
#include "compression/native_real_wire.hpp"
#include "backend/hip/codec/engine/dither_entropy.hpp"
#include "compression/quality/moments.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <cerrno>
#include <sys/random.h>
#include <stdexcept>

namespace compqsim::backend::hip {
namespace {
namespace real = native_real_codec;
namespace pinned = native_codec::bit_packets;
namespace pattern = compq_template;
using native_codec::detail::byte;
using native_codec::detail::CS;
using native_codec::detail::TPB;

// Production algorithm selection is compiled in (Real wire, templates and
// the dither routes are unconditional). The only remaining environment
// switch in this codec is deterministic dither key replay (golden
// baseline); it arrives via the RuntimeSwitches snapshot threaded through
// the HipExecutionContext constructor, never by re-reading the environment.

using Reload = real::RealDecodeItem;

// Pack one SoA logical block into contiguous AoS scratch so the template
// and Real kernels keep their single AoS source path for both layouts.
__global__ void pack_soa_view(ConstComplexView source, float2* destination, unsigned amplitudes) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < amplitudes;
       i += gridDim.x * blockDim.x)
    destination[i] = load<WorkspaceLayout::kSoA>(source, i);
}

struct Moment { double q, mr, mi, e; };
struct Initial { double n; Moment m; std::uint64_t active; unsigned imaginary_bits; };

__host__ __device__ Initial add(Initial a, Initial b) {
  return {a.n+b.n,{a.m.q+b.m.q,a.m.mr+b.m.mr,a.m.mi+b.m.mi,a.m.e+b.m.e},a.active+b.active,a.imaginary_bits|b.imaginary_bits};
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

// The single proposal-acceptance rule shared by Real candidates and
// lossy Product candidates: both map their measured moments into the
// same guarded window check against the same current offer. Callers
// must have checked the nonfinite flag of the raw input separately;
// here a flagged or non-finite moment set never accepts.
bool unified_proposal_accepts(const compression::QualityMoments& m,
                              NativeStructureCodec::Offer offer) {
  if (!(m.n > 0. && m.o > 0.) || m.nonfinite || !std::isfinite(m.d_re) ||
      !std::isfinite(m.d_im))
    return false;
  compression::unified_window::Moments u;
  u.n = m.n;
  u.q = m.o;
  u.error = m.e;
  return compression::unified_window::guarded_proposal_accepts(
      u, offer.credit, offer.residual_cap, nullptr, offer.bound);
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

bool real_dither_pitch(double n,long double active,NativeStructureCodec::Offer offer,float& half) {
  if (!(n>0. && active>0.)) return false;
  const double budget=real_nominal_allowance(offer,n);
  const auto second_moment=compression::dither_second_moment(active);
  return budget>0. && normalize_bound(double(std::sqrt(budget/second_moment)),half) &&
      std::sqrt(n)/(2.*double(half))<double((1u<<22)-2u);
}

bool real_accepts(Initial m,NativeStructureCodec::Offer offer) {
  // Same outward-rounded residual and incoming credit as the stage,
  // through the shared moment-mapping entry (no copied formula).
  return unified_proposal_accepts({m.n, m.m.q, m.m.mr, m.m.mi, m.m.e, 0}, offer);
}
}

#include "backend/hip/codec/prekey_rate_v2.inc"
#include "backend/hip/codec/native_template_engine.inc"
#include "backend/hip/codec/native_real_wire.inc"

}  // namespace

struct NativeStructureCodec::Impl {
  std::unique_ptr<TemplateEngine> templates;
  Impl(std::size_t count,hipStream_t queue,
       bool dither_key_replay,unsigned amplitudes,WorkspaceLayout layout,bool contiguous_aos)
      : count(count), amplitudes_(amplitudes), layout_(layout),
        real_workspace(count,queue,dither_key_replay,amplitudes,layout),
        prekey_route(count,queue,amplitudes), packed_source(contiguous_aos ? 0 : count*amplitudes),
        results(count) {}

  const std::size_t count;
  const unsigned amplitudes_;
  const WorkspaceLayout layout_;
  real_codec::Workspace real_workspace;
  RealPrekeyRoute prekey_route;
  // AoS packing scratch for non-contiguous/SoA encode windows.
  pinned::Device<float2> packed_source;
  Offer offer{0.,1.,1.,-1.L,0.L,{}};
  std::vector<PlanarEncodeResult> results;
  // 编排子步骤间状态(screen 写入,propose/pack/real 尾部消费)。
  const float2* encode_source_=nullptr;
  unsigned encode_blocks_=0;
  Initial screen_input_{};  // whole-window screen aggregate (Real probe pitch)
  // Per-block screen rows and Real nominations from the shared probe:
  // Product priors never gate these (they only nominate Product fits).
  std::vector<pattern::BlockFeatures> features_;
  std::vector<NativeInputStats> scanned_;
  bool scanned_contiguous_aos_ = false;
  std::vector<char> real_selected_;
};

NativeStructureCodec::NativeStructureCodec(std::size_t capacity,hipStream_t stream,
                                           std::vector<StageProductPrior> stage_priors,
                                           bool dither_key_replay,unsigned amplitudes,
                                           WorkspaceLayout layout, bool contiguous_aos)
    : impl_(std::make_unique<Impl>(capacity,stream,dither_key_replay,amplitudes,layout,
                                   contiguous_aos)) {
  impl_->templates=std::make_unique<TemplateEngine>(capacity,stream,std::move(stage_priors),
                                                   amplitudes,layout);
}
NativeStructureCodec::~NativeStructureCodec()=default;

void NativeStructureCodec::reset_for_run(std::vector<StageProductPrior> stage_priors) {
  impl_->templates->priors = std::move(stage_priors);
  impl_->templates->stage = 0;
  impl_->templates->offer = {};
  impl_->prekey_route.reset();
  impl_->offer = {0., 1., 1., -1.L, 0.L, {}};
  impl_->encode_source_ = nullptr;
  impl_->encode_blocks_ = 0;
  impl_->screen_input_ = {};
  impl_->scanned_contiguous_aos_ = false;
  impl_->features_.clear();
  impl_->scanned_.clear();
  impl_->real_selected_.clear();
}

std::uint64_t NativeStructureCodec::device_bytes(std::size_t count, unsigned amplitudes,
                                                  bool contiguous_aos) {
  return real_codec::Workspace::device_bytes(count, amplitudes) +
      RealPrekeyRoute::device_bytes(count) +
      TemplateEngine::device_bytes(count, amplitudes) +
      (contiguous_aos ? 0 : std::uint64_t(count)*amplitudes*sizeof(float2));
}
std::uint64_t NativeStructureCodec::host_bytes(std::size_t count, unsigned amplitudes) {
  return real_codec::Workspace::host_bytes(count, amplitudes) +
      RealPrekeyRoute::host_bytes(count) +
      TemplateEngine::host_bytes(count) +
      sizeof(Impl) + count * (sizeof(PlanarEncodeResult) + sizeof(pattern::BlockFeatures) +
                              sizeof(NativeInputStats) + sizeof(char));
}
void NativeStructureCodec::configure(Offer offer, std::size_t stage) {
  auto& p=*impl_;
  p.offer=offer;
  p.templates->stage=stage;
  p.templates->offer=offer;
  p.prekey_route.reset();
}

std::optional<NativeStructureCodec::TemplateCandidate> NativeStructureCodec::generate_candidate(
    const std::vector<ConstComplexView>& views, const BlockId* ids,
    std::size_t consecutive) {
  auto& p=*impl_;
  screen(views, consecutive);
  const auto bytes=propose_templates(ids);
  if (!bytes) return std::nullopt;
  return TemplateCandidate{*bytes, p.templates->candidate_blocks()};
}

std::optional<PlanarEncodeResult> NativeStructureCodec::template_fact(
    std::size_t index) const {
  const auto& p=*impl_;
  if (index>=p.encode_blocks_ || !p.templates->candidate(unsigned(index)))
    return std::nullopt;
  return p.templates->preview(unsigned(index));
}

std::vector<char> NativeStructureCodec::nominate_real() {
  auto& p=*impl_;
  std::vector<char> selected(p.encode_blocks_, 0);
  if (!p.encode_source_ || !p.prekey_route.can_quote() ||
      p.offer.residual_cap<0.L || !(p.screen_input_.n>0.) ||
      !std::isfinite(p.screen_input_.n))
    return selected;
  // Only blocks without a template candidate may probe Real; a template
  // hit (even one that later loses the exact comparison) never nominates.
  std::vector<char> mask(p.encode_blocks_, 0);
  bool any=false;
  for (unsigned i=0;i<p.encode_blocks_;++i) {
    const bool ok = i<p.features_.size() && !p.templates->candidate(i) &&
        p.features_[i].finite && p.features_[i].active_components && p.features_[i].is_real &&
        p.features_[i].norm>0. && std::isfinite(p.features_[i].norm);
    mask[i]=char(ok);
    any = any || ok;
  }
  if (!any) return selected;
  auto rows = p.features_;
  bool all_unmasked = true;
  for (unsigned i = 0; i < p.encode_blocks_ && i < rows.size(); ++i) {
    if (!mask[i]) {
      if (rows[i].active_components) all_unmasked = false;
      rows[i] = {};
    }
  }
  const auto quoted = p.prekey_route.quote_real_window(
      p.encode_source_, p.encode_blocks_, p.offer, p.screen_input_, rows, all_unmasked);
  for (unsigned i=0;i<p.encode_blocks_ && i<quoted.size();++i)
    selected[i]=char(mask[i] && quoted[i]);
  p.real_selected_=selected;
  return selected;
}

void NativeStructureCodec::pack_templates(const std::vector<char>& mask) {
  auto& p=*impl_;
  if (!p.encode_source_) return;
  p.templates->pack(p.encode_blocks_, p.results, mask);
}

std::vector<char> NativeStructureCodec::pack_real_candidates(
    const std::vector<char>& mask) {
  auto& p=*impl_;
  std::vector<char> available(p.encode_blocks_, 0);
  if (!p.encode_source_) return available;
  const unsigned blocks=p.encode_blocks_;
  const auto nominated=[&](unsigned i) {
    return i<mask.size() && mask[i] && i<p.real_selected_.size() &&
        p.real_selected_[i] && !p.templates->candidate(i);
  };
  // Batched by consecutive runs of Real-nominated blocks. A run whose
  // encode is infeasible (raw chunk, pitch or aggregate acceptance)
  // yields no candidate.
  for (unsigned i=0;i<blocks;) {
    if (!nominated(i)) { ++i; continue; }
    unsigned end=i+1;
    while (end<blocks && nominated(end)) ++end;
    Initial subset{};
    for (unsigned k=i;k<end;++k) {
      subset.n+=p.features_[k].norm;
      subset.active+=p.features_[k].active_components;
    }
    if (real_codec::encode(p.real_workspace,
                           p.encode_source_+std::size_t(i)*p.amplitudes_, end-i,
                           subset, p.offer, &p.results[i], i)) {
      for (unsigned k=i;k<end;++k) available[k]=1;
    }
    i=end;
  }
  return available;
}

void NativeStructureCodec::screen(const std::vector<ConstComplexView>& views,
                                  std::size_t consecutive) {
  auto& p=*impl_;
  p.encode_source_=nullptr;
  p.features_.clear();
  p.scanned_.clear();
  p.scanned_contiguous_aos_=false;
  p.real_selected_.clear();
  if (!(p.offer.direction>0.)) return;
  if (views.empty() || views.size()>p.count)
    throw std::invalid_argument("compqsim: invalid structure codec views");
  for (const auto& view : views) {
    const bool valid = p.layout_ == WorkspaceLayout::kAoS
        ? view.aos != nullptr
        : view.real && view.imaginary;
    if (!valid) throw std::invalid_argument("compqsim: invalid structure codec views");
  }
  const auto blocks=unsigned(views.size());
  // Contiguous AoS windows are read in place; every other window (SoA, or
  // AoS blocks from disjoint buffers) is packed once into AoS scratch.
  bool contiguous = p.layout_ == WorkspaceLayout::kAoS;
  if (contiguous) {
    for (std::size_t i=0;i<views.size();++i)
      contiguous &= views[i].aos==views.front().aos+std::size_t(i)*p.amplitudes_;
  }
  const float2* source=nullptr;
  if (contiguous) {
    source=views.front().aos;
  } else {
    auto* packed=p.packed_source.data;
    if (!packed) throw std::invalid_argument("compqsim: expected contiguous AoS input slots");
    const auto queue=p.real_workspace.queue;
    for (std::size_t i=0;i<views.size();++i) {
      auto* destination=packed+std::size_t(i)*p.amplitudes_;
      if (p.layout_ == WorkspaceLayout::kAoS) {
        pinned::check(hipMemcpyAsync(destination,views[i].aos,
                                     std::size_t(p.amplitudes_)*sizeof(float2),
                                     hipMemcpyDeviceToDevice,queue));
      } else {
        const auto grids=(p.amplitudes_+255u)/256u;
        hipLaunchKernelGGL(pack_soa_view,dim3(grids),dim3(256),0,queue,
                           views[i],destination,p.amplitudes_);
        pinned::check(hipGetLastError());
      }
    }
    source=packed;
  }
  p.encode_source_=source;
  p.encode_blocks_=blocks;
  // The shared screen always runs: it produces the per-block rows both
  // routes nominate from. The stage Product prior only adds Product
  // fits inside propose(); it must not disable the screen or the Real
  // nomination. Real probing itself is deferred to nominate_real(),
  // after template nomination, and reads
  // the route's own energy buffer (never a template-owned scratch the
  // proposal kernels overwrite).
  auto screened=p.prekey_route.screen(source, blocks, contiguous ? consecutive : 0);
  p.screen_input_=screened.input;
  p.features_=std::move(screened.rows);
  p.scanned_contiguous_aos_ = contiguous && p.features_.size() == blocks;
  if (p.scanned_contiguous_aos_) {
    p.scanned_.resize(blocks);
    for (unsigned i = 0; i < blocks; ++i) {
      const auto& f = p.features_[i];
      p.scanned_[i] = {
          f.finite ? f.norm : std::numeric_limits<double>::quiet_NaN(),
          f.active_components,
          f.support_flags};
    }
  }
  p.real_selected_.assign(blocks,0);
}

const NativeInputStats* NativeStructureCodec::scanned_inputs() const {
  const auto& p = *impl_;
  return p.scanned_contiguous_aos_ && p.scanned_.size() == p.encode_blocks_
      ? p.scanned_.data() : nullptr;
}

void NativeStructureCodec::prefetch_screen(const float2* input, std::size_t blocks) {
  auto& p = *impl_;
  if (p.layout_ != WorkspaceLayout::kAoS || !input || !blocks || !(p.offer.direction > 0.)) return;
  p.prekey_route.prefetch(input, blocks);
}

void NativeStructureCodec::enqueue_real(const NativeDecodeItem* items, std::size_t count,
                                        unsigned* failures, hipStream_t queue) {
  auto& p = *impl_;
  if (!count || count > p.count)
    throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  real_codec::enqueue_real(p.real_workspace, items, static_cast<unsigned>(count), failures, queue);
}

void NativeStructureCodec::enqueue_template(const NativeDecodeItem* items, std::size_t count,
                                            unsigned* reported, hipStream_t queue) {
  auto& p = *impl_;
  if (!count || count > p.count || !reported)
    throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  p.templates->enqueue_template(items, count, reported, queue);
}

std::optional<std::uint64_t> NativeStructureCodec::propose_templates(const BlockId* ids) {
  auto& p=*impl_;
  if (!p.encode_source_) return std::nullopt;
  const std::vector<pattern::BlockFeatures>* rows =
      p.features_.size()==p.encode_blocks_ ? &p.features_ : nullptr;
  return p.templates->propose(p.encode_source_, p.encode_blocks_, ids, rows);
}

const PlanarEncodeResult& NativeStructureCodec::at(std::size_t index) const {
  return impl_->results.at(index);
}

void NativeStructureCodec::decode(const NativeDecodeItem* items,std::size_t count) {
  auto& p=*impl_;
  if (!count || count>p.count) throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  const bool real_batch = compression::is_real_representation(items[0].meta->representation);
  const bool template_batch = compression::is_template_representation(items[0].meta->representation);
  if (!real_batch && !template_batch)
    throw std::invalid_argument("compqsim: unsupported structure codec reload");
  // One decoder per batch: mixing Real and template items behind a
  // first-item dispatch would silently misdecode the tail.
  for (std::size_t i = 1; i < count; ++i) {
    if (compression::is_real_representation(items[i].meta->representation) != real_batch ||
        compression::is_template_representation(items[i].meta->representation) != template_batch)
      throw std::invalid_argument("compqsim: mixed structure codec reload batch");
  }
  if (real_batch) {
    real_codec::decode(p.real_workspace, items, unsigned(count));
    return;
  }
  p.templates->decode(items,count);
}

void NativeStructureCodec::configure_window_budget(long double direction,
                                                   long double stage_gain_cap,
                                                   long double credit) {
  impl_->offer.residual_cap=stage_gain_cap;
  impl_->offer.credit=credit;
  impl_->prekey_route.stock_affine_direction=direction;
  impl_->templates->offer=impl_->offer;
}

void NativeStructureCodec::configure_budget_route_stage(double energy,std::uint64_t amplitudes) {
  impl_->prekey_route.stage_energy=energy;
  impl_->prekey_route.stage_amplitudes=amplitudes;
}


}  // namespace compqsim::backend::hip
