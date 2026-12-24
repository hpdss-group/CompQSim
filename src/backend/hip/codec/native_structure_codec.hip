#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/codec/native_structure_codec_internal.hpp"
#include "backend/hip/codec/engine/bit_packets.hpp"
#include "compression/envelope_format.hpp"

#include <limits>
#include <stdexcept>

namespace compqsim::backend::hip {
namespace {
namespace pinned = native_codec::bit_packets;
namespace pattern = compq_template;
using native_structure_detail::Initial;
using native_structure_detail::RealPrekeyRouteBox;
using native_structure_detail::RealWireWorkspaceBox;
using native_structure_detail::TemplateEngineBox;

// Pack one SoA logical block into contiguous AoS scratch so the template
// and Real kernels keep their single AoS source path for both layouts.
__global__ void pack_soa_view(ConstComplexView source, float2* destination, unsigned amplitudes) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < amplitudes;
       i += gridDim.x * blockDim.x) {
    destination[i] = load<WorkspaceLayout::kSoA>(source, i);
  }
}
}  // namespace

struct NativeStructureCodec::Impl {
  std::unique_ptr<TemplateEngineBox> templates;
  Impl(std::size_t count, hipStream_t queue, bool dither_key_replay,
       unsigned amplitudes, WorkspaceLayout layout, bool contiguous_aos)
      : count(count), amplitudes_(amplitudes), layout_(layout),
        real_workspace(count, queue, dither_key_replay, amplitudes, layout),
        prekey_route(count, queue, amplitudes),
        packed_source(contiguous_aos ? 0 : count * amplitudes),
        results(count) {}

  const std::size_t count;
  const unsigned amplitudes_;
  const WorkspaceLayout layout_;
  RealWireWorkspaceBox real_workspace;
  RealPrekeyRouteBox prekey_route;
  // AoS packing scratch for non-contiguous/SoA encode windows.
  pinned::Device<float2> packed_source;
  Offer offer{0., 1., 1., -1.L, 0.L, {}};
  std::vector<PlanarEncodeResult> results;
  // 编排子步骤间状态(screen 写入,propose/pack/real 尾部消费)。
  const float2* encode_source_ = nullptr;
  unsigned encode_blocks_ = 0;
  Initial screen_input_{};
  std::vector<pattern::BlockFeatures> features_;
  std::vector<NativeInputStats> scanned_;
  bool scanned_contiguous_aos_ = false;
  std::vector<char> real_selected_;
};

NativeStructureCodec::NativeStructureCodec(std::size_t capacity, hipStream_t stream,
                                           std::vector<StageProductPrior> stage_priors,
                                           bool dither_key_replay, unsigned amplitudes,
                                           WorkspaceLayout layout, bool contiguous_aos)
    : impl_(std::make_unique<Impl>(capacity, stream, dither_key_replay, amplitudes, layout,
                                   contiguous_aos)) {
  impl_->templates = std::make_unique<TemplateEngineBox>(
      capacity, stream, std::move(stage_priors), amplitudes, layout);
}
NativeStructureCodec::~NativeStructureCodec() = default;

void NativeStructureCodec::reset_for_run(std::vector<StageProductPrior> stage_priors) {
  impl_->templates->reset_for_run(std::move(stage_priors));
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
  return RealWireWorkspaceBox::device_bytes(count, amplitudes) +
         RealPrekeyRouteBox::device_bytes(count) +
         TemplateEngineBox::device_bytes(count, amplitudes) +
         (contiguous_aos ? 0 : std::uint64_t(count) * amplitudes * sizeof(float2));
}

std::uint64_t NativeStructureCodec::host_bytes(std::size_t count, unsigned amplitudes) {
  return RealWireWorkspaceBox::host_bytes(count, amplitudes) +
         RealPrekeyRouteBox::host_bytes(count) +
         TemplateEngineBox::host_bytes(count) +
         sizeof(Impl) +
         count * (sizeof(PlanarEncodeResult) + sizeof(pattern::BlockFeatures) +
                  sizeof(NativeInputStats) + sizeof(char));
}

void NativeStructureCodec::configure(Offer offer, std::size_t stage) {
  auto& p = *impl_;
  p.offer = offer;
  p.templates->configure(offer, stage);
  p.prekey_route.reset();
}

std::optional<NativeStructureCodec::TemplateCandidate> NativeStructureCodec::generate_candidate(
    const std::vector<ConstComplexView>& views, const BlockId* ids,
    std::size_t consecutive) {
  auto& p = *impl_;
  screen(views, consecutive);
  const auto bytes = propose_templates(ids);
  if (!bytes) return std::nullopt;
  return TemplateCandidate{*bytes, p.templates->candidate_blocks()};
}

std::optional<PlanarEncodeResult> NativeStructureCodec::template_fact(
    std::size_t index) const {
  const auto& p = *impl_;
  if (index >= p.encode_blocks_ || !p.templates->candidate(unsigned(index))) {
    return std::nullopt;
  }
  return p.templates->preview(unsigned(index));
}

std::vector<char> NativeStructureCodec::nominate_real() {
  auto& p = *impl_;
  std::vector<char> selected(p.encode_blocks_, 0);
  if (!p.encode_source_ || !p.prekey_route.can_quote() ||
      p.offer.residual_cap < 0.L || !(p.screen_input_.n > 0.) ||
      !std::isfinite(p.screen_input_.n)) {
    return selected;
  }
  std::vector<char> mask(p.encode_blocks_, 0);
  bool any = false;
  for (unsigned i = 0; i < p.encode_blocks_; ++i) {
    const bool ok = i < p.features_.size() && !p.templates->candidate(i) &&
                    p.features_[i].finite && p.features_[i].active_components &&
                    p.features_[i].is_real && p.features_[i].norm > 0. &&
                    std::isfinite(p.features_[i].norm);
    mask[i] = char(ok);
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
  for (unsigned i = 0; i < p.encode_blocks_ && i < quoted.size(); ++i) {
    selected[i] = char(mask[i] && quoted[i]);
  }
  p.real_selected_ = selected;
  return selected;
}

void NativeStructureCodec::pack_templates(const std::vector<char>& mask) {
  auto& p = *impl_;
  if (!p.encode_source_) return;
  p.templates->pack(p.encode_blocks_, p.results, mask);
}

std::vector<char> NativeStructureCodec::pack_real_candidates(
    const std::vector<char>& mask) {
  auto& p = *impl_;
  std::vector<char> available(p.encode_blocks_, 0);
  if (!p.encode_source_) return available;
  const unsigned blocks = p.encode_blocks_;
  const auto nominated = [&](unsigned i) {
    return i < mask.size() && mask[i] && i < p.real_selected_.size() &&
           p.real_selected_[i] && !p.templates->candidate(i);
  };
  for (unsigned i = 0; i < blocks;) {
    if (!nominated(i)) { ++i; continue; }
    unsigned end = i + 1;
    while (end < blocks && nominated(end)) ++end;
    Initial subset{};
    for (unsigned k = i; k < end; ++k) {
      subset.n += p.features_[k].norm;
      subset.active += p.features_[k].active_components;
    }
    if (p.real_workspace.encode(p.encode_source_ + std::size_t(i) * p.amplitudes_,
                                end - i, subset, p.offer, &p.results[i], i)) {
      for (unsigned k = i; k < end; ++k) available[k] = 1;
    }
    i = end;
  }
  return available;
}

void NativeStructureCodec::screen(const std::vector<ConstComplexView>& views,
                                  std::size_t consecutive) {
  auto& p = *impl_;
  p.encode_source_ = nullptr;
  p.features_.clear();
  p.scanned_.clear();
  p.scanned_contiguous_aos_ = false;
  p.real_selected_.clear();
  if (!(p.offer.direction > 0.)) return;
  if (views.empty() || views.size() > p.count) {
    throw std::invalid_argument("compqsim: invalid structure codec views");
  }
  for (const auto& view : views) {
    const bool valid = p.layout_ == WorkspaceLayout::kAoS
                           ? view.aos != nullptr
                           : view.real && view.imaginary;
    if (!valid) throw std::invalid_argument("compqsim: invalid structure codec views");
  }
  const auto blocks = unsigned(views.size());
  bool contiguous = p.layout_ == WorkspaceLayout::kAoS;
  if (contiguous) {
    for (std::size_t i = 0; i < views.size(); ++i) {
      contiguous &= views[i].aos == views.front().aos + std::size_t(i) * p.amplitudes_;
    }
  }
  const float2* source = nullptr;
  if (contiguous) {
    source = views.front().aos;
  } else {
    auto* packed = p.packed_source.data;
    if (!packed) throw std::invalid_argument("compqsim: expected contiguous AoS input slots");
    const auto queue = p.real_workspace.queue();
    for (std::size_t i = 0; i < views.size(); ++i) {
      auto* destination = packed + std::size_t(i) * p.amplitudes_;
      if (p.layout_ == WorkspaceLayout::kAoS) {
        pinned::check(hipMemcpyAsync(destination, views[i].aos,
                                     std::size_t(p.amplitudes_) * sizeof(float2),
                                     hipMemcpyDeviceToDevice, queue));
      } else {
        const auto grids = (p.amplitudes_ + 255u) / 256u;
        hipLaunchKernelGGL(pack_soa_view, dim3(grids), dim3(256), 0, queue,
                           views[i], destination, p.amplitudes_);
        pinned::check(hipGetLastError());
      }
    }
    source = packed;
  }
  p.encode_source_ = source;
  p.encode_blocks_ = blocks;
  auto screened = p.prekey_route.screen(source, blocks, contiguous ? consecutive : 0);
  p.screen_input_ = screened.input;
  p.features_ = std::move(screened.rows);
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
  p.real_selected_.assign(blocks, 0);
}

const NativeInputStats* NativeStructureCodec::scanned_inputs() const {
  const auto& p = *impl_;
  return p.scanned_contiguous_aos_ && p.scanned_.size() == p.encode_blocks_
             ? p.scanned_.data()
             : nullptr;
}

void NativeStructureCodec::prefetch_screen(const float2* input, std::size_t blocks) {
  auto& p = *impl_;
  if (p.layout_ != WorkspaceLayout::kAoS || !input || !blocks || !(p.offer.direction > 0.)) {
    return;
  }
  p.prekey_route.prefetch(input, blocks);
}

void NativeStructureCodec::enqueue_real(const NativeDecodeItem* items, std::size_t count,
                                        unsigned* failures, hipStream_t queue) {
  auto& p = *impl_;
  if (!count || count > p.count) {
    throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  }
  p.real_workspace.enqueue_real(items, static_cast<unsigned>(count), failures, queue);
}

void NativeStructureCodec::enqueue_template(const NativeDecodeItem* items, std::size_t count,
                                            unsigned* reported, hipStream_t queue) {
  auto& p = *impl_;
  if (!count || count > p.count || !reported) {
    throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  }
  p.templates->enqueue_template(items, count, reported, queue);
}

std::optional<std::uint64_t> NativeStructureCodec::propose_templates(const BlockId* ids) {
  auto& p = *impl_;
  if (!p.encode_source_) return std::nullopt;
  const std::vector<pattern::BlockFeatures>* rows =
      p.features_.size() == p.encode_blocks_ ? &p.features_ : nullptr;
  return p.templates->propose(p.encode_source_, p.encode_blocks_, ids, rows);
}

const PlanarEncodeResult& NativeStructureCodec::at(std::size_t index) const {
  return impl_->results.at(index);
}

void NativeStructureCodec::decode(const NativeDecodeItem* items, std::size_t count) {
  auto& p = *impl_;
  if (!count || count > p.count) {
    throw std::invalid_argument("compqsim: invalid structure codec reload batch");
  }
  const bool real_batch = compression::is_real_representation(items[0].meta->representation);
  const bool template_batch = compression::is_template_representation(items[0].meta->representation);
  if (!real_batch && !template_batch) {
    throw std::invalid_argument("compqsim: unsupported structure codec reload");
  }
  for (std::size_t i = 1; i < count; ++i) {
    if (compression::is_real_representation(items[i].meta->representation) != real_batch ||
        compression::is_template_representation(items[i].meta->representation) != template_batch) {
      throw std::invalid_argument("compqsim: mixed structure codec reload batch");
    }
  }
  if (real_batch) {
    p.real_workspace.decode(items, unsigned(count));
    return;
  }
  p.templates->decode(items, count);
}

void NativeStructureCodec::configure_window_budget(long double direction,
                                                   long double stage_gain_cap,
                                                   long double credit) {
  impl_->offer.residual_cap = stage_gain_cap;
  impl_->offer.credit = credit;
  impl_->prekey_route.set_stock_affine_direction(direction);
  impl_->templates->set_offer(impl_->offer);
}

void NativeStructureCodec::configure_budget_route_stage(double energy, std::uint64_t amplitudes) {
  impl_->prekey_route.set_stage_budget(energy, amplitudes);
}

}  // namespace compqsim::backend::hip
