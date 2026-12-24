#include "backend/hip/codec/native_structure_codec_internal.hpp"
#include "backend/hip/codec/engine/bit_packets.hpp"
#include "backend/hip/codec/native_template_hip.hpp"
#include "compression/envelope_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace compqsim::backend::hip::native_structure_detail {
namespace {
namespace pinned = native_codec::bit_packets;
namespace pattern = compq_template;
using native_codec::detail::byte;

namespace pattern_wire = compq_template::wire;

bool odd_parity(std::uint64_t value) {
  value ^= value >> 32;
  value ^= value >> 16;
  value ^= value >> 8;
  value ^= value >> 4;
  return ((0x6996u >> (value & 15u)) & 1u) != 0;
}

// Per-block specialization of the frozen stage prior: cross-block bits
// (high = BlockId << b) and fixed support bits fold into the conditional
// sign of each free factor's b branch. The larger-|branch| side becomes
// the pivot (factor 1), so every ratio has magnitude at most 1.
std::optional<pattern_wire::ProductTerm> specialize_product(const StageProductPrior& prior, BlockId id,
                                                  unsigned amplitudes) {
  if (!prior.present || prior.block_qubits != pattern_wire::bits_of(amplitudes) ||
      prior.block_qubits > pattern_wire::kFactorCount)
    return std::nullopt;
  const std::uint64_t high = std::uint64_t(id) << prior.block_qubits;
  pattern_wire::ProductTerm term{};
  term.support_mask = static_cast<unsigned>(prior.support_mask);
  term.support_value = static_cast<unsigned>(prior.support_value);
  term.pivot_mask = 0;
  term.coefficient = {0.f, 0.f};
  for (unsigned bit = 0; bit < prior.block_qubits; ++bit) term.factors[bit] = {1.f, 0.f};
  for (unsigned bit = 0; bit < prior.block_qubits; ++bit) {
    if (!(prior.free_mask & (std::uint64_t{1} << bit))) continue;
    const auto& prior_bit = prior.bits[bit];
    if (!prior_bit.valid) return std::nullopt;
    const std::complex<double> d =
        (odd_parity(prior_bit.mask & (high | prior.support_value)) ? -prior_bit.b : prior_bit.b);
    const std::complex<double> a = prior_bit.a;
    if (a == std::complex<double>{} || d == std::complex<double>{}) return std::nullopt;
    std::complex<double> ratio;
    if (std::abs(a) >= std::abs(d)) {
      ratio = d / a;
    } else {
      term.pivot_mask |= std::uint32_t{1} << bit;
      ratio = a / d;
    }
    if (!std::isfinite(ratio.real()) || !std::isfinite(ratio.imag())) return std::nullopt;
    term.factors[bit] = {float(ratio.real()), float(ratio.imag())};
  }
  return term;
}

// Per-block template nomination lives in TemplateEngine::propose
// below (shared-scan features in, exact/lossy candidates out).

struct TemplateEngine {
  using Offer = NativeStructureCodec::Offer;

  TemplateEngine(std::size_t count, hipStream_t stream,
                 std::vector<StageProductPrior> stage_priors,
                 unsigned amplitudes, WorkspaceLayout layout)
      : queue(stream), amplitudes_(amplitudes),
        block_qubits_(pattern_wire::bits_of(amplitudes)),
        pattern_stride_(unsigned(pattern_wire::max_template_packet_bytes(amplitudes))),
        layout_(layout), priors(std::move(stage_priors)), candidates(count),
        recipes(count), needed(count),
        decisions(count), packets(count*pattern_stride_),
        faults(count), alphas(count), residuals(count),
        h_candidates(count), h_recipes(count), h_needed(count), h_decisions(count),
        h_candidate(count) {}

  hipStream_t queue;
  const unsigned amplitudes_;
  const unsigned block_qubits_;
  const unsigned pattern_stride_;
  const WorkspaceLayout layout_;
  std::vector<StageProductPrior> priors;
  std::size_t stage = 0;
  Offer offer{};
  pinned::Device<pattern::ProductCandidate> candidates;
  pinned::Device<pattern_wire::ProductTerm> recipes;
  pinned::Device<unsigned> needed;
  pinned::Device<pattern::Selection> decisions;
  pinned::Device<byte> packets;
  pinned::Device<unsigned> faults;
  pinned::Device<pattern::device::Alpha> alphas;
  pinned::Device<pattern::device::ResidualOut> residuals;
  std::vector<pattern::ProductCandidate> h_candidates;
  std::vector<pattern_wire::ProductTerm> h_recipes;
  std::vector<unsigned> h_needed;
  std::vector<pattern::Selection> h_decisions;
  std::vector<double> h_norm_;
  std::vector<char> h_candidate;
  std::vector<compression::QualityMoments> h_moments;
  const float2* current_source_ = nullptr;
  std::size_t candidate_blocks_ = 0;

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes) {
    const auto stride = unsigned(pattern_wire::max_template_packet_bytes(amplitudes));
    return count*(sizeof(pattern::ProductCandidate) + sizeof(pattern_wire::ProductTerm) + sizeof(unsigned) +
        sizeof(pattern::Selection) + sizeof(pattern::device::Alpha) +
        sizeof(pattern::device::ResidualOut) + stride) + count*sizeof(unsigned);
  }

  static std::uint64_t host_bytes(std::size_t count) {
    return sizeof(TemplateEngine) + count*(sizeof(pattern::ProductCandidate) + sizeof(pattern_wire::ProductTerm) +
        sizeof(unsigned) + sizeof(pattern::Selection) + sizeof(double) +
        sizeof(char) + sizeof(compression::QualityMoments));
  }

  template<class T>
  void put(T* dst, const T* src, std::size_t n) {
    pinned::check(hipMemcpyAsync(dst,src,n*sizeof(T),hipMemcpyHostToDevice,queue));
  }

  template<class T>
  void get(T* dst, const T* src, std::size_t n) {
    pinned::check(hipMemcpyAsync(dst,src,n*sizeof(T),hipMemcpyDeviceToHost,queue));
  }

  void wait() { pinned::check(hipStreamSynchronize(queue)); }

  // 只选不打包:返回结构字节(无结果时 nullopt)。报价与比价由上层在
  // 本函数与 pack() 之间完成,引擎不再回调上层。
  // Per-block template nomination from the shared scan features:
  // Zero / Constant (first amplitude) / Sparse (complete nonzero set)
  // are decided on the host from BlockFeatures alone; Product fits run
  // only for blocks with no exact candidate and a present stage prior,
  // admitted on the device-side FP32 reconstruction (exact per-component
  // equality, or the shared single-block lossy criterion on the
  // measured moments). One block without a candidate never revokes
  // another block's.
  std::optional<std::uint64_t> propose(const float2* source, unsigned blocks,
                                       const BlockId* ids,
                                       const std::vector<pattern::BlockFeatures>* rows) {
    current_source_ = source;
    h_candidate.assign(blocks, 0);
    h_moments.assign(blocks, compression::QualityMoments{});
    h_norm_.assign(blocks, 0.);
    bool fit_more = false;
    candidate_blocks_ = 0;
    const bool have_rows = rows && rows->size() == blocks;
    for (unsigned i = 0; i < blocks; ++i) {
      auto& selection = h_decisions[i];
      selection = {};
      h_needed[i] = 0;
      if (!have_rows) continue;
      const auto& f = (*rows)[i];
      if (!f.finite) continue;
      h_norm_[i] = f.norm;
      if (f.nonzero_amplitudes == 0) {
        // Exact-zero block: the Zero packet (size 0) is its candidate.
        h_candidate[i] = 1;
        continue;
      }
      if (f.is_constant) {
        selection.kind = pattern_wire::Kind::Constant;
        selection.size = unsigned(pattern_wire::kConstantPacketBytes);
        selection.constant = {f.first_real, f.first_imag};
        h_candidate[i] = 1;
        continue;
      }
      if (f.nonzero_amplitudes <= pattern_wire::kMaxSparseEntries) {
        // Entries are collected at pack time for winning slots only;
        // the scan's complete nonzero count is the exactness proof.
        selection.kind = pattern_wire::Kind::Sparse;
        selection.size = unsigned(pattern_wire::sparse_packet_bytes(f.nonzero_amplitudes));
        selection.count = f.nonzero_amplitudes;
        h_candidate[i] = 1;
        continue;
      }
      if (!ids || stage >= priors.size() || !priors[stage].present ||
          priors[stage].free_mask == 0)
        continue;
      const auto recipe = specialize_product(priors[stage], ids[i], amplitudes_);
      if (recipe) {
        h_recipes[i] = *recipe;
        h_needed[i] = 1;
        fit_more = true;
      }
    }
    if (fit_more) {
      put(needed.data, h_needed.data(), blocks);
      put(recipes.data, h_recipes.data(), blocks);
      hipLaunchKernelGGL(pattern::device::fit, dim3(blocks), dim3(pattern::device::kThreads), 0, queue,
                         source, recipes.data, needed.data, candidates.data, amplitudes_);
      pinned::check(hipGetLastError());
      get(h_candidates.data(), candidates.data, blocks);
      wait();
      for (unsigned i = 0; i < blocks; ++i) {
        if (!h_needed[i]) continue;
        const auto& candidate = h_candidates[i];
        if (!candidate.valid) continue;
        const compression::QualityMoments moments{candidate.n, candidate.o, candidate.d_re,
                                                  candidate.d_im, candidate.e, candidate.nonfinite};
        h_moments[i] = moments;
        auto& selection = h_decisions[i];
        if (candidate.exact && candidate.nonfinite == 0 &&
            std::isfinite(moments.n) && std::isfinite(moments.o) && std::isfinite(moments.e)) {
          selection.kind = pattern_wire::Kind::Product;
          selection.size = unsigned(pattern_wire::product_packet_bytes(1, amplitudes_));
          selection.product = candidate.shape;
          selection.lossy_product = 0;
          h_candidate[i] = 1;
        } else if (offer.residual_cap >= 0.L && unified_proposal_accepts(moments, offer)) {
          selection.kind = pattern_wire::Kind::Product;
          selection.size = unsigned(pattern_wire::product_packet_bytes(1, amplitudes_));
          selection.product = candidate.shape;
          selection.lossy_product = 1;
          h_candidate[i] = 1;
        }
      }
    }
    // Per-block candidates only: blocks without a candidate fall back to
    // Real/Generic in the caller, and the unified ledger re-certifies the
    // combined window moments there.
    std::uint64_t structure = 0;
    for (unsigned i = 0; i < blocks; ++i) {
      if (!h_candidate[i]) continue;
      ++candidate_blocks_;
      structure += compression::kEnvelopePrefixSize + h_decisions[i].size;
    }
    if (!candidate_blocks_) return std::nullopt;
    return structure;
  }

  bool candidate(unsigned i) const { return h_candidate[i] != 0; }
  std::size_t candidate_blocks() const { return candidate_blocks_; }

  // Unpacked candidate result for one slot: exact meta (envelope-inclusive
  // size = kEnvelopePrefixSize + payload_len) and preview quality moments,
  // identical to what pack() publishes for the slot. Zero candidates carry
  // payload_len 0. Callers select first (template_fact), pack after.
  // Exact candidates reconstruct the input, so their preview is the
  // identity moment on the scanned input energy; admitted lossy products
  // carry the full measured moments from the fit pass.
  PlanarEncodeResult preview(unsigned i) const {
    PlanarEncodeResult out;
    const auto& selected = h_decisions[i];
    out.meta.amplitude_count = amplitudes_;
    if (selected.size) {
      const bool lossy_product =
          selected.kind == pattern_wire::Kind::Product && selected.lossy_product;
      out.meta.representation = lossy_product
          ? compqsim::compression::Representation::kLossyProduct
          : compqsim::compression::Representation::kStructural;
      out.meta.params = compression::StructuralParams{};
      out.meta.payload_len = selected.size;
    } else {
      out.meta.representation = compqsim::compression::Representation::kZero;
      out.meta.params = compression::ZeroParams{};
    }
    if (selected.kind == pattern_wire::Kind::Product && selected.lossy_product &&
        i < h_moments.size()) {
      const auto& m = h_moments[i];
      out.quality.moments = m;
      if (m.n > 0.0) {
        const std::complex<double> overlap{m.d_re, m.d_im};
        out.quality.projection = overlap / m.n;
        out.quality.residual =
            std::max(0., m.e - std::norm(overlap - m.n) / m.n);
        out.quality.residual_overlap = overlap - out.quality.projection * m.n;
      }
    } else {
      const double nn = i < h_norm_.size() ? h_norm_[i] : 0.;
      out.quality = quality(Initial{nn, {nn, nn, 0., 0.}, 0, 0u});
    }
    out.stats.prepared_quality = true;
    return out;
  }

  // Pack only masked-in candidate slots (selection already decided by the
  // caller): unselected slots keep their (possibly Real) results untouched
  // and the device kernel sees size-0 decisions for them. A mask selecting
  // only Zero candidates launches no kernel at all. Selected lossy
  // products additionally run the pass-3 direct residual reduction here,
  // before any quality writeback or alias handling consumes the results.
  void pack(unsigned blocks, std::vector<PlanarEncodeResult>& results,
            const std::vector<char>& mask) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<pattern::Selection> masked(h_decisions.begin(), h_decisions.begin() + blocks);
    bool any_payload = false;
    for (unsigned i = 0; i < blocks; ++i) {
      if (i >= mask.size() || !mask[i]) masked[i] = {};
      else any_payload = any_payload || masked[i].size != 0;
    }
    unsigned first_selected = blocks;
    for (unsigned i = 0; i < blocks && i < mask.size(); ++i)
      if (mask[i]) { first_selected = i; break; }
    std::vector<pattern::device::Alpha> pass3_alpha(blocks);
    std::vector<pattern::device::ResidualOut> pass3_out(blocks);
    bool any_lossy = false;
    for (unsigned i = 0; i < blocks && i < mask.size(); ++i)
      any_lossy = any_lossy || (mask[i] && masked[i].kind == pattern_wire::Kind::Product &&
                                masked[i].lossy_product);
    if (any_payload) {
      put(decisions.data,masked.data(),blocks);
      pinned::check(hipMemsetAsync(faults.data,0,blocks*sizeof(unsigned),queue));
      bool any_sparse = false;
      for (unsigned i = 0; i < blocks && i < mask.size(); ++i)
        any_sparse = any_sparse || (mask[i] && masked[i].kind == pattern_wire::Kind::Sparse);
      if (any_sparse) {
        if (!current_source_)
          throw std::logic_error("compqsim: sparse pack without a scanned source");
        hipLaunchKernelGGL(pattern::device::collect_sparse,dim3(blocks),dim3(128),0,queue,
                           current_source_,decisions.data,amplitudes_,faults.data);
        pinned::check(hipGetLastError());
      }
      hipLaunchKernelGGL(pattern::device::pack,dim3((blocks+31u)/32u),dim3(32),0,queue,
                        decisions.data,blocks,packets.data,pattern_stride_,faults.data,amplitudes_);
      pinned::check(hipGetLastError());
      // Pass 3 shares this queue and the already-uploaded masked
      // decisions; only the pass-2-derived alphas travel host-to-device.
      if (any_lossy) {
        if (!current_source_)
          throw std::logic_error("compqsim: lossy product residual without a scanned source");
        for (unsigned i = 0; i < blocks; ++i) {
          if (i >= mask.size() || !masked[i].lossy_product) continue;
          const auto& m = h_moments[i];
          pass3_alpha[i] = m.n > 0.0
              ? pattern::device::Alpha{m.d_re / m.n, m.d_im / m.n}
              : pattern::device::Alpha{0.0, 0.0};
        }
        put(alphas.data, pass3_alpha.data(), blocks);
        hipLaunchKernelGGL(pattern::device::product_residual, dim3(blocks),
                           dim3(pattern::device::kThreads), 0, queue,
                           current_source_, decisions.data, alphas.data,
                           residuals.data, amplitudes_);
        pinned::check(hipGetLastError());
        get(pass3_out.data(), residuals.data, blocks);
      }
      unsigned failures = 0;
      get(&failures,faults.data,1);
      wait();
      if (failures) throw std::runtime_error("compqsim: template byte quote disagrees with encoded packet");
      if (any_lossy) {
        for (unsigned i = 0; i < blocks; ++i) {
          if (i >= mask.size() || !mask[i] || masked[i].kind != pattern_wire::Kind::Product ||
              !masked[i].lossy_product) continue;
          const auto& out3 = pass3_out[i];
          if (out3.nonfinite || !std::isfinite(out3.residual) || !std::isfinite(out3.ov_re) ||
              !std::isfinite(out3.ov_im))
            throw std::runtime_error("compqsim: lossy product residual reduction failed");
        }
      }
    }
    for (unsigned i = 0; i < blocks && i < mask.size(); ++i) {
      if (!mask[i]) continue;
      auto out = preview(i);
      if (h_decisions[i].size) {
        out.device_payload = packets.data + std::size_t(i)*pattern_stride_;
        out.stats.native_compress_calls = 1;
        out.stats.native_streams = 1;
      }
      if (any_lossy && masked[i].kind == pattern_wire::Kind::Product && masked[i].lossy_product) {
        // Frozen record first (preview copies the pass-2 moments); only
        // the three pass-3 fields are replaced, never the moments.
        out.quality.projection = {pass3_alpha[i].re, pass3_alpha[i].im};
        out.quality.residual = pass3_out[i].residual;
        out.quality.residual_overlap = {pass3_out[i].ov_re, pass3_out[i].ov_im};
      }
      results[i] = out;
    }
    if (first_selected < blocks)
      results[first_selected].stats.compress_ms =
          std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }

  // Enqueue a validated template reload batch on an arbitrary stream:
  // batches are launched by value in chunks of at most
  // batch_max_packets, failures land in the caller's reported segment
  // for this submission, and nothing waits here. The caller keeps every
  // payload, output view and the reported segment alive until the
  // queued work is consumed.
  void enqueue_template(const NativeDecodeItem* items, std::size_t count,
                        unsigned* reported, hipStream_t enqueue_queue) {
    for (std::size_t i = 0; i < count; ++i) {
      const bool valid_output = layout_ == WorkspaceLayout::kAoS
          ? items[i].output.aos != nullptr
          : items[i].output.real && items[i].output.imaginary;
      if ((items[i].meta->representation != compqsim::compression::Representation::kStructural &&
           items[i].meta->representation != compqsim::compression::Representation::kLossyProduct) ||
          !valid_output || items[i].meta->amplitude_count != amplitudes_)
        throw std::invalid_argument("compqsim: invalid template reload batch");
    }
    for (std::size_t begin = 0; begin < count;) {
      const auto chunk = std::min(count - begin, pattern::kTemplateBatchPackets);
      pattern::TemplateBatch batch{};
      for (std::size_t k = 0; k < chunk; ++k) {
        const auto& item = items[begin + k];
        batch.items[k] = {static_cast<const unsigned char*>(item.device_payload),
                          item.meta->payload_len,
                          static_cast<unsigned>(item.meta->representation), item.output};
      }
      const unsigned* failures = reported + begin;
      const auto launch = [&](auto tiles) {
        constexpr unsigned tiles_value = decltype(tiles)::value;
        if (layout_ == WorkspaceLayout::kAoS) {
          hipLaunchKernelGGL((pattern::device::reload<tiles_value, WorkspaceLayout::kAoS>),
                             dim3(unsigned(chunk), tiles_value),
                             dim3(pattern::device::kThreads), 0, enqueue_queue,
                             batch, const_cast<unsigned*>(failures), amplitudes_);
        } else {
          hipLaunchKernelGGL((pattern::device::reload<tiles_value, WorkspaceLayout::kSoA>),
                             dim3(unsigned(chunk), tiles_value),
                             dim3(pattern::device::kThreads), 0, enqueue_queue,
                             batch, const_cast<unsigned*>(failures), amplitudes_);
        }
      };
      if (chunk <= 16) launch(std::integral_constant<unsigned, 16>{});
      else launch(std::integral_constant<unsigned, 8>{});
      pinned::check(hipGetLastError());
      begin += chunk;
    }
  }

  void decode(const NativeDecodeItem* items, std::size_t count) {
    pinned::check(hipMemsetAsync(faults.data, 0, count * sizeof(unsigned), queue));
    enqueue_template(items, count, faults.data, queue);
    std::vector<unsigned> failed(count, 0);
    get(failed.data(), faults.data, count);
    wait();
    for (unsigned v : failed)
      if (v) throw std::runtime_error("compqsim: invalid template packet during normal reload");
  }

};

}  // namespace

struct TemplateEngineBox::Impl : TemplateEngine {
  using TemplateEngine::TemplateEngine;
};

TemplateEngineBox::TemplateEngineBox(std::size_t count, hipStream_t stream,
                                     std::vector<StageProductPrior> stage_priors,
                                     unsigned amplitudes, WorkspaceLayout layout)
    : impl_(std::make_unique<Impl>(count, stream, std::move(stage_priors), amplitudes, layout)) {}
TemplateEngineBox::~TemplateEngineBox() = default;

std::uint64_t TemplateEngineBox::device_bytes(std::size_t count, unsigned amplitudes) {
  return TemplateEngine::device_bytes(count, amplitudes);
}
std::uint64_t TemplateEngineBox::host_bytes(std::size_t count) {
  return TemplateEngine::host_bytes(count);
}
void TemplateEngineBox::reset_for_run(std::vector<StageProductPrior> stage_priors) {
  impl_->priors = std::move(stage_priors);
  impl_->stage = 0;
  impl_->offer = {};
}
void TemplateEngineBox::configure(NativeStructureCodec::Offer offer, std::size_t stage) {
  impl_->stage = stage;
  impl_->offer = offer;
}
void TemplateEngineBox::set_offer(NativeStructureCodec::Offer offer) {
  impl_->offer = offer;
}
std::optional<std::uint64_t> TemplateEngineBox::propose(
    const float2* source, unsigned blocks, const BlockId* ids,
    const std::vector<compq_template::BlockFeatures>* rows) {
  return impl_->propose(source, blocks, ids, rows);
}
bool TemplateEngineBox::candidate(unsigned index) const {
  return impl_->candidate(index);
}
std::size_t TemplateEngineBox::candidate_blocks() const {
  return impl_->candidate_blocks();
}
PlanarEncodeResult TemplateEngineBox::preview(unsigned index) const {
  return impl_->preview(index);
}
void TemplateEngineBox::pack(unsigned blocks, std::vector<PlanarEncodeResult>& results,
                             const std::vector<char>& mask) {
  impl_->pack(blocks, results, mask);
}
void TemplateEngineBox::enqueue_template(const NativeDecodeItem* items, std::size_t count,
                                         unsigned* reported, hipStream_t queue) {
  impl_->enqueue_template(items, count, reported, queue);
}
void TemplateEngineBox::decode(const NativeDecodeItem* items, std::size_t count) {
  impl_->decode(items, count);
}

}  // namespace compqsim::backend::hip::native_structure_detail
