#pragma once

#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/codec/planar_bound.hpp"
#include "backend/hip/codec/native_template_screen.hpp"
#include "compression/quality/moments.hpp"
#include "compression/quality/pitch_nomination.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace compqsim::backend::hip::native_structure_detail {

struct Moment { double q, mr, mi, e; };
struct Initial { double n; Moment m; std::uint64_t active; unsigned imaginary_bits; };

__host__ __device__ inline Initial add(Initial a, Initial b) {
  return {a.n + b.n,
          {a.m.q + b.m.q, a.m.mr + b.m.mr, a.m.mi + b.m.mi, a.m.e + b.m.e},
          a.active + b.active,
          a.imaginary_bits | b.imaginary_bits};
}

inline compression::BlockQuality quality(Initial input) {
  compression::BlockQuality out;
  auto& m = out.moments;
  m = {input.n, input.m.q, input.m.mr, input.m.mi, input.m.e, 0};
  if (m.n > 0.) {
    const std::complex<double> overlap{m.d_re, m.d_im};
    out.projection = overlap / m.n;
    out.residual = std::max(0., m.e - std::norm(overlap - m.n) / m.n);
    out.residual_overlap = overlap - out.projection * m.n;
  }
  return out;
}

inline bool unified_proposal_accepts(const compression::QualityMoments& m,
                                     NativeStructureCodec::Offer offer) {
  if (!(m.n > 0. && m.o > 0.) || m.nonfinite || !std::isfinite(m.d_re) ||
      !std::isfinite(m.d_im)) {
    return false;
  }
  compression::unified_window::Moments u;
  u.n = m.n;
  u.q = m.o;
  u.error = m.e;
  return compression::unified_window::guarded_proposal_accepts(
      u, offer.credit, offer.residual_cap, nullptr, offer.bound);
}

namespace real_codec {

inline double real_residual_allowance(NativeStructureCodec::Offer offer, double n) {
  return double(compression::unified_window::allowance(offer.residual_cap, n, offer.credit));
}

inline double real_nominal_allowance(NativeStructureCodec::Offer offer, double n) {
  const double target = n * std::clamp(1., offer.norm_lo, offer.norm_hi);
  const double radial = std::sqrt(target) - std::sqrt(n);
  const double nominal = offer.direction * target - radial * radial;
  return std::min(nominal, real_residual_allowance(offer, n));
}

inline bool real_dither_pitch(double n, long double active,
                              NativeStructureCodec::Offer offer, float& half) {
  if (!(n > 0. && active > 0.)) return false;
  const double budget = real_nominal_allowance(offer, n);
  const auto second_moment = compression::dither_second_moment(active);
  return budget > 0. && normalize_bound(double(std::sqrt(budget / second_moment)), half) &&
         std::sqrt(n) / (2. * double(half)) < double((1u << 22) - 2u);
}

inline bool real_accepts(Initial m, NativeStructureCodec::Offer offer) {
  return unified_proposal_accepts({m.n, m.m.q, m.m.mr, m.m.mi, m.m.e, 0}, offer);
}

}  // namespace real_codec

struct PrekeyScreenResult {
  Initial input{};
  std::vector<compq_template::BlockFeatures> rows;
};

class RealPrekeyRouteBox {
 public:
  RealPrekeyRouteBox(std::size_t count, hipStream_t queue, unsigned amplitudes);
  ~RealPrekeyRouteBox();
  RealPrekeyRouteBox(const RealPrekeyRouteBox&) = delete;
  RealPrekeyRouteBox& operator=(const RealPrekeyRouteBox&) = delete;

  static std::uint64_t device_bytes(std::size_t count);
  static std::uint64_t host_bytes(std::size_t count);

  bool can_quote() const;
  void reset();
  void set_stock_affine_direction(long double direction);
  void set_stage_budget(double energy, std::uint64_t amplitudes);
  PrekeyScreenResult screen(const float2* source, unsigned blocks, std::size_t consecutive);
  void prefetch(const float2* input, std::size_t blocks);
  std::vector<char> quote_real_window(const float2* source, unsigned blocks,
                                      NativeStructureCodec::Offer offer,
                                      Initial input,
                                      const std::vector<compq_template::BlockFeatures>& rows,
                                      bool all_unmasked);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class TemplateEngineBox {
 public:
  TemplateEngineBox(std::size_t count, hipStream_t stream,
                    std::vector<StageProductPrior> stage_priors,
                    unsigned amplitudes, WorkspaceLayout layout);
  ~TemplateEngineBox();
  TemplateEngineBox(const TemplateEngineBox&) = delete;
  TemplateEngineBox& operator=(const TemplateEngineBox&) = delete;

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes);
  static std::uint64_t host_bytes(std::size_t count);

  void reset_for_run(std::vector<StageProductPrior> stage_priors);
  void configure(NativeStructureCodec::Offer offer, std::size_t stage);
  void set_offer(NativeStructureCodec::Offer offer);
  std::optional<std::uint64_t> propose(const float2* source, unsigned blocks,
                                       const BlockId* ids,
                                       const std::vector<compq_template::BlockFeatures>* rows);
  bool candidate(unsigned index) const;
  std::size_t candidate_blocks() const;
  PlanarEncodeResult preview(unsigned index) const;
  void pack(unsigned blocks, std::vector<PlanarEncodeResult>& results,
            const std::vector<char>& mask);
  void enqueue_template(const NativeDecodeItem* items, std::size_t count,
                        unsigned* reported, hipStream_t queue);
  void decode(const NativeDecodeItem* items, std::size_t count);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class RealWireWorkspaceBox {
 public:
  RealWireWorkspaceBox(std::size_t count, hipStream_t queue, bool dither_key_replay,
                       unsigned amplitudes, WorkspaceLayout layout);
  ~RealWireWorkspaceBox();
  RealWireWorkspaceBox(const RealWireWorkspaceBox&) = delete;
  RealWireWorkspaceBox& operator=(const RealWireWorkspaceBox&) = delete;

  static std::uint64_t device_bytes(std::size_t count, unsigned amplitudes);
  static std::uint64_t host_bytes(std::size_t count, unsigned amplitudes);

  hipStream_t queue() const noexcept;
  bool encode(const float2* source, unsigned blocks, const Initial& observed,
              NativeStructureCodec::Offer offer, PlanarEncodeResult* out,
              unsigned first_block);
  void enqueue_real(const NativeDecodeItem* items, unsigned count,
                    unsigned* failures, hipStream_t queue);
  void decode(const NativeDecodeItem* items, unsigned count);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace compqsim::backend::hip::native_structure_detail
