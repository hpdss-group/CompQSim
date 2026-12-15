#include "compression/stage_fidelity.hpp"

#include "compression/compensated_response.hpp"
#include "compression/fidelity_policy.hpp"
#include "compression/unified_window_budget.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

namespace compqsim::stage_fidelity {
namespace {

// For RSS angles in [0, pi/2], sin(sqrt(t))^2 is concave with f(0)=0.
// Thus cos(hypot(used, alpha))^2 >= cos(used)^2 - sin(alpha)^2.
// The sufficient stage debit is E <= W*Q - T*N. Its components add over
// disjoint windows. Nullopt means the certified envelope does not fit at
// this budget; coefficient-domain violations still throw.
std::optional<AffineOffer> make_affine_offer(const compression::ErrorController& controller,
                                             const compression::TrialProposal& proposal,
                                             const StructureOffer& offer,
                                             const compression::NumericBound& bound) {
  namespace uw = compression::unified_window;
  const long double u=controller.used_angle(), lower=controller.used_log_norm_lower(),
      upper=controller.used_log_norm_upper(), delta=proposal.delta;
  if (!(u>=0.L && u<=.5L && std::abs(lower)<=.5L && std::abs(upper)<=.5L &&
        delta>=0.L && delta<1.L))
    throw std::logic_error("guarded affine stage lies outside the coefficient domain");
  const auto u2=u*u;
  const long double coefficient_pad = bound.residual_pad;
  // cos(u)^2 alternating expansion ending at its negative sixth-degree term.
  auto w=uw::down(1.L-u2+u2*u2*(1.L/3.L-2.L*u2/45.L)-coefficient_pad);
  auto t=uw::up((1.L-delta)*(uw::exp_polynomial(-lower)+uw::exp_tail(lower))+
                     coefficient_pad);
  const auto upper_ratio=uw::down((1.L+delta)*(uw::exp_polynomial(-upper)-uw::exp_tail(upper))-
                                  coefficient_pad);
  if (controller.strategy()==FidelityStrategy::kTriangle && u>0.L && w>t) {
    // For p=sin^2(alpha), cos^2(u+alpha) >= w-p-2*u*sqrt(p).
    // Bound 2*sqrt(p) by lambda+p/lambda. Any lambda>0 is valid;
    // choose it near the actual stage offer and retain an identity envelope.
    const auto lambda=std::min(std::sqrt(static_cast<long double>(offer.direction)),
                               (w-t)/(2.L*u));
    if (!(lambda>0.L)) return std::nullopt;
    const auto scale=uw::up(1.L+uw::up(u/lambda));
    w=uw::down(uw::down(w-uw::up(u*lambda))/scale);
    t=uw::up(t/scale);
  }
  const auto direction=uw::down(w-t);
  if (!(direction>=0.L && w>direction && offer.norm_lo>0. &&
        offer.norm_lo<=1. && offer.norm_hi>=1. && offer.norm_hi<=upper_ratio))
    return std::nullopt;
  return AffineOffer{direction,w,t};
}

StructureOffer make_window_offer(double fidelity_error_budget,
                                 const compression::ErrorController& control,
                                 const compression::TrialProposal& proposal,
                                 std::size_t stages) {
  if (proposal.exact) return {0.,1.,1.};
  const double loss = .99*fidelity_error_budget;
  const double lower = control.used_log_norm_lower();
  const double upper = control.used_log_norm_upper();
  const double used = control.used_angle();
  const double log_cos = std::log(std::cos(used));
  const auto remaining = stages-proposal.stage;
  const double current_room = lower+2.*log_cos-std::log1p(-proposal.delta);
  const double terminal_room = lower+2.*log_cos-std::log1p(-loss);
  const double upper_room = std::min(std::log1p(proposal.delta)-upper,
      (std::log1p(loss)-upper)/remaining);
  if (!(current_room > 0. && terminal_room > 0. && upper_room > 0.))
    return {0.,1.,1.};

  // Reserve up to one eighth of the smaller lower-overlap allowance for
  // negative raw norm drift. Positive drift does not buy directional credit.
  const double negative = .125*std::min(current_room,terminal_room/remaining);
  const double positive = .90*upper_room;
  const auto physical_cap = [&](double log_limit) {
    return std::acos(std::clamp(std::exp(.5*log_limit),0.,1.));
  };
  const double current = physical_cap(std::log1p(-proposal.delta)-lower+negative);
  const double terminal = physical_cap(std::log1p(-loss)-lower+remaining*negative);
  const double paced = std::min(std::asin(std::clamp(proposal.tau,0.,1.)),
      std::min(compression::remaining_angle_share(control.strategy(),current,used,1),
               compression::remaining_angle_share(control.strategy(),terminal,used,remaining)));
  const double sine = std::sin(.995*paced);
  return {sine*sine,std::exp(-negative),std::exp(positive)};
}

}  // namespace

std::optional<StageOffers> make_stage_offers(double fidelity_error_budget,
                                             const compression::ErrorController& controller,
                                             const compression::TrialProposal& proposal,
                                             std::size_t stages,
                                             const compression::NumericBound& bound) {
  if (proposal.exact) return StageOffers{{0., 1., 1.}, AffineOffer{}};
  const StructureOffer window =
      make_window_offer(fidelity_error_budget, controller, proposal, stages);
  const std::optional<AffineOffer> affine =
      make_affine_offer(controller, proposal, window, bound);
  if (!affine) return std::nullopt;
  return StageOffers{window, *affine};
}

namespace {

// Use the final serialized candidate's existing moments. No codec rerun or
// validation decode is needed. The controller audits the same packet
// and supplies the measured values for the stage ledger.
bool certified_stage_packet(const CertifiedStageLimits& limits,
                            const compression::TrialProposal& proposal,
                            const compression::StageQuality& raw) {
  namespace uw = compression::unified_window;
  uw::Moments moments;
  moments.add(raw.moments);
  if (!raw.valid || !uw::guarded_valid(moments) || !(moments.n>0.L)) return false;
  if (proposal.exact)
    return moments.n==moments.q && moments.error==0.L && raw.alpha==0. && raw.log_norm==0.;
  return uw::guarded_accepts(moments,limits.direction,limits.slope,limits.lo,limits.hi,0.L,
                             limits.bound);
}

struct GainRoundingBounds {
  long double nlo, ratio_lo, ratio_hi, rounding_sine_squared;
};

std::optional<GainRoundingBounds> gain_rounding_bounds(const compression::StageQuality& raw,
                                                       std::uint64_t amplitudes, float gain,
                                                       const compression::NumericBound& bound) {
  namespace uw=compression::unified_window;
  if (!std::isfinite(gain) || gain<std::numeric_limits<float>::min()) return std::nullopt;
  const long double g=gain;
  const auto pad=bound.energy_pad;
  const auto qlo=uw::moment_lower(raw.moments.o,pad), qhi=uw::moment_upper(raw.moments.o,pad);
  const auto nlo=uw::moment_lower(raw.moments.n,pad), nhi=uw::moment_upper(raw.moments.n,pad);
  if (!(qlo>0.L && nlo>0.L)) return std::nullopt;
  const long double fmax=std::numeric_limits<float>::max();
  if (!(uw::up(uw::up(g*g)*qhi)<uw::down(fmax*fmax*.25L))) return std::nullopt;
  // Bound real FP32 scaling after reload or final access, including flush.
  // min(1,Q) <= sqrt(Q), and sqrt(2*amplitudes) <= 2*amplitudes.
  const auto scaled_norm=uw::down(g*std::min(1.L,qlo));
  if (!(scaled_norm>0.L)) return std::nullopt;
  const auto flush=uw::up(2.L*amplitudes*uw::up(g+1.L)*std::numeric_limits<float>::min());
  const auto rho=g==1.L ? 0.L : uw::up(0x1p-24L+uw::up(flush/scaled_norm));
  if (!(rho>=0.L && rho<.25L)) return std::nullopt;
  const auto one_minus=uw::down(1.L-rho), one_plus=uw::up(1.L+rho);
  const auto beta=uw::up(rho/one_minus);
  const auto rounding_sine_squared=uw::up(uw::up(2.L*beta)+uw::up(beta*beta));
  const auto scale_lo=uw::down(g*one_minus), scale_hi=uw::up(g*one_plus);
  const auto ratio_lo=uw::down(uw::down(uw::down(scale_lo*scale_lo)*qlo)/nhi);
  const auto ratio_hi=uw::up(uw::up(uw::up(scale_hi*scale_hi)*qhi)/nlo);
  return GainRoundingBounds{nlo,ratio_lo,ratio_hi,rounding_sine_squared};
}

compression::NormGainQuality stage_common_gain(const compression::StageQuality& raw,
                                               std::uint64_t amplitudes,
                                               long double target,
                                               const compression::NumericBound& bound) {
  if (!raw.valid || !(raw.moments.n>0. && raw.moments.o>0.)) return {};
  const auto request=std::sqrt(target*raw.moments.n/raw.moments.o);
  if (!(request>=std::numeric_limits<float>::min() && request<=std::numeric_limits<float>::max()))
    return {};
  return compression::make_norm_gain_quality_for_gain(raw,amplitudes,static_cast<float>(request),bound);
}

bool certified_stage_common_gain(const CertifiedStageLimits& limits,
                                 const compression::StageQuality& raw,
                                 std::uint64_t amplitudes, float gain) {
  namespace uw=compression::unified_window;
  const auto bounds=gain_rounding_bounds(raw,amplitudes,gain,limits.bound);
  if (!bounds) return false;
  const auto padded_sine_sq=uw::up(uw::up(uw::moment_upper(raw.moments.e,
                                    limits.bound.energy_pad)/bounds->nlo)+
                                    bounds->rounding_sine_squared);
  const auto angular=uw::down(limits.slope-padded_sine_sq);
  return bounds->ratio_hi<=limits.hi && angular>0.L &&
      uw::down(bounds->ratio_lo*angular)>uw::up(limits.slope-limits.direction);
}

}  // namespace

StageAssessment assess_stage(const CertifiedStageLimits& limits,
                             const compression::ErrorController& controller,
                             const compression::TrialProposal& proposal,
                             const compression::StageQuality& raw,
                             std::uint64_t slots, bool limits_valid,
                             bool stage_gain_enabled) {
  namespace uw = compression::unified_window;
  StageAssessment result;
  result.stage_gain = stage_gain_enabled && !proposal.exact;
  const bool raw_packet = limits_valid && certified_stage_packet(limits, proposal, raw);
  const auto& m = raw.moments;
  const auto cap = result.stage_gain ?
      uw::guarded_stage_gain_cap(limits.direction, limits.slope, limits.hi) : 0.L;
  result.packet = limits_valid && (result.stage_gain
      ? raw.valid && m.n > 0. && uw::guarded_proposal_accepts(
          {m.n, m.o, m.e}, limits.direction, limits.slope, limits.lo, limits.hi, 0.L, cap,
          nullptr, limits.bound)
      : raw_packet);

  result.keep_raw = raw_packet && controller.accepts(raw);
  result.gain_target = result.stage_gain ? uw::stage_gain_target(limits.hi) : 0.L;

  result.quality = raw;
  if (result.stage_gain && !result.keep_raw) {
    result.gain_quality = stage_common_gain(raw, slots, result.gain_target, limits.bound);
    if (result.gain_quality.valid) {
      const auto corrected = compression::compensated_quality(result.gain_quality);
      result.use_gain = controller.accepts(corrected);
      if (result.use_gain) {
        result.quality = corrected;
        result.gain = result.gain_quality.gain;
      }
    }
  }

  result.certified_gain = result.packet && (!result.stage_gain || result.keep_raw ||
      certified_stage_common_gain(limits, raw, slots, result.gain));
  result.audit = result.keep_raw || result.use_gain;
  if (result.stage_gain) {
    result.gain_residual_cap = cap >= 0.L ? cap :
        uw::stage_gain_residual_cap(limits.direction, limits.slope, limits.hi);
  }
  return result;
}

}  // namespace compqsim::stage_fidelity
