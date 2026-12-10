// Stage budget and quality decisions use measured or certified inputs from
// the driver. The driver owns reductions, storage and the commit fence.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

#include "compression/compensated_response.hpp"
#include "compression/error_control.hpp"
#include "compression/fidelity_policy.hpp"
#include "compression/invalid_recovery.hpp"
#include "compression/norm_gain.hpp"
#include "compression/unified_window_budget.hpp"
#include "runtime/quality_gate.hpp"

namespace compqsim::stage_fidelity {

// Constrain every window with the same projection and the same radial band.
// A window offers actual encoded moments to the unmodified stage ledger.
struct StructureOffer {
  double direction, norm_lo, norm_hi;
};


struct AffineOffer {
  long double direction=0.L, slope=0.L, target=0.L;
  bool active=false;
};

// For RSS angles in [0, pi/2], sin(sqrt(t))^2 is concave with f(0)=0.
// Thus cos(hypot(used, alpha))^2 >= cos(used)^2 - sin(alpha)^2.
// The sufficient stage debit is E <= W*Q - T*N. Its components add over
// disjoint windows. This pilot keeps the existing floating stage audit.
inline AffineOffer make_affine_offer(const compression::ErrorController& controller,
                                    const compression::TrialProposal& proposal,
                                    const StructureOffer& offer, bool enabled) {
  if (!enabled || proposal.exact) return {};
  namespace uw = compression::unified_window;
  const long double u=controller.used_angle(), lower=controller.used_log_norm_lower(),
      upper=controller.used_log_norm_upper(), delta=proposal.delta;
  if (!(u>=0.L && u<=.5L && std::abs(lower)<=.5L && std::abs(upper)<=.5L &&
        delta>=0.L && delta<1.L))
    throw std::logic_error("guarded affine stage lies outside the coefficient domain");
  const auto u2=u*u;
  // cos(u)^2 alternating expansion ending at its negative sixth-degree term.
  auto w=uw::down(1.L-u2+u2*u2*(1.L/3.L-2.L*u2/45.L)-uw::coefficient_pad);
  auto t=uw::up((1.L-delta)*(uw::exp_polynomial(-lower)+uw::exp_tail(lower))+
                     uw::coefficient_pad);
  const auto upper_ratio=uw::down((1.L+delta)*(uw::exp_polynomial(-upper)-uw::exp_tail(upper))-
                                  uw::coefficient_pad);
  if (controller.strategy()==FidelityStrategy::kTriangle && u>0.L && w>t) {
    // For p=sin^2(alpha), cos^2(u+alpha) >= w-p-2*u*sqrt(p).
    // Bound 2*sqrt(p) by lambda+p/lambda. Any lambda>0 is valid;
    // choose it near the actual stage offer and retain an identity envelope.
    const auto lambda=std::min(std::sqrt(static_cast<long double>(offer.direction)),
                               (w-t)/(2.L*u));
    if (!(lambda>0.L)) throw std::logic_error("triangle affine stage has no angle allowance");
    const auto scale=uw::up(1.L+uw::up(u/lambda));
    w=uw::down(uw::down(w-uw::up(u*lambda))/scale);
    t=uw::up(t/scale);
  }
  const auto direction=uw::down(w-t);
  if (!(direction>=0.L && w>direction && offer.norm_lo>0. &&
        offer.norm_lo<=1. && offer.norm_hi>=1. && offer.norm_hi<=upper_ratio))
    throw std::logic_error("guarded affine stage has no certified identity/norm envelope");
  return {direction,w,t,true};
}

inline StructureOffer make_window_offer(double fidelity_error_budget, const compression::ErrorController& control,
                              compression::TrialProposal proposal, std::size_t stages,
                              double first_factor, bool tighten_norm = false) {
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
  const double retry = proposal.attempt ? std::min(1.,proposal.factor/first_factor) : 1.;
  const double sine = std::sin(.995*paced*retry);
  const double norm_retry = tighten_norm ? retry : 1.;
  return {sine*sine,std::exp(-norm_retry*negative),std::exp(norm_retry*positive)};
}

inline std::array<double, 2> modeled_overlap_interval(
    const compression::ErrorController& controller,
    const compression::StageQuality& quality) {
  const double angle = compression::accumulated_angle(
      controller.strategy(), controller.used_angle(), quality.alpha);
  const double lower = quality.norm_interval ? quality.log_norm_lower : quality.log_norm;
  const double upper = quality.norm_interval ? quality.log_norm_upper : quality.log_norm;
  return {std::exp(controller.used_log_norm_lower() + lower) * std::pow(std::cos(angle), 2),
          std::exp(controller.used_log_norm_upper() + upper)};
}

struct CertifiedStageLimits {
  long double direction=0.L, slope=0.L, lo=1.L, hi=1.L;
};

// Use the final serialized candidate's existing moments. No codec rerun or
// validation decode is needed. The old quality gate still audits the same
// packet in this single-rank pilot and supplies the unchanged ledger values.
inline bool certified_stage_packet(const CertifiedStageLimits& limits,
                            const compression::TrialProposal& proposal,
                            const compression::StageQuality& raw) {
  namespace uw = compression::unified_window;
  uw::Moments moments;
  moments.add(raw.moments);
  if (!raw.valid || !uw::guarded_valid(moments) || !(moments.n>0.L)) return false;
  if (proposal.exact)
    return moments.n==moments.q && moments.error==0.L && raw.alpha==0. && raw.log_norm==0.;
  return uw::guarded_accepts(moments,limits.direction,limits.slope,limits.lo,limits.hi,0.L);
}

struct GainRoundingBounds {
  long double qlo, nlo, ratio_lo, ratio_hi, rounding_sine_squared;
};

inline std::optional<GainRoundingBounds> gain_rounding_bounds(const compression::StageQuality& raw,
                                                       std::uint64_t amplitudes,float gain) {
  namespace uw=compression::unified_window;
  if (!std::isfinite(gain) || gain<std::numeric_limits<float>::min()) return std::nullopt;
  const long double g=gain;
  const auto qlo=uw::moment_lower(raw.moments.o), qhi=uw::moment_upper(raw.moments.o);
  const auto nlo=uw::moment_lower(raw.moments.n), nhi=uw::moment_upper(raw.moments.n);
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
  return GainRoundingBounds{qlo,nlo,ratio_lo,ratio_hi,rounding_sine_squared};
}

inline bool certified_stage_gain(const CertifiedStageLimits& limits,
                          const compression::StageQuality& raw, std::uint64_t amplitudes,
                          float applied_gain) {
  namespace uw=compression::unified_window;
  if (applied_gain==1.f) return true;
  const auto bounds=gain_rounding_bounds(raw,amplitudes,applied_gain);
  if (!bounds) return false;
  const auto pre_sine_squared=uw::up(uw::moment_upper(raw.moments.e)/bounds->qlo);
  if (!(pre_sine_squared<.25L)) return false;
  const auto sine_squared=uw::up(pre_sine_squared+bounds->rounding_sine_squared);
  const auto angular=uw::down(limits.slope-sine_squared);
  const auto target=uw::up(limits.slope-limits.direction);
  return angular>0.L && uw::down(bounds->ratio_lo*angular)>target && bounds->ratio_hi<=limits.hi;
}


inline compression::CompensatedResponse stage_common_gain(const compression::StageQuality& raw,
                                                    std::uint64_t amplitudes,
                                                    long double target) {
  compression::CompensatedResponse result;
  if (!raw.valid || !(raw.moments.n>0. && raw.moments.o>0.)) return result;
  const auto request=std::sqrt(target*raw.moments.n/raw.moments.o);
  if (!(request>=std::numeric_limits<float>::min() && request<=std::numeric_limits<float>::max()))
    return result;
  result.gain=compression::make_norm_gain_quality_for_gain(raw,amplitudes,static_cast<float>(request));
  if (result.gain.valid) {
    result.quality=compression::compensated_quality(result.gain);
    result.valid=true;
  }
  return result;
}

inline bool certified_stage_common_gain(const CertifiedStageLimits& limits,
                                 const compression::StageQuality& raw,
                                 std::uint64_t amplitudes,float gain) {
  namespace uw=compression::unified_window;
  const auto bounds=gain_rounding_bounds(raw,amplitudes,gain);
  if (!bounds) return false;
  const auto padded_sine_sq=uw::up(uw::up(uw::moment_upper(raw.moments.e)/bounds->nlo)+
                                    bounds->rounding_sine_squared);
  const auto angular=uw::down(limits.slope-padded_sine_sq);
  return bounds->ratio_hi<=limits.hi && angular>0.L &&
      uw::down(bounds->ratio_lo*angular)>uw::up(limits.slope-limits.direction);
}


struct StagePacketCertificate {
  bool raw_packet;
  bool packet;
  long double gain_residual_cap;
};

inline StagePacketCertificate certify_stage_candidate(const CertifiedStageLimits& limits,
                                                       const compression::TrialProposal& proposal,
                                                       const compression::StageQuality& raw,
                                                       bool limits_valid, bool use_common_gain) {
  namespace uw=compression::unified_window;
  const bool raw_packet=limits_valid && certified_stage_packet(limits,proposal,raw);
  const auto& m=raw.moments;
  const auto cap=use_common_gain ? uw::guarded_stage_gain_cap(limits.direction,limits.slope,limits.hi) : 0.L;
  const bool packet=limits_valid && (use_common_gain
      ? raw.valid && m.n>0. && uw::guarded_proposal_accepts(
          {m.n,m.o,m.e},limits.direction,limits.slope,limits.lo,limits.hi,0.L,cap)
      : raw_packet);
  return {raw_packet,packet,cap};
}

struct StageQualitySelection {
  QualityGateDecision gate;
  bool corrected_accepted;
};

inline StageQualitySelection select_stage_quality(const compression::ErrorController& controller,
                                                 const compression::TrialProposal& proposal,
                                                 const compression::StageQuality& raw,
                                                 const compression::CompensatedResponse& compensated,
                                                 bool raw_accepted, bool response_proposal_compensated,
                                                 bool use_common_gain, bool keep_raw) {
  const bool corrected_accepted=!proposal.exact && compensated.valid &&
      controller.accepts(compensated.quality);
  if (use_common_gain) {
    if (keep_raw) return {{true,QualityChoice::kRaw},corrected_accepted};
    if (corrected_accepted) return {{true,QualityChoice::kCompensated},true};
    return {{false,QualityChoice::kInvalid},false};
  }

  QualityGateInputs inputs;
  inputs.proposal_exact=proposal.exact;
  inputs.compensated_valid=compensated.valid;
  inputs.raw_accepted=raw_accepted;
  inputs.corrected_accepted=corrected_accepted;
  inputs.response_proposal_compensated=response_proposal_compensated;
  inputs.can_use_raw_after_invalid_compensation=
      !proposal.exact && !compensated.valid && response_proposal_compensated &&
      compression::can_use_raw_after_invalid_compensation(raw,compensated,response_proposal_compensated);
  return {decide_quality_gate(inputs),corrected_accepted};
}

}  // namespace compqsim::stage_fidelity
