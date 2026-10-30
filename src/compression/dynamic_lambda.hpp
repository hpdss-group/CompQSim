#pragma once
#include <algorithm>
#include <cmath>
#include <limits>

#ifndef COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP
#define COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP 0
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION
#define COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION 0
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK
#define COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK 0
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK
#define COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK 0
#endif

namespace compqsim::compression {
inline double interpolate_growth(double current, double budget, double weight, bool logarithmic) {
  if (!logarithmic) return current+weight*(budget-current);
  if (weight==0) return current;
  if (weight==1) return budget;
  // Interpolate logarithms directly: budget/current can overflow even when
  // the interpolated parameter is finite. Clamp only floating rounding drift.
  const double value=std::exp(std::log(current)+weight*(std::log(budget)-std::log(current)));
  return std::clamp(value,current,budget);
}
// Research heuristic only. No probabilistic or deterministic guarantee.
struct DynamicLambdaTrace {
  double a=0, p=0, lambda_proposal=.25, lambda_before=.25, lambda_after=.25;
  double predicted_energy=0, predicted_log_norm=0, observed_energy=0, mismatch=0;
  double energy_log_error=0, norm_budget_error=0, lower_slack=0, upper_slack=0;
  double anchor_participation=-1, observed_participation=-1, participation_ratio=1;
  bool model_valid=false;
  bool budget_feedback_active=false;
  bool first_growth=false, first_growth_capped=false;
  bool recalibration_proposal=false, recalibration_completed=false;
  unsigned reason=0; // 0=no model, 1=observed, 2=rejected, 3=invalid/zero model, 4=unusable measurement, 5=unavailable participation
};
class DynamicLambda {
 public:
  explicit DynamicLambda(double cap=COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP,
                         bool logarithmic=COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION,
                         bool budget_feedback=COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK,
                         bool terminal_feedback=COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK)
      : first_growth_cap(cap), log_interpolation(logarithmic),
        budget_feedback(budget_feedback), terminal_feedback(terminal_feedback) {}
  double first_growth_cap=0, pending_growth_factor=0;
  bool log_interpolation=false;
  bool budget_feedback=false;
  bool terminal_feedback=false;
  // Directional sin^2(alpha) response after every-stage norm compensation.
  bool projective_response=false;
  bool first_growth_consumed=false, pending_growth_capped=false;
  double lambda=.25;
  double a=0, p=0, proposal_lambda=.25, energy=0, linear=0;
  bool model=false;
  // Negative means the legacy response has no participation statistic.
  double participation=-1;
  bool recalibration_pending=false, proposal_recalibration=false;
  // An exact fallback supplies no lossy response to learn from. Preserve the
  // learned confidence, but do not compare a later stage with a stale anchor.
  void clear_response() {
    a=p=energy=linear=0;
    participation=-1;
    model=false;
    pending_growth_factor=0;
    pending_growth_capped=false;
    proposal_lambda=lambda;
    recalibration_pending=false;
    proposal_recalibration=false;
  }
  // A near-zero response cannot identify the local slope. Drop that anchor,
  // retaining learned confidence, and temper the next usable extrapolation.
  // Repeated low responses do not repeatedly halve the learned confidence.
  void mark_low_response() {
    clear_response();
    recalibration_pending=true;
  }
  DynamicLambdaTrace invalidate_response() {
    DynamicLambdaTrace trace;
    trace.lambda_before = trace.lambda_after = lambda;
    trace.lambda_proposal = proposal_lambda;
    trace.reason = 4;
    const bool pending = recalibration_pending;
    clear_response();
    recalibration_pending = pending;
    return trace;
  }
  double propose(double current, double budget, double c, double log_norm,
                 double response_participation=-1) {
    // Known zero participation provides no slope; retain confidence without
    // manufacturing an arbitrarily large next ABS from its zero energy.
    if (response_participation == 0) {
      clear_response();
      return budget > 0 && std::isfinite(budget) ? std::min(current, budget) : current;
    }
    pending_growth_factor=0;pending_growth_capped=false;
    proposal_recalibration=false;
    a=current; p=budget; proposal_lambda=lambda;
    energy=c; linear=std::expm1(log_norm)-c;
    participation=response_participation;
    model=current>0 && std::isfinite(current) && c>0 && std::isfinite(c) &&
          std::isfinite(linear) && budget>0 && std::isfinite(budget);
    if (current>0 && std::isfinite(current) && budget>0 &&
        std::isfinite(budget) && budget<=current) return budget;
    if (!model) return current;
    proposal_recalibration=recalibration_pending;
    if (proposal_recalibration) proposal_lambda=.5*lambda;
    double candidate=interpolate_growth(current,budget,proposal_lambda,log_interpolation);
    if (!first_growth_consumed && first_growth_cap>1 &&
        std::isfinite(candidate) && candidate/current>first_growth_cap) {
      candidate=current*first_growth_cap;
      pending_growth_capped=true;
    }
    const double s=candidate/current;
    const double change=projective_response ? 0.0 : s*(linear+energy*s);
    if (!(candidate>0) || !std::isfinite(candidate) ||
        !(change>-1) || !std::isfinite(change)) {
      model=false;pending_growth_capped=false;return current;
    }
    if (!first_growth_consumed && candidate>current) pending_growth_factor=candidate;
    return candidate;
  }
  DynamicLambdaTrace observe(double factor, double c, double log_norm, bool accepted,
                            double lower_slack=0, double upper_slack=0,
                            bool terminal_window=false, double response_participation=-1) {
    DynamicLambdaTrace t;
    const bool effective_v2=budget_feedback && (!terminal_feedback || terminal_window);
    t.budget_feedback_active=effective_v2;
    // Host range checks may decline a proposal. Consume the first growth only
    // when that exact proposal was actually tried, including rejected trials.
    if (!first_growth_consumed && pending_growth_factor>0 && factor==pending_growth_factor) {
      t.first_growth=true;t.first_growth_capped=pending_growth_capped;
      first_growth_consumed=true;
    }
    pending_growth_factor=0;pending_growth_capped=false;
    t.a=a;t.p=p;t.lambda_proposal=proposal_lambda;t.lambda_before=lambda;
    t.recalibration_proposal=proposal_recalibration;
    t.observed_energy=std::isfinite(c)?c:0;
    t.lower_slack=std::isfinite(lower_slack)?lower_slack:0;
    t.upper_slack=std::isfinite(upper_slack)?upper_slack:0;
    t.anchor_participation=participation;
    t.observed_participation=response_participation;
    const bool anchor_known=participation>=0 && std::isfinite(participation);
    const bool observed_known=response_participation>=0 && std::isfinite(response_participation);
    if (anchor_known != observed_known || (anchor_known &&
        (!(participation>0) || !(response_participation>0)))) {
      // Missing/zero participation is not model surprise. A rejected trial
      // must not replace the response anchor; accepted trials re-anchor later.
      t.reason=5;t.lambda_after=lambda;return t;
    }
    if (anchor_known) t.participation_ratio=response_participation/participation;
    // The signed linear term uses the same error-amplitude coordinate as the
    // quadratic energy. This remains a response heuristic, not a norm law.
    const double s=model?(factor/a)*std::sqrt(t.participation_ratio):0;
    const double prediction=energy*s*s;
    const double norm_change=projective_response ? 0.0 : s*(linear+energy*s);
    const bool valid=model && factor>0 && std::isfinite(factor) &&
        prediction>0 && std::isfinite(prediction) && norm_change>-1 &&
        std::isfinite(norm_change) && c>0 && std::isfinite(c) && std::isfinite(log_norm) &&
        (!effective_v2 || (lower_slack>0 && std::isfinite(lower_slack) &&
                          upper_slack>0 && std::isfinite(upper_slack)));
    if (valid) {
      // Both raw and compensated models are measured at the actual trial
      // factor. A usable comparison revalidates either model, even when the
      // other proposal won; an untried propose() alone cannot consume this.
      t.recalibration_completed=recalibration_pending;
      recalibration_pending=false;
      t.model_valid=true;t.predicted_energy=prediction;
      t.predicted_log_norm=std::log1p(norm_change);
      const double em=std::abs(c-prediction)/std::max({c,prediction,1e-30});
      const double nm=std::abs(log_norm-t.predicted_log_norm)/
          std::max({std::abs(log_norm),std::abs(t.predicted_log_norm),c,prediction,1e-30});
      t.mismatch=std::max(em,nm);
      if (effective_v2) {
        // Logs retain the severity of a multiplicative response error without
        // forming c/prediction, which can overflow for finite inputs. The norm
        // residual consumes the pretrial budget on the side it moves toward.
        t.energy_log_error=.5*std::abs(std::log(c)-std::log(prediction));
        const double norm_error=log_norm-t.predicted_log_norm;
        const double slack=norm_error>=0 ? upper_slack : lower_slack;
        t.norm_budget_error=std::abs(norm_error)/slack;
        const double target=std::exp(-t.energy_log_error)/(1+t.norm_budget_error);
        // A finite residual divided by a tiny positive slack can overflow.
        // Keep the zero-confidence target while making diagnostic JSON finite.
        t.norm_budget_error=std::min(t.norm_budget_error,std::numeric_limits<double>::max());
        lambda=std::clamp(accepted?target:std::min(lambda,target),0.,1.);
      } else {
        const double target=1/(1+4*t.mismatch);
        const double updated=.5*lambda+.5*target;
        lambda=std::clamp(accepted?updated:std::min(updated,.5*lambda),.05,1.);
      }
      t.reason=accepted?1:2;
    } else if (!recalibration_pending && (a>0 || !accepted)) {
      lambda=effective_v2?lambda*.5:std::max(.05,lambda*.5);t.reason=3;
    }
    t.lambda_after=lambda;
    return t;
  }
};
} // namespace compqsim::compression
