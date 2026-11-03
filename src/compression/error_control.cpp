#include "compression/error_control.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifndef COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP
#define COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP 2
#endif
#ifndef COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT
#define COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT 98
#endif
static_assert(COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT == 98 ||
              COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT == 92 ||
              COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT == 90,
              "compensated retry percent must be 98, 92 or 90");
#ifndef COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT
#define COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT 100
#endif
static_assert(COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT > 0 &&
              COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT <= 100,
              "fidelity angle usage percent must be in (0, 100]");

namespace compqsim::compression {
namespace {

constexpr double kHalfPi = 1.57079632679489661923;
constexpr double kMargin = 0.99;
constexpr unsigned kLossyAttempts = 6;

double accumulated_angle(ControlMode mode, double used, double increment) {
#if COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
  // Empirical research model only: omitting inter-stage correlations does not
  // establish either a deterministic or a probabilistic fidelity certificate.
  if (mode == ControlMode::kFidelityModel) return std::hypot(used, increment);
#else
  static_cast<void>(mode);
#endif
  return used + increment;
}

double remaining_angle_share(ControlMode mode, double cap, double used,
                             std::size_t remaining) {
#if COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
  if (mode == ControlMode::kFidelityModel)
    return std::sqrt(std::max(0.0, (cap - used) * (cap + used)) /
                     static_cast<double>(remaining));
#else
  static_cast<void>(mode);
#endif
  return std::max(0.0, cap - used) / static_cast<double>(remaining);
}

double forecast_angle(ControlMode mode, double used, double increment,
                      std::size_t remaining) {
#if COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
  if (mode == ControlMode::kFidelityModel)
    return std::hypot(used, std::sqrt(static_cast<double>(remaining)) * increment);
#else
  static_cast<void>(mode);
#endif
  return used + static_cast<double>(remaining) * increment;
}

struct Sum {
  double sum = 0.0;
  double correction = 0.0;
  void add(double value) {
    const double next = sum + value;
    correction += std::abs(sum) >= std::abs(value)
                      ? (sum - next) + value
                      : (value - next) + sum;
    sum = next;
  }
  double value() const { return sum + correction; }
};

bool finite(std::complex<double> value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

bool valid_moments(const QualityMoments& m) {
  return m.nonfinite == 0 && std::isfinite(m.n) && m.n >= 0.0 &&
         std::isfinite(m.o) && m.o >= 0.0 && std::isfinite(m.d_re) &&
         std::isfinite(m.d_im) && std::isfinite(m.e) && m.e >= 0.0;
}

bool valid_quality(const StageQuality& q) {
  return q.valid && valid_moments(q.moments) && q.moments.n > 0.0 &&
         q.moments.o > 0.0 &&
         (!q.norm_interval || (std::isfinite(q.log_norm_lower) &&
          std::isfinite(q.log_norm_upper) && q.log_norm_lower <= q.log_norm &&
          q.log_norm <= q.log_norm_upper)) && std::isfinite(q.residual) && q.residual >= 0.0 &&
         std::isfinite(q.alpha) && q.alpha >= 0.0 && q.alpha <= kHalfPi &&
         std::isfinite(q.log_norm) && std::isfinite(q.relative_l2) &&
         q.relative_l2 >= 0.0;
}

template <class Scalar>
BlockQuality measure(const std::complex<Scalar>* input,
                     const std::complex<Scalar>* output, std::size_t count) {
  if (count != 0 && (input == nullptr || output == nullptr)) {
    throw std::invalid_argument("compqsim: null quality measurement input");
  }
  BlockQuality block;
  Sum n, o, dr, di, e;
  for (std::size_t i = 0; i < count; ++i) {
    const std::complex<double> u(input[i]), v(output[i]);
    if (!finite(u) || !finite(v)) {
      ++block.moments.nonfinite;
      continue;
    }
    n.add(std::norm(u));
    o.add(std::norm(v));
    const auto d = std::conj(u) * v;
    dr.add(d.real());
    di.add(d.imag());
    e.add(std::norm(v - u));
  }
  block.moments.n = n.value();
  block.moments.o = o.value();
  block.moments.d_re = dr.value();
  block.moments.d_im = di.value();
  block.moments.e = e.value();
  if (!valid_moments(block.moments)) {
    if (block.moments.nonfinite == 0) {
      ++block.moments.nonfinite;
    }
    return block;
  }
  if (block.moments.n > 0.0) {
    block.projection = std::complex<double>(block.moments.d_re, block.moments.d_im) /
                       block.moments.n;
  }
  Sum residual, zr, zi;
  for (std::size_t i = 0; i < count; ++i) {
    const std::complex<double> u(input[i]), v(output[i]);
    const auto r = v - block.projection * u;
    const auto z = std::conj(u) * r;
    residual.add(std::norm(r));
    zr.add(z.real());
    zi.add(z.imag());
  }
  block.residual = residual.value();
  block.residual_overlap = {zr.value(), zi.value()};
  if (!finite(block.projection) || !std::isfinite(block.residual) ||
      !finite(block.residual_overlap)) {
    ++block.moments.nonfinite;
  }
  return block;
}

}  // namespace

BlockQuality measure_block_quality(const std::complex<float>* input,
                                   const std::complex<float>* output,
                                   std::size_t count) {
  return measure(input, output, count);
}

BlockQuality measure_block_quality(const std::complex<double>* input,
                                   const std::complex<double>* output,
                                   std::size_t count) {
  return measure(input, output, count);
}

double corrected_residual(const BlockQuality& block,
                          std::complex<double> global_projection) {
  const double invalid = std::numeric_limits<double>::quiet_NaN();
  if (!valid_moments(block.moments) || !finite(block.projection) ||
      !finite(global_projection) || !finite(block.residual_overlap) ||
      !std::isfinite(block.residual) || block.residual < 0.0) {
    return invalid;
  }
  const auto delta = block.projection - global_projection;
  const double spread = block.moments.n * std::norm(delta);
  const double cross = 2.0 * std::real(std::conj(delta) * block.residual_overlap);
  const double result = (block.residual + spread) + cross;
  if (!std::isfinite(result)) {
    return invalid;
  }
  if (result < 0.0) {
    // Bound cancellation using the terms actually summed, not the state norm:
    // a large norm must not hide a materially inconsistent negative residual.
    const double roundoff = 64.0 * std::numeric_limits<double>::epsilon() *
                            (block.residual + spread + std::abs(cross));
    return result >= -roundoff ? 0.0 : invalid;
  }
  return result;
}

StageQuality finish_quality(const QualityMoments& global_moments,
                            double global_residual) {
  StageQuality q;
  q.moments = global_moments;
  q.residual = global_residual;
  if (!valid_moments(q.moments) || !(q.moments.n > 0.0) ||
      !(q.moments.o > 0.0) || !std::isfinite(q.residual) || q.residual < 0.0) {
    return q;
  }
  const double residual_fraction = q.residual / q.moments.o;
  if (residual_fraction > 1.0 + 64.0 * std::numeric_limits<double>::epsilon()) {
    return q;
  }
  q.alpha = std::asin(std::sqrt(std::min(1.0, residual_fraction)));
  const double ratio = q.moments.o / q.moments.n;
  q.log_norm = ratio > 0.0 && std::isfinite(ratio)
                   ? std::log(ratio)
                   : std::log(q.moments.o) - std::log(q.moments.n);
  q.relative_l2 = std::sqrt(q.moments.e) / std::sqrt(q.moments.n);
  q.valid = std::isfinite(q.alpha) && std::isfinite(q.log_norm) &&
            std::isfinite(q.relative_l2);
  return q;
}

StageQuality summarize_quality(const std::vector<BlockQuality>& blocks) {
  QualityMoments total;
  Sum n, o, dr, di, e;
  std::uint64_t response_scalars = 0;
  bool response_known = !blocks.empty();
  for (const auto& block : blocks) {
    response_known = response_known && block.response_scalars_known;
    if (block.response_scalars > std::numeric_limits<std::uint64_t>::max() - response_scalars)
      response_known = false;
    else response_scalars += block.response_scalars;
    n.add(block.moments.n);
    o.add(block.moments.o);
    dr.add(block.moments.d_re);
    di.add(block.moments.d_im);
    e.add(block.moments.e);
    const auto room = std::numeric_limits<std::uint64_t>::max() - total.nonfinite;
    total.nonfinite += std::min(room, block.moments.nonfinite);
    if (!valid_moments(block.moments)) {
      total.nonfinite = std::max<std::uint64_t>(total.nonfinite, 1);
    }
  }
  total.n = n.value();
  total.o = o.value();
  total.d_re = dr.value();
  total.d_im = di.value();
  total.e = e.value();
  if (!valid_moments(total) || total.n <= 0.0) {
    return finish_quality(total, 0.0);
  }
  const std::complex<double> global_projection =
      std::complex<double>(total.d_re, total.d_im) / total.n;
  Sum residual;
  for (const auto& block : blocks) {
    residual.add(corrected_residual(block, global_projection));
  }
  auto quality = finish_quality(total, residual.value());
  quality.response_scalars = response_scalars;
  quality.response_scalars_known = response_known;
  return quality;
}

double TrialProposal::native_tolerance(double component_norm_squared,
                                       std::size_t component_count) const {
  if (!std::isfinite(component_norm_squared) || component_norm_squared < 0.0) {
    throw std::invalid_argument("compqsim: invalid component norm for compression");
  }
  if (exact || component_norm_squared == 0.0 || component_count == 0) {
    return 0.0;
  }
  const double value = kMargin * tau * factor *
                       (std::sqrt(component_norm_squared) /
                        std::sqrt(static_cast<double>(component_count)));
  return std::isfinite(value) && value >= std::numeric_limits<double>::min()
             ? value
             : 0.0;
}

ErrorController::ErrorController(ControlMode mode, double rms_tolerance,
                                 double fidelity_target, std::size_t stage_count,
                                 bool gentle_rejection, bool normalize_proposals)
    : mode_(mode), rms_tolerance_(rms_tolerance),
      loss_(kMargin * (1.0 - fidelity_target)), angle_cap_(0.0),
      stage_count_(stage_count), gentle_rejection_(gentle_rejection),
      normalize_proposals_(normalize_proposals) {
  if ((mode != ControlMode::kExact && mode != ControlMode::kRms &&
       mode != ControlMode::kFidelityModel) ||
      !std::isfinite(rms_tolerance) || rms_tolerance < 0.0 ||
      !std::isfinite(fidelity_target) || fidelity_target <= 0.0 ||
      fidelity_target > 1.0) {
    throw std::invalid_argument("compqsim: invalid compression error controller options");
  }
  angle_cap_ = normalize_proposals_ ? std::acos(std::sqrt(1.0 - loss_))
      : std::acos(std::sqrt((1.0 - loss_) / (1.0 + loss_)));
#if COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT < 100
  // Store the cap in actual measured-angle units, just like used_angle_.
  angle_cap_ *= angle_usage_ratio();
#endif
  if (mode_ == ControlMode::kRms) {
    factor_ = 1.0;
  }
}

double ErrorController::angle_usage_ratio() const noexcept {
  return mode_ == ControlMode::kFidelityModel
      ? COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT / 100.0 : 1.0;
}

double ErrorController::budget_angle(double actual_angle) const noexcept {
#if COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT < 100
  return actual_angle / angle_usage_ratio();
#else
  // Preserve the original arithmetic exactly for the control arm.
  return actual_angle;
#endif
}

bool ErrorController::satisfies_lower_budget(double lower_log_overlap, double delta) const {
#if COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT < 100
  // A zero budget must still accept an exact round trip (target H == 1).
  if (delta > 0.0) return lower_log_overlap > std::log1p(-delta);
#endif
  return lower_log_overlap >= std::log1p(-delta);
}

TrialProposal ErrorController::proposal() const {
  if (complete()) {
    throw std::logic_error("compqsim: no compression stage remains");
  }
  TrialProposal out;
  out.stage = completed_stages_;
  out.attempt = attempt_;
  out.factor = factor_;
  out.delta = loss_ * (static_cast<double>(completed_stages_ + 1) /
                       static_cast<double>(stage_count_));
  out.tau = mode_ == ControlMode::kRms
                ? rms_tolerance_
                : std::sin(remaining_angle_share(mode_, angle_cap_, used_angle_,
                                                 stage_count_ - completed_stages_));
  out.exact = mode_ == ControlMode::kExact || attempt_ >= kLossyAttempts ||
              !(out.tau * out.factor > 0.0);
  return out;
}

bool ErrorController::accepts_increment(double alpha, double log_norm) const {
  return accepts_interval(alpha, log_norm, log_norm);
}

bool ErrorController::accepts_interval(double alpha, double lower, double upper) const {
  if (complete()) return false;
  const double a = budget_angle(accumulated_angle(mode_, used_angle_, alpha));
  const double lo = used_log_norm_lower_ + lower;
  const double hi = used_log_norm_upper_ + upper;
  const double delta = proposal().delta;
  return std::isfinite(a) && std::isfinite(lo) && std::isfinite(hi) &&
         lower <= upper && a >= 0.0 && a < kHalfPi &&
         satisfies_lower_budget(lo + 2.0 * std::log(std::cos(a)), delta) &&
         hi <= std::log1p(delta);
}

bool ErrorController::accepts(const StageQuality& candidate) const {
  if (complete() || !valid_quality(candidate)) {
    return false;
  }
  if (proposal().exact && (candidate.moments.e != 0.0 || candidate.alpha != 0.0 ||
                           candidate.log_norm != 0.0 ||
                           (candidate.norm_interval && (candidate.log_norm_lower != 0.0 ||
                                                        candidate.log_norm_upper != 0.0)))) {
    return false;
  }
  switch (mode_) {
    case ControlMode::kExact:
      return true;
    case ControlMode::kRms:
      return candidate.relative_l2 <= rms_tolerance_;
    case ControlMode::kFidelityModel:
      return accepts_interval(candidate.alpha,
          candidate.norm_interval ? candidate.log_norm_lower : candidate.log_norm,
          candidate.norm_interval ? candidate.log_norm_upper : candidate.log_norm);
  }
  return false;
}

double ErrorController::model_scale(const StageQuality& candidate) const {
  if (!valid_quality(candidate)) {
    return 0.5;
  }
  if (normalize_proposals_) {
    // Forecast only directional response after norm compensation. This remains
    // a proposal heuristic; every actual candidate must pass its endpoint check.
    const double sine = std::sin(candidate.alpha);
    const double lower = candidate.norm_interval ? candidate.log_norm_lower : candidate.log_norm;
    const double upper = candidate.norm_interval ? candidate.log_norm_upper : candidate.log_norm;
    double lo = 0.0, hi = 1.0;
    for (unsigned i = 0; i < 48; ++i) {
      const double mid = (lo + hi) * 0.5;
      const double alpha = std::asin(std::clamp(mid * sine, 0.0, 1.0));
      if (accepts_interval(alpha, lower, upper)) lo = mid;
      else hi = mid;
    }
    return gentle_rejection_ ? std::clamp(0.9 * lo, 0.0625, 0.9)
                             : std::clamp(0.8 * lo, 0.0625, 0.5);
  }
  const double c = candidate.moments.e / candidate.moments.n;
  const double b = std::expm1(candidate.log_norm) - c;
  const double r = candidate.residual / candidate.moments.n;
  if (!std::isfinite(b) || !std::isfinite(c) || !std::isfinite(r)) {
    return 0.5;
  }
  const auto feasible = [&](double s) {
    const double norm_ratio = 1.0 + b * s + c * s * s;
    if (!(norm_ratio > 0.0) || !std::isfinite(norm_ratio)) {
      return false;
    }
    const double alpha = std::asin(std::sqrt(std::min(1.0, s * s * r / norm_ratio)));
    return accepts_increment(alpha, std::log(norm_ratio));
  };
  double lo = 0.0, hi = 1.0;
  for (unsigned i = 0; i < 32; ++i) {
    const double mid = (lo + hi) * 0.5;
    if (feasible(mid)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return gentle_rejection_ ? std::clamp(0.9 * lo, 0.0625, 0.9)
                           : std::clamp(0.8 * lo, 0.0625, 0.5);
}

void ErrorController::reject(const StageQuality& candidate) {
  const auto current = proposal();
  if (current.exact) {
    throw std::runtime_error("compqsim: exact fallback failed compression acceptance");
  }
  if (accepts(candidate)) {
    throw std::logic_error("compqsim: cannot reject an accepted compression candidate");
  }
  factor_ *= mode_ == ControlMode::kFidelityModel ? model_scale(candidate) : 0.5;
  ++attempt_;
}

bool ErrorController::reject_compensated(const StageQuality& corrected,
                                         double angle_roundoff) {
  if (mode_ != ControlMode::kFidelityModel || complete() ||
      !valid_quality(corrected) || !corrected.norm_interval ||
      !std::isfinite(angle_roundoff) || angle_roundoff < 0.0 ||
      !(corrected.alpha > angle_roundoff)) return false;
  const auto current = proposal();
  if (current.exact || accepts(corrected)) return false;
  const double sine = std::sin(corrected.alpha - angle_roundoff);
  const double lower = corrected.log_norm_lower, upper = corrected.log_norm_upper;
  // Even zero directional error cannot fix an exhausted norm interval. Do not
  // invent a tiny tolerance from such an unusable response.
  if (!(sine > 0.0) || !std::isfinite(sine) ||
      !accepts_interval(angle_roundoff, lower, upper)) return false;
  double lo = 0.0, hi = 1.0;
  for (unsigned i = 0; i < 48; ++i) {
    const double mid = lo + (hi - lo) * .5;
    const double angle = std::asin(std::clamp(mid * sine, 0.0, 1.0)) + angle_roundoff;
    if (accepts_interval(angle, lower, upper)) lo = mid;
    else hi = mid;
  }
  // A small interior step guards prediction/quantization mismatch without the
  // old mandatory halving. This parameter-response margin is distinct from q,
  // the cumulative angular usage ratio; neither changes the measured ledger.
  constexpr double retry_fraction = COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT / 100.0;
  // The terminal stage has no later allocation to protect. Try the
  // modeled boundary on its first retry, then use the usual backoff.
  const bool first_terminal_retry = completed_stages_ + 1 == stage_count_ && attempt_ == 0;
  const double scale = (first_terminal_retry ? 1.0 : retry_fraction) * lo;
  const double factor = current.factor * scale;
  const double tolerance = current.tau * factor;
  if (!(scale > 0.0 && scale < 1.0) || !(factor > 0.0 && factor < current.factor) ||
      !std::isfinite(factor) || !(tolerance >= std::numeric_limits<double>::min()) ||
      !std::isfinite(tolerance)) return false;
  factor_ = factor;
  ++attempt_;
  return true;
}

void ErrorController::require_exact_fallback() {
  if (complete()) throw std::logic_error("compqsim: no live stage for exact fallback");
  attempt_ = kLossyAttempts;
}

void ErrorController::set_trial_factor(double factor) {
  if (mode_ != ControlMode::kFidelityModel || complete()) {
    throw std::logic_error("compqsim: trial exploration requires a live H stage");
  }
  const auto current = proposal();
  if (current.exact) {
    throw std::logic_error("compqsim: cannot explore an exact compression proposal");
  }
  if (!(factor > 0.0) || !std::isfinite(factor) || !(current.tau * factor > 0.0)) {
    throw std::invalid_argument("compqsim: trial factor must produce a positive finite scale");
  }
  factor_ = factor;
}

double ErrorController::predict_compensated_factor(const StageQuality& corrected,
                                                    const TrialProposal& accepted,
                                                    double angle_roundoff, double response_scale) const {
  if (!(response_scale > 0.0) || !std::isfinite(response_scale)) return 0.0;
  if (mode_ != ControlMode::kFidelityModel || complete() || completed_stages_ == 0 ||
      attempt_ != 0 || accepted.stage != completed_stages_ - 1 || accepted.exact ||
      accepted.attempt >= kLossyAttempts || !(accepted.factor > 0.0) ||
      !std::isfinite(accepted.factor) || accepted.factor != factor_ ||
      !(accepted.tau > 0.0) || !std::isfinite(accepted.tau) ||
      !valid_quality(corrected) || !corrected.norm_interval ||
      !std::isfinite(angle_roundoff) || angle_roundoff < 0.0 ||
      !(corrected.alpha > angle_roundoff)) return 0.0;
  const auto next = proposal();
  if (next.exact || !(next.tau > 0.0) || !std::isfinite(next.tau)) return 0.0;
  const double sine = std::sin(corrected.alpha - angle_roundoff);
  if (!(sine > 0.0) || !std::isfinite(sine)) return 0.0;

  // Forecast directional response only. Preserve the committed norm history
  // and reserve this gain interval at every remaining stage; never turn a
  // compensated log_norm near zero into a fictitious c*(s*s-s) norm response.
  const double pad = std::max(std::abs(corrected.log_norm_lower),
                              std::abs(corrected.log_norm_upper));
  const auto remaining = stage_count_ - completed_stages_;
  const double log_cos = std::log(std::cos(budget_angle(used_angle_)));
  const double slack = used_log_norm_lower_ + 2.0 * log_cos - std::log1p(-next.delta);
  const double upper_slack = std::log1p(next.delta) - used_log_norm_upper_;
  if (!(slack > 0.0) || !std::isfinite(slack) || !(upper_slack > 0.0) ||
      pad > .8 * upper_slack ||
      used_log_norm_upper_ + double(remaining) * pad > std::log1p(loss_)) return 0.0;
  const double local_log_cos = log_cos + .5 * (pad - .8 * slack);
  const double terminal_log_cos = .5 *
      (std::log1p(-loss_) - used_log_norm_lower_ + double(remaining) * pad);
  if (!(local_log_cos <= 0.0) || !(terminal_log_cos <= 0.0)) return 0.0;
  const auto physical_cap = [&](double log_cos_limit) {
    const double cosine = std::nextafter(
        std::clamp(std::exp(log_cos_limit), 0.0, 1.0), 1.0);
    return angle_usage_ratio() * std::acos(cosine);
  };
  const double allowed = std::min(
      remaining_angle_share(mode_, physical_cap(local_log_cos), used_angle_, 1),
      remaining_angle_share(mode_, physical_cap(terminal_log_cos), used_angle_, remaining));
  // Gain multiplication roundoff does not decrease with a smaller ABS step.
  const double directional_allowance = allowed - angle_roundoff;
  if (!(directional_allowance > 0.0)) return 0.0;
  const long double prediction = static_cast<long double>(accepted.factor) *
      (std::sin(directional_allowance) / static_cast<long double>(sine)) / response_scale;
  if (!(prediction > 0.0L) || !std::isfinite(prediction) ||
      prediction > std::numeric_limits<double>::max()) return 0.0;
  const double factor = static_cast<double>(prediction);
  const double tolerance = next.tau * factor;
  return factor > 0.0 && std::isfinite(factor) &&
         tolerance >= std::numeric_limits<double>::min() && std::isfinite(tolerance)
      ? factor : 0.0;
}

double ErrorController::predict_next_factor(const StageQuality& quality,
                                            const TrialProposal& accepted,
                                            bool absolute, bool calibrated, double response_scale) const {
  if (!(response_scale > 0.0) || !std::isfinite(response_scale)) return factor_;
  // Forecast only immediately after an accepted lossy H stage. In particular,
  // a stale summary must not undo a real rejection or the exact reset to 1.5.
  if ((calibrated && !absolute) || mode_ != ControlMode::kFidelityModel ||
      complete() || completed_stages_ == 0 ||
      attempt_ != 0 || accepted.stage != completed_stages_ - 1 || accepted.exact ||
      accepted.attempt >= kLossyAttempts || !(accepted.factor > 0.0) ||
      !std::isfinite(accepted.factor) || accepted.factor != factor_ ||
      !(accepted.tau > 0.0) || !std::isfinite(accepted.tau) || !valid_quality(quality))
    return factor_;
  const auto next = proposal();
  if (next.exact || !(next.tau > 0.0) || !std::isfinite(next.tau)) return factor_;

  if (normalize_proposals_) {
    const double sine = std::sin(quality.alpha);
    if (!(sine > 0.0) || !std::isfinite(sine)) return factor_;
    // A measured rounded gain leaves a tiny residual interval. Reserve its
    // magnitude at every remaining stage instead of assuming exact norm one.
    const double pad = quality.norm_interval
        ? std::max(std::abs(quality.log_norm_lower), std::abs(quality.log_norm_upper))
        : std::abs(quality.log_norm);
    const auto remaining = stage_count_ - completed_stages_;
    const double log_cos = std::log(std::cos(budget_angle(used_angle_)));
    const double slack = used_log_norm_lower_ + 2.0 * log_cos - std::log1p(-next.delta);
    const double upper_slack = std::log1p(next.delta) - used_log_norm_upper_;
    if (!(slack > 0.0) || pad > .8 * upper_slack ||
        used_log_norm_upper_ + double(remaining) * pad > std::log1p(loss_)) return factor_;
    const double local_log_cos = log_cos + .5 * (pad - .8 * slack);
    const double terminal_log_cos = .5 *
        (std::log1p(-loss_) - used_log_norm_lower_ + double(remaining) * pad);
    if (!(local_log_cos <= 0.0) || !(terminal_log_cos <= 0.0)) return factor_;
    const auto physical_cap = [&](double log_cos_limit) {
      double cosine = std::clamp(std::exp(log_cos_limit), 0.0, 1.0);
#if COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT < 100
      // The limited-usage arm requires a strict lower bound. Approach the
      // angular endpoint from inside, rather than forecasting equality.
      cosine = std::nextafter(cosine, 1.0);
#endif
      return angle_usage_ratio() * std::acos(cosine);
    };
    const double local_cap = physical_cap(local_log_cos);
    const double terminal_cap = physical_cap(terminal_log_cos);
    const double allowed = std::min(
        remaining_angle_share(mode_, local_cap, used_angle_, 1),
        remaining_angle_share(mode_, terminal_cap, used_angle_, remaining));
    if (!(allowed > 0.0)) return factor_;
    const long double prediction = static_cast<long double>(accepted.factor) *
        (std::sin(allowed) / static_cast<long double>(sine)) / response_scale;
    if (!(prediction > 0.0L) || !std::isfinite(prediction) ||
        prediction > std::numeric_limits<double>::max()) return factor_;
    return static_cast<double>(prediction);
  }

  const double c = quality.moments.e / quality.moments.n;
  const double b = std::expm1(quality.log_norm) - c;
  const double r = quality.residual / quality.moments.n;
  // An exact Raw/zero fallback contains no useful information about how much a
  // larger quantization step would cost. Never grow solely from its zero error.
  if (!(c > 0.0) || !std::isfinite(c) || !std::isfinite(b) ||
      !(r >= 0.0) || !std::isfinite(r)) return factor_;

  const double log_cos = std::log(std::cos(budget_angle(used_angle_)));
  const double lower_slack = used_log_norm_lower_ + 2.0 * log_cos - std::log1p(-next.delta);
  const double upper_slack = std::log1p(next.delta) - used_log_norm_upper_;
  const double angle_share = remaining_angle_share(
      mode_, angle_cap_, used_angle_, stage_count_ - completed_stages_);
  if (!(lower_slack > 0.0) || !std::isfinite(lower_slack) ||
      !(upper_slack > 0.0) || !std::isfinite(upper_slack) ||
      !(angle_share > 0.0) || !std::isfinite(angle_share)) return factor_;

  constexpr double utilization = 0.8;
  const auto remaining = stage_count_ - completed_stages_;
  const double ordinary_cap = calibrated ? COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP : 2.0;
  const double max_scale = calibrated && remaining == 1 && completed_stages_ >= 2 &&
                          accepted.attempt == 0 ? 4.0 : ordinary_cap;
  const auto feasible = [&](double s) {
    // v(s)=u+s*(v-u) predicts a fixed error direction, not a native-codec
    // guarantee. log1p retains tiny signed norm changes in the model budget.
    const double norm_change = s * std::fma(c, s, b);
    const double norm_ratio = 1.0 + norm_change;
    if (!(norm_ratio > 0.0) || !std::isfinite(norm_ratio)) return false;
    const double orthogonal_fraction = s * s * r / norm_ratio;
    if (!(orthogonal_fraction >= 0.0) || orthogonal_fraction > 1.0) return false;
    const double alpha = std::asin(std::sqrt(orthogonal_fraction));
    const double next_angle = budget_angle(accumulated_angle(mode_, used_angle_, alpha));
    if ((!calibrated && alpha > angle_share) || !(next_angle < kHalfPi)) return false;
    const double log_norm = std::log1p(norm_change);
    const double lower_cost = -log_norm +
        2.0 * (log_cos - std::log(std::cos(next_angle)));
    if (!(std::isfinite(log_norm) && std::isfinite(lower_cost) &&
          log_norm <= utilization * upper_slack && lower_cost <= utilization * lower_slack))
      return false;
    if (!calibrated) return true;
    // Plan as if the remaining stages had this measured error scale. The lower
    // terminal certificate does not spend prospective positive norm drift as
    // credit against angular loss; negative drift must still be reserved. The
    // upper certificate separately budgets every predicted norm increment.
    // This is only a proposal forecast, never a replacement for real acceptance.
    const double terminal_angle = budget_angle(forecast_angle(mode_, used_angle_, alpha, remaining));
    const double norm_drift = double(remaining) * log_norm;
    if (!(terminal_angle < kHalfPi) || !std::isfinite(norm_drift)) return false;
    return satisfies_lower_budget(used_log_norm_lower_ + std::min(0.0, norm_drift) +
               2.0 * std::log(std::cos(terminal_angle)), loss_) &&
           used_log_norm_upper_ + norm_drift <= std::log1p(loss_);
  };

  double scale = max_scale;
#if defined(COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH) && COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH
  if (calibrated && absolute) {
    // The norm model gives a necessary finite upper bound for EVERY feasible
    // scale, including disconnected intervals. It is not a measured-codec bound.
    const long double log_cap = std::min(
        static_cast<long double>(utilization * upper_slack),
        (static_cast<long double>(std::log1p(loss_)) - used_log_norm_upper_) / remaining);
    const long double d = std::expm1(log_cap);
    const long double cc = c, bb = b;
    const long double root = std::sqrt(bb * bb + 4.0L * cc * d);
    const long double end = bb >= 0.0L ? 2.0L * d / (bb + root)
                                      : (root - bb) / (2.0L * cc);
    // No fixed fallback growth cap: an unrepresentable forecast retains the
    // current proposal instead of manufacturing a supposedly safe large step.
    if (!(end > 0.0L) || !std::isfinite(end) ||
        end > std::numeric_limits<double>::max() ||
        end * accepted.factor > std::numeric_limits<double>::max()) return factor_;
    const double limit = static_cast<double>(end);
    double left = 0.0, right = std::min(1.0, limit);
    double lo = 0.0, hi = 0.0;
    bool boundary_found = false;
    // Expand 1,2,4,... to the budget-derived endpoint. Keep the local feasible
    // region reached from zero: a distant re-entry can represent a modeled
    // global-phase flip, not credible codec extrapolation. Sampling can miss a
    // narrow hole, so this is neither a global optimum nor a codec guarantee.
    while (right > left) {
      for (unsigned i = 1; i <= 64; ++i) {
        const double candidate = left + (right - left) * (double(i) / 64.0);
        if (feasible(candidate)) {
          lo = candidate;
        } else {
          hi = candidate;
          boundary_found = true;
          break;
        }
      }
      if (boundary_found || right == limit) break;
      left = right;
      right = right >= limit / 2.0 ? limit : right * 2.0;
    }
    for (unsigned i = 0; i < 48 && boundary_found && hi > lo; ++i) {
      const double mid = lo + (hi - lo) * 0.5;
      if (feasible(mid)) lo = mid;
      else hi = mid;
    }
    scale = lo;
  } else
#endif
  if (!feasible(scale)) {
    // Signed norm changes can make the model nonmonotone. Look from the growth
    // cap downward before refining a feasible/infeasible local bracket; do not
    // assume the entire interval has a single acceptance boundary. This bounded
    // CPU solve may conservatively miss a narrow disconnected feasible region.
    constexpr unsigned intervals = 64;
    double lo = 0.0, hi = max_scale;
    for (unsigned i = intervals; i > 0; --i) {
      const double candidate = max_scale * double(i - 1) / double(intervals);
      if (feasible(candidate)) {
        lo = candidate;
        break;
      }
      hi = candidate;
    }
    for (unsigned i = 0; i < 48; ++i) {
      const double mid = lo + (hi - lo) * 0.5;
      if (feasible(mid)) lo = mid;
      else hi = mid;
    }
    scale = lo;
  }
  if (!(scale > 0.0)) return factor_;

  // The model scale is an actual error-scale ratio. RMS already changes its
  // base tolerance through tau, so cancel that change instead of counting it
  // a second time. Wider intermediates avoid avoidable product/ratio overflow.
  long double prediction = static_cast<long double>(accepted.factor) * scale / response_scale;
  if (!absolute)
    prediction *= static_cast<long double>(accepted.tau) / next.tau;
  if (!(prediction > 0.0L) || !std::isfinite(prediction) ||
      prediction > std::numeric_limits<double>::max()) return factor_;
  const double factor = static_cast<double>(prediction);
  const double tolerance = next.tau * factor;
  if (!(factor > 0.0) || !std::isfinite(factor) ||
      !(tolerance > 0.0) || !std::isfinite(tolerance)) return factor_;
  return factor;
}

void ErrorController::commit(const StageQuality& candidate) {
  if (!accepts(candidate)) {
    throw std::invalid_argument("compqsim: cannot commit a rejected compression candidate");
  }
  const bool exact = proposal().exact;
  used_angle_ = accumulated_angle(mode_, used_angle_, candidate.alpha);
  used_log_norm_ += candidate.log_norm;
  used_log_norm_lower_ += candidate.norm_interval ? candidate.log_norm_lower : candidate.log_norm;
  used_log_norm_upper_ += candidate.norm_interval ? candidate.log_norm_upper : candidate.log_norm;
  ++completed_stages_;
  attempt_ = 0;
  if (mode_ == ControlMode::kRms) {
    factor_ = 1.0;
  } else if (exact) {
    factor_ = 1.5;
  }
}

}  // namespace compqsim::compression
