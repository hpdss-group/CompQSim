#include "compression/error_control.hpp"
#include "compression/fidelity_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace compqsim::compression {
namespace {

constexpr double kHalfPi = 1.57079632679489661923;
constexpr double kMargin = 0.99;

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


}  // namespace

double corrected_residual(const BlockQuality& block,
                          std::complex<double> global_projection,
                          const NumericBound& bound) {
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
    const double roundoff = double(bound.residual_pad) *
                            (block.residual + spread + std::abs(cross));
    return result >= -roundoff ? 0.0 : invalid;
  }
  return result;
}

StageQuality finish_quality(const QualityMoments& global_moments,
                            double global_residual,
                            const NumericBound& bound) {
  StageQuality q;
  q.moments = global_moments;
  q.residual = global_residual;
  if (!valid_moments(q.moments) || !(q.moments.n > 0.0) ||
      !(q.moments.o > 0.0) || !std::isfinite(q.residual) || q.residual < 0.0) {
    return q;
  }
  // Cauchy-Schwarz consistency of the signed inner product within its pad.
  const long double d_sq = static_cast<long double>(q.moments.d_re) * q.moments.d_re +
                           static_cast<long double>(q.moments.d_im) * q.moments.d_im;
  const long double no = static_cast<long double>(q.moments.n) * q.moments.o;
  if (d_sq > no * (1.0L + bound.signed_pad) * (1.0L + bound.signed_pad)) {
    return q;
  }
  const double residual_fraction = q.residual / q.moments.o;
  if (residual_fraction > 1.0 + double(bound.residual_pad)) {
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

ErrorController::ErrorController(double fidelity_error_budget,
                                 std::size_t stage_count,
                                 FidelityStrategy strategy)
    : strategy_(strategy),
      loss_(kMargin * (1.0 - (1.0 - fidelity_error_budget))), angle_cap_(0.0),
      stage_count_(stage_count) {
  if ((strategy != FidelityStrategy::kTriangle && strategy != FidelityStrategy::kRss) ||
      !std::isfinite(fidelity_error_budget) || fidelity_error_budget < 0.0 ||
      fidelity_error_budget >= 1.0) {
    throw std::invalid_argument("compqsim: invalid compression error controller options");
  }
  angle_cap_ = std::acos(std::sqrt((1.0 - loss_) / (1.0 + loss_)));
}

bool ErrorController::satisfies_lower_budget(double lower_log_overlap, double delta) const {
  // A zero budget must still accept an exact round trip (target H == 1).
  if (delta > 0.0)
    return lower_log_overlap > std::log1p(-delta);
  return lower_log_overlap >= std::log1p(-delta);
}

double ErrorController::stage_loss_limit() const noexcept {
  return loss_ * (static_cast<double>(completed_stages_ + 1) /
                  static_cast<double>(stage_count_));
}

TrialProposal ErrorController::proposal() const {
  if (complete()) {
    throw std::logic_error("compqsim: no compression stage remains");
  }
  TrialProposal out;
  out.stage = completed_stages_;
  out.delta = stage_loss_limit();
  out.tau = std::sin(remaining_angle_share(strategy_, angle_cap_, used_angle_,
                                           stage_count_ - completed_stages_));
  out.exact = !(out.tau > 0.0);
  return out;
}

bool ErrorController::accepts_interval(double alpha, double lower, double upper) const {
  if (complete()) return false;
  const double a = accumulated_angle(strategy_, used_angle_, alpha);
  const double lo = used_log_norm_lower_ + lower;
  const double hi = used_log_norm_upper_ + upper;
  const double delta = stage_loss_limit();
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
  return accepts_interval(candidate.alpha,
      candidate.norm_interval ? candidate.log_norm_lower : candidate.log_norm,
      candidate.norm_interval ? candidate.log_norm_upper : candidate.log_norm);
}

void ErrorController::commit(const StageQuality& candidate) {
  if (!accepts(candidate)) {
    throw std::invalid_argument("compqsim: cannot commit a rejected compression candidate");
  }
  used_angle_ = accumulated_angle(strategy_, used_angle_, candidate.alpha);
  used_log_norm_lower_ += candidate.norm_interval ? candidate.log_norm_lower : candidate.log_norm;
  used_log_norm_upper_ += candidate.norm_interval ? candidate.log_norm_upper : candidate.log_norm;
  ++completed_stages_;
}

}  // namespace compqsim::compression
