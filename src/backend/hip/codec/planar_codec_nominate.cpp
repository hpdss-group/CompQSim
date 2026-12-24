// PlanarCodec 纯主机侧速率提名数值实现。
#include "backend/hip/codec/planar_codec_nominate.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "compression/quality/moments.hpp"

#include <algorithm>
#include <cmath>

namespace compqsim::backend::hip {

NominationTerms compute_nomination_terms(
    const PlanarWindowBudget& window_budget, long double energy,
    long double support, long double count,
    long double& unified_window_budget) {
  long double mass = energy;
  if (window_budget.stage_amplitudes && window_budget.stage_energy > 0.) {
    mass = window_budget.stage_energy * count /
           (2.L * window_budget.stage_amplitudes);
  }
  const auto charge_direction = window_budget.affine_slope > 0.L
      ? window_budget.affine_direction : window_budget.direction;
  unified_window_budget = compression::unified_window::allowance(
      charge_direction, energy, window_budget.credit);
  const double target = std::min(std::nextafter(1., 0.),
      double(window_budget.direction * mass / energy));
  const auto density = target * energy / support;
  const auto slope = window_budget.affine_slope > 0.L
      ? window_budget.affine_slope : window_budget.direction;
  const auto ceiling = (unified_window_budget + slope *
      (window_budget.norm_lo - 1.) * energy) / support;
  return {target, density,
          double(std::sqrt(std::max(0.L,
              std::min(density * window_budget.norm_lo, ceiling))))};
}

RateNomination compute_single_scan_nomination(
    const PlanarWindowBudget& window_budget, std::size_t n, long double energy,
    long double support, bool invalid_flag,
    long double& unified_window_budget, float& credit_safe_half) {
  if (invalid_flag) return {};
  if (!(energy > 0. && support > 0.)) return {};
  const auto terms = compute_nomination_terms(window_budget, energy, support, 2.L * n,
                                              unified_window_budget);
  const double target = terms.target;
  normalize_bound(terms.credit_safe_request, credit_safe_half);
  const long double nominal_cap = target * energy * window_budget.norm_lo;
  const long double error_cap = std::min(nominal_cap, unified_window_budget);
  const long double second_moment = compression::dither_second_moment(support);
  float half = 0.f, safe = 0.f;
  normalize_bound(double(std::sqrt(nominal_cap / support)), safe);
  if (!(error_cap > 0.L) ||
      !normalize_bound(double(std::sqrt(error_cap / second_moment)), half))
    return {};
  return {half, safe};
}

}  // namespace compqsim::backend::hip
