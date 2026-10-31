#pragma once

#include "compression/norm_gain.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace compqsim::compression {

struct CompensatedResponse {
  NormGainQuality gain;
  StageQuality quality;
  double energy = 0.0;
  bool valid = false;
};

// Reuse the measured raw moments. The fixed multiplication allowance is kept
// in acceptance, but must not be fitted as an ABS-dependent response.
inline CompensatedResponse make_compensated_response(const StageQuality& raw,
                                                      std::uint64_t amplitudes) {
  CompensatedResponse out;
  out.gain = make_norm_gain_quality(raw, amplitudes);
  if (!out.gain.valid) return out;
  out.quality = out.gain.nominal;
  out.quality.alpha = std::min(std::acos(0.0),
      out.quality.alpha + out.gain.alpha_roundoff);
  out.quality.norm_interval = true;
  out.quality.log_norm_lower = out.gain.log_norm_lower;
  out.quality.log_norm_upper = out.gain.log_norm_upper;
  const double sine = std::sin(std::max(0.0,
      out.quality.alpha - out.gain.alpha_roundoff));
  out.energy = sine * sine;
  out.valid = true;
  return out;
}

inline double supported_absolute_response_factor(double factor, double tau,
                                                   double base_absolute_bound) {
  const double relative = tau * factor;
  const double epsilon = base_absolute_bound * (factor / 1.5);
  return factor > 0.0 && std::isfinite(factor) && relative > 0.0 &&
      std::isfinite(relative) && std::isfinite(epsilon) &&
      epsilon >= std::numeric_limits<float>::min() &&
      epsilon <= double(std::numeric_limits<float>::max()) / 2.0 ? factor : 0.0;
}

struct ResponseFactorSelection {
  double factor = 0.0;
  bool compensated = false;
};

inline ResponseFactorSelection select_response_factor(double raw, double compensated,
                                                       double fallback) {
  const bool raw_valid = raw > 0.0 && std::isfinite(raw);
  const bool compensated_valid = compensated > 0.0 && std::isfinite(compensated);
  // A few FP32 ulps of extra ABS are not worth an additional scaling pass.
  constexpr double close_fraction = 1e-6;
  if (compensated_valid && (!raw_valid ||
      (compensated > raw && (compensated - raw) / compensated > close_fraction)))
    return {compensated, true};
  return {raw_valid ? raw : fallback, false};
}

// Research selection only; the measured quality and the controller ledger are
// unchanged. The default three-argument API above retains the frozen policy.
enum class ResponseSelectionPolicy { kLargestBound, kNormBottleneckOnly };

inline ResponseFactorSelection select_response_factor(double raw, double compensated,
                                                       double accepted,
                                                       ResponseSelectionPolicy policy) {
  const auto largest = select_response_factor(raw, compensated, accepted);
  if (policy == ResponseSelectionPolicy::kLargestBound || !largest.compensated)
    return largest;
  const bool raw_valid = raw > 0.0 && std::isfinite(raw);
  const bool accepted_valid = accepted > 0.0 && std::isfinite(accepted);
  // A growing raw proposal has not demonstrated a norm bottleneck. Preserve
  // that trajectory instead of forcing compensation merely for a larger ABS.
  // An unavailable raw forecast may still use a valid compensated proposal.
  if (raw_valid && (!accepted_valid || raw >= accepted)) return {raw, false};
  return largest;
}

}  // namespace compqsim::compression
