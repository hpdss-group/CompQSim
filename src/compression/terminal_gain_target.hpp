#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace compqsim::compression {

struct TerminalGainTarget {
  bool available = false;
  float gain = 1.0f;
  double predicted_min_H_before = 0.0;
  double predicted_min_H_after = 0.0;
};

// Proposal only: [lower,upper] is the caller's existing model for raw overlap
// squared under old_gain. For a positive scale k, its worst modeled raw H is
// min(k^2*lower,2-k^2*upper), maximized at k^2=2/(lower+upper).
// Quantize the proposed TOTAL gain to float before reporting the prediction.
// Recompute quality for that actual gain and re-run acceptance before using it.
// This neither makes RSS a certificate nor changes normalized fidelity.
inline TerminalGainTarget terminal_gain_target(float old_gain,
                                                double overlap_lower,
                                                double overlap_upper) noexcept {
  TerminalGainTarget out;
  if (!(old_gain >= std::numeric_limits<float>::min()) || !std::isfinite(old_gain) ||
      !(overlap_lower >= 0.0) || !std::isfinite(overlap_lower) ||
      !std::isfinite(overlap_upper) || overlap_lower > overlap_upper ||
      !(overlap_upper > 0.0)) return out;
  const long double lower=overlap_lower,upper=overlap_upper;
  const long double sum=lower+upper;
  if (!(sum > 0.0L) || !std::isfinite(sum)) return out;
  const long double requested=static_cast<long double>(old_gain)*std::sqrt(2.0L/sum);
  if (!(requested >= std::numeric_limits<float>::min()) ||
      !std::isfinite(requested) || requested > std::numeric_limits<float>::max()) return out;
  const float gain=static_cast<float>(requested);
  if (!(gain >= std::numeric_limits<float>::min()) || !std::isfinite(gain)) return out;
  const long double ratio=static_cast<long double>(gain)/old_gain;
  const long double scale_squared=ratio*ratio;
  const long double before=std::min(lower,2.0L-upper);
  const long double after=std::min(scale_squared*lower,2.0L-scale_squared*upper);
  out.gain=gain;
  out.predicted_min_H_before=static_cast<double>(before);
  out.predicted_min_H_after=static_cast<double>(after);
  // Both represented gains are normal float: their squared ratio is always
  // positive and finite in double. Only the modeled H endpoints need guards.
  out.available=std::isfinite(out.predicted_min_H_before) && std::isfinite(out.predicted_min_H_after);
  return out;
}

}  // namespace compqsim::compression
