#pragma once

#include "compression/error_control.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace compqsim::compression {

// Analytic terminal-only quality for the actual rounded float gain. `nominal`
// describes exact multiplication by that gain, not another measured round trip.
// The bounds additionally cover FP32 multiplication, including input/output
// subnormal flushing. They inherit the accuracy of the supplied quality sums.
struct NormGainQuality {
  bool valid = false;
  float gain = 1.0f;
  StageQuality nominal;
  double alpha_roundoff = 0.0;
  double log_norm_lower = 0.0;
  double log_norm_upper = 0.0;
  double relative_l2_upper = 0.0;
};

// Evaluate this packet with the actual represented gain. This shares the frozen
// arithmetic and guards with the original norm-restoring two-argument API;
// choosing the gain is a separate proposal policy, never a measured state scan.
inline NormGainQuality make_norm_gain_quality_for_gain(const StageQuality& raw,
                                                        std::uint64_t amplitudes,
                                                        float actual_gain) {
  NormGainQuality out;
  const auto& m = raw.moments;
  if (!raw.valid || amplitudes == 0 || m.nonfinite != 0 ||
      !(m.n > 0.0) || !std::isfinite(m.n) ||
      !(m.o > 0.0) || !std::isfinite(m.o) ||
      !(m.e >= 0.0) || !std::isfinite(m.e) ||
      !std::isfinite(m.d_re) || !std::isfinite(m.d_im) ||
      !(raw.residual >= 0.0) || !std::isfinite(raw.residual) ||
      raw.residual > m.o * (1.0 + 64.0 * std::numeric_limits<double>::epsilon()) ||
      !(raw.alpha >= 0.0) || !(raw.alpha <= std::acos(0.0)) ||
      !std::isfinite(raw.log_norm) ||
      !(raw.relative_l2 >= 0.0) || !std::isfinite(raw.relative_l2)) return out;

  const long double n = m.n, o = m.o;
  out.gain = actual_gain;
  if (!std::isfinite(out.gain) || out.gain < std::numeric_limits<float>::min()) return out;

  out.nominal = raw;
  if (out.gain == 1.0f) {
    // The consumer must skip multiplication for identity gains. This also
    // preserves subnormal values when hardware would flush a multiply by one.
    out.log_norm_lower = out.log_norm_upper = raw.log_norm;
    out.relative_l2_upper = raw.relative_l2;
    out.valid = true;
    return out;
  }

  const long double g = out.gain;
  const long double scaled_norm = g * std::sqrt(o);
  if (!(scaled_norm > 0.0L) || !std::isfinite(scaled_norm) ||
      scaled_norm > std::numeric_limits<float>::max()) return out;

  // For each real component: relative rounding plus possible flushing of a
  // subnormal input (g*min_normal) or output (min_normal). Normal positive g
  // avoids flushing the gain itself. No additional state scan is required.
  const long double rho_wide = 0x1p-24L +
      std::sqrt(2.0L * amplitudes) * (g + 1.0L) *
          std::numeric_limits<float>::min() / scaled_norm;
  if (!(rho_wide >= 0.0L) || !std::isfinite(rho_wide) || rho_wide >= 0.5L) return out;
  const double rho = std::nextafter(static_cast<double>(rho_wide),
                                   std::numeric_limits<double>::infinity());
  if (!(rho < 0.5)) return out;

  const long double term1 = g * m.e;
  const long double term2 = (g - 1.0L) * std::fma(g, o, -n);
  long double scaled_error = term1 + term2;
  // The independent FP64 sums can disagree slightly after cancellation of a
  // pure radial error. Clamp only that numerical scale, not a physical error.
  const long double error_roundoff = 64.0L * std::numeric_limits<double>::epsilon() *
      (std::abs(term1) + std::abs(term2));
  if (scaled_error < 0.0L) {
    if (scaled_error < -error_roundoff) return out;
    scaled_error = 0.0L;
  }
  out.nominal.moments.o = static_cast<double>(g * g * o);
  out.nominal.moments.d_re = static_cast<double>(g * m.d_re);
  out.nominal.moments.d_im = static_cast<double>(g * m.d_im);
  out.nominal.moments.e = static_cast<double>(scaled_error);
  out.nominal.residual = static_cast<double>(g * g * raw.residual);
  out.nominal.relative_l2 = static_cast<double>(std::sqrt(scaled_error / n));
  // Preserve the actually rounded gain: its residual norm change need not be
  // zero. Positive global scaling preserves the ideal projective angle.
  const long double log_gain = std::log(g);
  const long double center = static_cast<long double>(raw.log_norm) + 2.0L * log_gain;
  out.nominal.log_norm = static_cast<double>(center);
  out.alpha_roundoff = std::nextafter(std::asin(rho),
                                      std::numeric_limits<double>::infinity());
  const long double arithmetic_pad = 16.0L * std::numeric_limits<double>::epsilon() *
      (1.0L + std::abs(raw.log_norm) + 2.0L * std::abs(log_gain));
  out.log_norm_lower = std::nextafter(static_cast<double>(
      center + 2.0L * std::log1p(-static_cast<long double>(rho)) - arithmetic_pad),
      -std::numeric_limits<double>::infinity());
  out.log_norm_upper = std::nextafter(static_cast<double>(
      center + 2.0L * std::log1p(static_cast<long double>(rho)) + arithmetic_pad),
      std::numeric_limits<double>::infinity());
  out.relative_l2_upper = std::nextafter(static_cast<double>(
      (std::sqrt(scaled_error + error_roundoff) + rho * scaled_norm) / std::sqrt(n)),
      std::numeric_limits<double>::infinity());
  out.valid = std::isfinite(out.nominal.moments.o) &&
      std::isfinite(out.nominal.moments.d_re) && std::isfinite(out.nominal.moments.d_im) &&
      std::isfinite(out.nominal.moments.e) && std::isfinite(out.nominal.residual) &&
      std::isfinite(out.nominal.relative_l2) && std::isfinite(out.nominal.log_norm) &&
      std::isfinite(out.alpha_roundoff) && std::isfinite(out.log_norm_lower) &&
      std::isfinite(out.log_norm_upper) && std::isfinite(out.relative_l2_upper);
  return out;
}

// Preserve the original two-argument gain selection and all its guards.
inline NormGainQuality make_norm_gain_quality(const StageQuality& raw,
                                               std::uint64_t amplitudes) {
  NormGainQuality out;
  const auto& m = raw.moments;
  if (!raw.valid || amplitudes == 0 || m.nonfinite != 0 ||
      !(m.n > 0.0) || !std::isfinite(m.n) ||
      !(m.o > 0.0) || !std::isfinite(m.o) ||
      !(m.e >= 0.0) || !std::isfinite(m.e) ||
      !std::isfinite(m.d_re) || !std::isfinite(m.d_im) ||
      !(raw.residual >= 0.0) || !std::isfinite(raw.residual) ||
      raw.residual > m.o * (1.0 + 64.0 * std::numeric_limits<double>::epsilon()) ||
      !(raw.alpha >= 0.0) || !(raw.alpha <= std::acos(0.0)) ||
      !std::isfinite(raw.log_norm) ||
      !(raw.relative_l2 >= 0.0) || !std::isfinite(raw.relative_l2)) return out;

  const long double n = m.n, o = m.o;
  const long double requested = std::sqrt(n / o);
  if (!(requested >= std::numeric_limits<float>::min()) ||
      requested > std::numeric_limits<float>::max()) return out;
  return make_norm_gain_quality_for_gain(raw, amplitudes, static_cast<float>(requested));
}

}  // namespace compqsim::compression
