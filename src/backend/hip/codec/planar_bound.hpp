#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace compqsim::backend::hip {

enum class RateMassMode { kEnergy, kActive, kSlots };

inline RateMassMode rate_mass_mode() {
  static const auto mode = [] {
    const auto* value = std::getenv("COMPQSIM_PFPL_ABS_RATE_MASS");
    if (value && std::strcmp(value, "active") == 0) return RateMassMode::kActive;
    if (value && std::strcmp(value, "slots") == 0) return RateMassMode::kSlots;
    return RateMassMode::kEnergy;
  }();
  return mode;
}

inline bool normalize_bound(double requested, float& bound) {
  if (!(requested > 0.0) || !std::isfinite(requested) ||
      requested > double(std::numeric_limits<float>::max())) return false;
  float eb = static_cast<float>(requested);
  if (double(eb) > requested) eb = std::nextafter(eb, 0.0f);
  if (eb < std::numeric_limits<float>::min() || !std::isfinite(2.0f * eb) ||
      !std::isfinite(0.5f / eb)) return false;
  bound = eb;
  return true;
}

}
