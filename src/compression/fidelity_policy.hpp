#pragma once

#include <compqsim/options.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace compqsim::compression {

inline bool shadow_debit_enabled() {
  static const bool enabled = [] {
    const auto* flag = std::getenv("COMPQSIM_SHADOW_DEBIT");
    return flag && flag[0] == '1' && flag[1] == '\0';
  }();
  return enabled;
}

// The RSS recurrence uses the cross-stage error-direction model.
inline double accumulated_angle(FidelityStrategy strategy, double used, double increment) {
  return strategy == FidelityStrategy::kRss ? std::hypot(used, increment) : used + increment;
}

inline double remaining_angle_share(FidelityStrategy strategy, double cap, double used,
                                    std::size_t remaining) {
  if (strategy == FidelityStrategy::kRss)
    return std::sqrt(std::max(0.0, (cap - used) * (cap + used)) /
                     static_cast<double>(remaining));
  return std::max(0.0, cap - used) / static_cast<double>(remaining);
}

}  // namespace compqsim::compression
