#pragma once

#include <compqsim/options.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>

namespace compqsim::compression {

inline constexpr double kCompensatedRetryRatio = .90;

inline bool triangle_comparison_requested() {
  const auto* mode = std::getenv("COMPQSIM_COMPARE_TRIANGLE");
  return mode && mode[0]=='1' && mode[1]=='\0';
}

// Shared by the controller and runtime terminal-gain/response forecasts. RSS
// is an empirical correlation model, not a deterministic fidelity certificate.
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

inline double forecast_angle(FidelityStrategy strategy, double used, double increment,
                             std::size_t remaining) {
  if (strategy == FidelityStrategy::kRss)
    return std::hypot(used, std::sqrt(static_cast<double>(remaining)) * increment);
  return used + static_cast<double>(remaining) * increment;
}

}  // namespace compqsim::compression
