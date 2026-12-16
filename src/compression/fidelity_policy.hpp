#pragma once

#include <compqsim/options.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace compqsim::compression {

// 阶段损失安全边际(错误控制器与阶段评估共用,不得各自硬编码)。
inline constexpr double kMargin = 0.99;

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
