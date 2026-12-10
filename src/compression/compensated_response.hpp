#pragma once

#include "compression/norm_gain.hpp"

#include <algorithm>
#include <cmath>

namespace compqsim::compression {

struct CompensatedResponse {
  NormGainQuality gain;
  StageQuality quality;
  bool valid = false;
};

inline StageQuality compensated_quality(const NormGainQuality& gain) {
  auto quality = gain.nominal;
  quality.alpha = std::min(std::acos(0.0), quality.alpha + gain.alpha_roundoff);
  quality.norm_interval = true;
  quality.log_norm_lower = gain.log_norm_lower;
  quality.log_norm_upper = gain.log_norm_upper;
  return quality;
}

}  // namespace compqsim::compression
