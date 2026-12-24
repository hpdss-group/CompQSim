#pragma once
// PlanarCodec 纯主机侧速率提名数值计算(零 HIP 依赖)。
#include <cstddef>

#include "backend/hip/codec/planar_bound.hpp"
#include "compression/quality/pitch_nomination.hpp"

namespace compqsim::backend::hip {

struct PlanarWindowBudget;

struct RateNomination {
  float half=0.f;
  float safe=0.f;
};
struct NominationTerms {
  double target = 0.;
  long double density = 0.L;
  double credit_safe_request = 0.;
};

NominationTerms compute_nomination_terms(
    const PlanarWindowBudget& window_budget, long double energy,
    long double support, long double count,
    long double& unified_window_budget);

RateNomination compute_single_scan_nomination(
    const PlanarWindowBudget& window_budget, std::size_t n, long double energy,
    long double support, bool invalid_flag,
    long double& unified_window_budget, float& credit_safe_half);

}  // namespace compqsim::backend::hip
