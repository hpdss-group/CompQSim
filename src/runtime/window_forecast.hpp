#pragma once

#include <vector>

#include "runtime/placement_search.hpp"

namespace compqsim::schedule_cost {

// Durations in the same streaming-pass units as the native model.
double window_time(const std::vector<WindowWork>& windows, bool dual);

// Refine a bounded set of finalists. Only non-owner coordinates may
// change here. No forecast ever marks a runtime input as zero.
double refine_windows(ExecutionPlan& plan, const std::vector<PlacementLoad>& loads,
                      const NativePlanLimits& limits, const Cost& aggregate);

}  // namespace compqsim::schedule_cost
