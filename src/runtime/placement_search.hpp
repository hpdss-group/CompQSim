#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "runtime/schedule_cost.hpp"

namespace compqsim::schedule_cost {

struct WindowWork {
  double exchange = 0., decode = 0., gate = 0., encode = 0.;
};

// Terms shared by all placements of one fixed stage. Only input traffic
// and the number of groups on the busiest rank depend on the assignment.
struct PlacementLoad {
  SupportImage image;
  double active_groups = 0.;
  double group_work = 0.;
  double input_units = 0.;
  // Detail for scoring a fixed placement; packet quantities use 16 MiB units.
  WindowWork work;
  std::array<double, 2> payload{}, aggregate{};
  double headers = 0.;
  bool workspace_priced = false;
};

// Rank bits (MSB first), including cyclic ownership for a flat schedule.
std::vector<std::uint64_t> owner_bits(const ExecutionPlan& plan, std::size_t i,
                                      const StageSchedule& schedule);

double busiest_rank(const StageSchedule& schedule, const PlacementLoad& load,
                    const std::vector<std::uint64_t>& bits);

// Empty means retain the current assignment. Callers re-price the entire
// candidate, including scratch, spill, alias trials and pipeline admission.
std::vector<StageSchedule> placement_path(const ExecutionPlan& plan,
                                          const std::vector<PlacementLoad>& loads,
                                          const NativePlanLimits& limits);

}  // namespace compqsim::schedule_cost
