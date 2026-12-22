#include <catch2/catch_test_macros.hpp>
#include <cmath>

#include "runtime/window_forecast.hpp"

namespace {
using namespace compqsim;
using namespace compqsim::schedule_cost;

TEST_CASE("empty, single-window and exchange-only costs", "[planner][windows]") {
  std::vector<WindowWork> empty;
  REQUIRE(window_time(empty, false) == 0);
  REQUIRE(window_time(empty, true) == 0);
  std::vector<WindowWork> one{{1, 2, 3, 4}};
  REQUIRE(window_time(one, false) == 10);
  REQUIRE(window_time(one, true) == 10);
  std::vector<WindowWork> exchange_only{{3, 0, 0, 0}, {4, 0, 0, 0}, {5, 0, 0, 0}};
  REQUIRE(window_time(exchange_only, false) == 12);
  REQUIRE(window_time(exchange_only, true) == 12);
  std::vector<WindowWork> fast_next{{0, 0, 2, 0}, {9, 0, 2, 0}};
  std::vector<WindowWork> slow_next{{0, 0, 2, 0}, {18, 0, 2, 0}};
  double fast_single = window_time(fast_next, false);
  double slow_single = window_time(slow_next, false);
  double fast_dual = window_time(fast_next, true);
  double slow_dual = window_time(slow_next, true);
  REQUIRE(fast_single >= 0);
  REQUIRE(std::isfinite(fast_single));
  REQUIRE(fast_dual >= 0);
  REQUIRE(std::isfinite(fast_dual));
  REQUIRE(slow_single >= 0);
  REQUIRE(std::isfinite(slow_single));
  REQUIRE(slow_dual >= 0);
  REQUIRE(std::isfinite(slow_dual));
  REQUIRE(fast_single < slow_single);
  REQUIRE(fast_dual < slow_dual);
}
TEST_CASE("dual overlap and gate monotonicity", "[planner][windows]") {
  std::vector<WindowWork> group{
      {0, 3, 10, 3}, {0, 3, 10, 3}, {0, 3, 10, 3}, {0, 3, 10, 3}, {0, 3, 10, 3}};
  double single = window_time(group, false);
  double dual = window_time(group, true);
  REQUIRE(single >= 0);
  REQUIRE(std::isfinite(single));
  REQUIRE(dual >= 0);
  REQUIRE(std::isfinite(dual));
  REQUIRE(dual < single);
  REQUIRE(dual >= 50);
  std::vector<WindowWork> larger_gate = group;
  larger_gate[2].gate += 5;
  double single_larger = window_time(larger_gate, false);
  double dual_larger = window_time(larger_gate, true);
  REQUIRE(single_larger >= single);
  REQUIRE(std::isfinite(single_larger));
  REQUIRE(dual_larger >= dual);
  REQUIRE(std::isfinite(dual_larger));
}

TEST_CASE("sparse ordering changes only visit positions, never owners or dynamic groups",
          "[planner][windows]") {
  ExecutionPlan p{{}, StateLayout(7, 2), {}, {}, {}};
  p.stages.resize(2);
  p.stages[0].inner = {3};
  p.stages[1].inner = {2};
  p.stage_decisions.resize(2);
  const auto initial = ordinary_stage_schedule(16, 2, ExecutorPolicy::kRoundRobin);
  for (auto& d : p.stage_decisions)
    d.schedule = initial;
  std::vector<PlacementLoad> loads(2);
  auto& l = loads.back();
  l.active_groups = 4;
  l.workspace_priced = true;
  l.work = {0., 3., 10., 3.};
  // Outer axes are 3,4,5,6. Only axes 3 and 6 vary, so both ranks
  // receive two active groups, originally separated by three empty ones.
  l.image.rows[3] = 1;
  l.image.rows[6] = 2;
  NativePlanLimits limits{1ull << 30, 32};
  Cost c;
  c.workspace = WorkspaceMode::kPipeline;
  c.pipeline_amortized = true;
  c.work = 50.;
  l.aggregate = {32., 32.};
  for (auto& d : p.stage_decisions) {
    d.trial_active = true;
    CHECK(refine_windows(p, loads, limits, c) == price(c));
    CHECK(p.stage_decisions.back().schedule.placement_bit_count == 0);
    d.trial_active = false;
  }
  l.workspace_priced = false;
  CHECK(refine_windows(p, loads, limits, c) == price(c));
  l.workspace_priced = true;
  CHECK(refine_windows(p, loads, limits, c) < price(c));
  const auto& selected = p.stage_decisions.back().schedule;
  CHECK(selected.group_at(2) == 8);
  for (unsigned g = 0; g < 16; ++g) {
    CHECK(initial.executor(g) == selected.executor(g));
    CHECK(selected.group_at(selected.visit_index(g)) == g);
  }
}

}  // namespace
