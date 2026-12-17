// window_contracts lives in compqsim_dist; only MPI builds link it.
#if defined(COMPQSIM_TESTS_HAS_MPI)
// 候选窗口只读请求计划契约:远程/本地分类、全局集合一致、缩窗重算、
// 预取阻断口径与共享上界计价。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <set>
#include <vector>

#include "communication/wire_format.hpp"
#include "core/layout.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_contracts.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/window_scheduler.hpp"

namespace {
using namespace compqsim;

CrossCardAliasPlan make_cross(const StageDistribution& dist, std::uint64_t bpg) {
  CrossCardAliasPlan cross;
  cross.active = true;
  cross.group_xor = 1;
  cross.block_xor = bpg;
  cross.distribution = &dist;
  return cross;
}

std::set<std::pair<BlockId, int>> request_set(const WindowRequestPlan& plan) {
  std::set<std::pair<BlockId, int>> out;
  for (const auto& r : plan.requests) out.insert({r.owner, r.requester});
  return out;
}
}  // namespace

TEST_CASE("window request plan classifies remote and local owners consistently",
          "[window-contracts][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(2);
  const WindowSchedule window = scheduler.schedule(1, 1);  // group 1 -> executor 1
  const CrossCardAliasPlan cross = make_cross(dist, it.blocks_per_group());
  REQUIRE(window.executor(1) == 1);
  REQUIRE(it.blocks_per_group() == 2);
  StagePlan stage_plan;
  stage_plan.cross_card = cross;
  stage_plan.capacity_bound = 128;
  stage_plan.envelope_bytes = communication::kAliasEnvelopeBytes;
  const StageDistribution& source = dist;

  // group 1 的 owner = 块 2..3 ^ 2 = 0..1;初始轮转 holder = id%2。
  const auto plan1 = build_window_request_plan(stage_plan, it, window, source,
                                               it.blocks_per_group(), 128, 1);
  const auto plan0 = build_window_request_plan(stage_plan, it, window, source,
                                               it.blocks_per_group(), 128, 0);
  // 全局远端请求集合与视角 rank 无关(所有 rank 一致,无新增死锁路径)。
  CHECK(request_set(plan1) == request_set(plan0));
  CHECK(plan1.requests.size() == 1);  // owner 0(holder 0 → executor 1)
  for (const auto& r : plan1.requests) {
    CHECK(r.holder != r.requester);
    CHECK(r.requester == 1);
  }
  CHECK(plan1.local_reads.size() == 1);  // owner 1 本地读取,不进远端请求
  CHECK(plan1.blocks_prefetch());       // 存在远端请求 → 限制预取
  CHECK(plan1.owner_load_bytes == 128);
  CHECK(plan1.receive_frame_bytes ==
        cross_card_transfer_charge(128, communication::kAliasEnvelopeBytes, true, false));
  CHECK(plan1.rebuild_scratch_bytes == cross_card_workspace_bytes(layout.block_amplitudes()));
  CHECK(plan1.exchange_peak_bytes >= plan1.rebuild_scratch_bytes);

  // 准入缩小到空窗:新范围重算为空计划。
  const auto shrunk = build_window_request_plan(stage_plan, it, window.prefix(0), source,
                                                it.blocks_per_group(), 128, 1);
  CHECK(shrunk.requests.empty());
  CHECK(shrunk.local_reads.empty());
  CHECK_FALSE(shrunk.blocks_prefetch());

  // 首窗口(group 0)无更早窗口的 owner:计划为空。
  const auto first = build_window_request_plan(stage_plan, it, scheduler.schedule(0, 1),
                                               source, it.blocks_per_group(), 128, 1);
  CHECK(first.requests.empty());
  CHECK(first.local_reads.empty());
}

TEST_CASE("window request plan with only local owners does not block prefetch",
          "[window-contracts][alias]") {
  const StateLayout layout(6, 2);
  const StageDistribution dist = StageDistribution::initial(layout, 2);
  const BlockGroupIterator it(layout, {2});
  const WindowScheduler scheduler(2);
  StagePlan stage_plan;
  stage_plan.capacity_bound = 64;
  stage_plan.envelope_bytes = communication::kAliasEnvelopeBytes;
  stage_plan.cross_card = make_cross(dist, it.blocks_per_group());
  // group 2 的 executor 为 0,owner = 块 8..11 ^ 4 = 12..15 中与 holder 匹配的本地读;
  // 用单 rank 窗口不存在远程:rank 数 1 时 holder 恒为 executor。
  const StageDistribution dist1 = StageDistribution::initial(layout, 1);
  stage_plan.cross_card.distribution = &dist1;
  const WindowScheduler scheduler1(1);
  const auto plan = build_window_request_plan(stage_plan, it, scheduler1.schedule(1, 1), dist1,
                                              it.blocks_per_group(), 64, 0);
  CHECK(plan.requests.empty());
  CHECK_FALSE(plan.blocks_prefetch());
  CHECK_FALSE(plan.local_reads.empty());
}
#endif  // COMPQSIM_TESTS_HAS_MPI
