// StageDistribution / BlockGroupIterator::locate 契约测试(HIP/MPI-free)。
// 覆盖:locate 与 block_id 互逆(穷举)、初始分布 = 轮转、Stage 分布 =
// executor(group)、缩窗/窗口无关性、shifted 与 WindowScheduler 一致、
// held_count(空分片)。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <set>
#include <vector>

#include "core/layout.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_scheduler.hpp"

using compqsim::BlockGroupIterator;
using compqsim::ExecutorPolicy;
using compqsim::StageDistribution;
using compqsim::StateLayout;
using compqsim::WindowSchedule;
using compqsim::WindowScheduler;

TEST_CASE("locate is the exact inverse of block_id (exhaustive)", "[distribution]") {
  const StateLayout layout(6, 2);  // 16 块
  const std::vector<std::uint32_t> inner = {3, 5};  // bpg=4, groups=4
  BlockGroupIterator it(layout, inner);
  REQUIRE(it.blocks_per_group() == 4);
  REQUIRE(it.group_count() == 4);
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
      const compqsim::BlockId id = it.block_id(g, r);
      const BlockGroupIterator::GroupSlot slot = it.locate(id);
      CHECK(slot.group == g);
      CHECK(slot.slot == r);
    }
  }
  // 全块穷举:互逆覆盖每个 BlockId 恰一次((g,slot) → id 为双射)。
  std::set<compqsim::BlockId> ids;
  for (std::uint64_t id = 0; id < layout.num_blocks(); ++id) {
    const auto slot = it.locate(id);
    ids.insert(it.block_id(slot.group, slot.slot));
    CHECK(it.block_id(slot.group, slot.slot) == id);
  }
  CHECK(ids.size() == layout.num_blocks());
  CHECK_THROWS_AS(it.locate(layout.num_blocks()), std::invalid_argument);
}

TEST_CASE("initial distribution equals the rotating placement", "[distribution]") {
  const StateLayout layout(6, 2);  // 16 块
  const int R = 4;
  const StageDistribution dist = StageDistribution::initial(layout, R);
  for (compqsim::BlockId b = 0; b < layout.num_blocks(); ++b) {
    CHECK(dist.holder(b) == static_cast<int>(b % R));  // owner(b) = b mod R
  }
  // 每 rank 期望持有数 = 均匀轮转(空分片边界:块数 < R)。
  CHECK(dist.held_count(0) == 4);
  const StateLayout small(3, 2);  // 2 块,R=4:rank 2..3 空分片
  const StageDistribution sparse = StageDistribution::initial(small, R);
  CHECK(sparse.held_count(2) == 0);
  CHECK(sparse.held_count(0) == 1);
}

TEST_CASE("stage distribution: holder = executor(group), window-independent",
          "[distribution]") {
  const StateLayout layout(7, 2);  // 32 块
  const std::vector<std::uint32_t> inner = {4, 6};  // bpg=4, groups=8
  const int R = 3;
  const StageDistribution dist(layout, inner, R, ExecutorPolicy::kRoundRobin);
  const BlockGroupIterator it(layout, inner);
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    const int expected = static_cast<int>(g % R);
    for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
      CHECK(dist.holder(it.block_id(g, r)) == expected);  // 绝对组号函数
    }
  }
  // shifted 策略:公式钉板由 window_scheduler_tests 权威承载;此处改为
  // 逐组跨模块一致性(StageDistribution 与 WindowScheduler 必须同式)。
  const StageDistribution shifted(layout, inner, R, ExecutorPolicy::kRoundRobinShifted);
  const WindowScheduler scheduler(R, ExecutorPolicy::kRoundRobinShifted);
  const WindowSchedule window = scheduler.schedule(0, it.group_count());
  std::vector<std::uint64_t> shifted_blocks(R);
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    const int rank = window.executor(g);
    CHECK(shifted.holder(it.block_id(g, 0)) == rank);
    shifted_blocks[rank] += it.blocks_per_group();
  }
  for (int rank = 0; rank < R; ++rank) {
    CHECK(shifted.held_count(rank) == shifted_blocks[rank]);
  }
  CHECK(shifted.held_count(-1) == 0);
  CHECK(shifted.held_count(R) == 0);
  // held_count = 持有组数 × bpg(覆盖与分布一致:全局每块恰一持有者)。
  std::uint64_t total = 0;
  for (int r = 0; r < R; ++r) {
    total += dist.held_count(r);
  }
  CHECK(total == layout.num_blocks());
}
