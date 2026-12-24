// StageDistribution / StageSchedule 契约测试(HIP/MPI-free)。
// 覆盖:locate 与 block_id 互逆(穷举)、初始分布 = 轮转、Stage 分布 =
// executor(group)、缩窗/窗口无关性、普通与配对访问序对独立枚举 oracle、
// 切片序号与持有量公式、配对资格真值表(驱动与规划共用同一决策函数)。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <vector>

#include "planner/pauli_orbit_plan.hpp"
#include "core/layout.hpp"
#include "core/schedule_math.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_scheduler.hpp"

using compqsim::BlockGroupIterator;
using compqsim::ClusterTopology;
using compqsim::ExecutorPolicy;
using compqsim::StageDistribution;
using compqsim::StageSchedule;
using compqsim::StateLayout;
using compqsim::WindowSchedule;
using compqsim::WindowScheduler;
using compqsim::ordinary_stage_schedule;

namespace {

StageSchedule ordinary_sched(const StateLayout& layout, const std::vector<std::uint32_t>& inner,
                             int ranks, ExecutorPolicy policy) {
  const BlockGroupIterator it(layout, inner);
  return ordinary_stage_schedule(it.group_count(), ranks, policy);
}

StageDistribution make_dist(const StateLayout& layout, const std::vector<std::uint32_t>& inner,
                            const StageSchedule& sched) {
  return StageDistribution(layout, inner, sched);
}

}  // namespace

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
  std::set<compqsim::BlockId> ids;
  for (compqsim::BlockId id = 0; id < layout.num_blocks(); ++id) {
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
  const StageDistribution dist =
      make_dist(layout, inner, ordinary_sched(layout, inner, R, ExecutorPolicy::kRoundRobin));
  const BlockGroupIterator it(layout, inner);
  for (std::uint64_t g = 0; g < it.group_count(); ++g) {
    const int expected = static_cast<int>(g % R);
    for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
      CHECK(dist.holder(it.block_id(g, r)) == expected);  // 绝对组号函数
    }
  }
  const auto shifted_sched = ordinary_sched(layout, inner, R, ExecutorPolicy::kRoundRobinShifted);
  const StageDistribution shifted = make_dist(layout, inner, shifted_sched);
  const WindowScheduler scheduler(R, ExecutorPolicy::kRoundRobinShifted);
  const WindowSchedule window = scheduler.schedule(shifted_sched, 0, it.group_count());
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
  std::uint64_t total = 0;
  for (int r = 0; r < R; ++r) total += dist.held_count(r);
  CHECK(total == layout.num_blocks());
}

namespace {

struct OrderSweepStats {
  std::uint64_t cases = 0, visits = 0, empty_shards = 0;
};

// 访问序独立 oracle 扫掠:逐窗(可缩窗)枚举访问,per-rank 直写下标由
// 独立计数器维护,要求与 schedule.local_ordinal 逐项一致且恰填满一次。
OrderSweepStats run_order_sweep(const StageSchedule& sched, const BlockGroupIterator& it,
                                int ranks) {
  OrderSweepStats stats;
  const std::uint64_t groups = it.group_count(), bpg = it.blocks_per_group();
  const WindowScheduler scheduler(ranks);
  const StageDistribution seed(it.layout(), it.inner(), sched);
  std::vector<std::vector<std::uint64_t>> direct(ranks);
  std::vector<std::uint64_t> next_ordinal(ranks, 0);
  for (int r = 0; r < ranks; ++r) {
    const auto held_groups = sched.held_groups(r);
    direct[r].assign(static_cast<std::size_t>(held_groups * bpg), ~std::uint64_t{0});
    stats.empty_shards += direct[r].empty() ? 1 : 0;
  }
  std::uint64_t cursor = 0;
  while (cursor < groups) {
    const auto cand = scheduler.candidate_count(sched, cursor);
    const WindowSchedule window = scheduler.schedule(sched, cursor, cand);
    for (std::uint64_t i = 0; i < window.group_count(); ++i) {
      const auto g = window.group_at(i);
      const int r = window.executor_at(i);
      CHECK(sched.local_ordinal(g) == next_ordinal[r]);
      CHECK(seed.local_group(r, next_ordinal[r]) == g);
      for (std::uint64_t k = 0; k < bpg; ++k) {
        const auto id = it.block_id(g, k);
        auto& dest = direct[r].at(static_cast<std::size_t>(
            sched.local_ordinal(g) * bpg + k));
        REQUIRE(dest == ~std::uint64_t{0});  // 直写下标无重复
        dest = id;
        ++stats.visits;
      }
      ++next_ordinal[r];
    }
    cursor = window.visit_end();
  }
  for (int r = 0; r < ranks; ++r) {
    CHECK(next_ordinal[r] == sched.held_groups(r));
    for (const auto v : direct[r]) CHECK(v != ~std::uint64_t{0});
  }
  ++stats.cases;
  return stats;
}

OrderSweepStats run_sweep_for(bool pair_schedule) {
  OrderSweepStats total;
  for (unsigned h = 0; h <= 6; ++h) {
    const StateLayout layout(10 + h, 10);
    for (unsigned mask = 0; mask < (1u << h); ++mask) {
      std::vector<unsigned> inner;
      for (unsigned k = 0; k < h; ++k)
        if (mask >> k & 1) inner.push_back(k + 10);
      const std::vector<std::uint32_t> inner32(inner.begin(), inner.end());
      const BlockGroupIterator it(layout, inner32);
      const auto groups = it.group_count();
      if (groups < 2) continue;
      for (int ranks : {1, 2, 3, 4, 5, 8}) {
        for (const int shift : {0, 1}) {
          StageSchedule sched;
          sched.group_count = groups;
          sched.ranks = ranks;
          sched.shift = shift % ranks == 0 && ranks == 1 ? 0 : shift;
          if (pair_schedule) {
            // group_xor 取跨组位:pivot 为最高外层位的一半(单比特)与全位两种。
            for (const std::uint64_t gxor : {groups / 2, groups - 1}) {
              StageSchedule ps = sched;
              ps.pair = true;
              ps.group_xor = gxor;
              ps.pivot = 0;
              for (auto bits = gxor; bits; bits >>= 1)
                ps.pivot = ps.pivot ? ps.pivot << 1 : 1;
              const auto part = run_order_sweep(ps, it, ranks);
              total.cases += part.cases;
              total.visits += part.visits;
              total.empty_shards += part.empty_shards;
            }
          } else {
            const auto part = run_order_sweep(sched, it, ranks);
            total.cases += part.cases;
            total.visits += part.visits;
            total.empty_shards += part.empty_shards;
          }
        }
      }
    }
  }
  return total;
}

}  // namespace

TEST_CASE("quality direct index: ordinary visit order matches independent oracle",
          "[distribution]") {
  const auto stats = run_sweep_for(false);
  CHECK(stats.cases > 0);
  CHECK(stats.visits > 0);
}

TEST_CASE("quality direct index: pair visit order matches independent oracle",
          "[distribution][alias]") {
  const auto stats = run_sweep_for(true);
  CHECK(stats.cases > 0);
  CHECK(stats.visits > 0);
  CHECK(stats.empty_shards > 0);
}

TEST_CASE("pair schedule: representatives and mates share executor, adjacency holds",
          "[distribution][alias]") {
  for (std::uint64_t gxor : {std::uint64_t{1}, std::uint64_t{2}, std::uint64_t{3},
                             std::uint64_t{5}, std::uint64_t{7}}) {
    StageSchedule sched;
    sched.group_count = 16;
    sched.group_xor = gxor;
    sched.pivot = 0;
    for (auto bits = gxor; bits; bits >>= 1) sched.pivot = sched.pivot ? sched.pivot << 1 : 1;
    sched.pair = true;
    for (int ranks : {1, 2, 4}) {
      sched.ranks = ranks;
      std::set<std::uint64_t> seen;
      std::vector<std::vector<std::uint64_t>> per_rank(ranks);
      const WindowScheduler ws(ranks);
      std::uint64_t cursor = 0;
      while (cursor < 16) {
        const WindowSchedule w =
            ws.schedule(sched, cursor, ws.candidate_count(sched, cursor));
        std::set<int> executors;
        for (std::uint64_t i = 0; i < w.group_count(); ++i) {
          const auto g = w.group_at(i);
          CHECK(seen.insert(g).second);  // 访问序为置换
          CHECK(executors.insert(w.executor_at(i)).second);  // 窗内互异
          per_rank[static_cast<std::size_t>(w.executor_at(i))].push_back(g);
        }
        cursor = w.visit_end();
      }
      CHECK(seen.size() == 16);
      std::uint64_t held = 0;
      for (int r = 0; r < ranks; ++r) {
        held += sched.held_groups(r);
        // per-rank 子序列:代表与其配对相邻成对出现。
        CHECK(per_rank[r].size() % 2 == 0);
        for (std::size_t k = 0; k < per_rank[r].size(); k += 2) {
          CHECK((per_rank[r][k] ^ per_rank[r][k + 1]) == gxor);
          CHECK_FALSE(sched.is_mate(per_rank[r][k]));
          CHECK(sched.is_mate(per_rank[r][k + 1]));
        }
      }
      CHECK(held == 16);
    }
  }
}

TEST_CASE("stage schedule decision: eligibility truth table", "[distribution][alias]") {
  const auto decide = [](const StateLayout& layout, const std::vector<std::uint32_t>& inner,
                         std::uint64_t flip, int ranks, bool allowed = true) {
    compqsim::pauli_orbit::Mask mask{flip, 0, 0, true};
    return compqsim::pauli_orbit::decide_stage_schedule(
        layout, inner, mask, ranks, ExecutorPolicy::kRoundRobin,
        allowed ? compqsim::AliasMode::kFull : compqsim::AliasMode::kOff);
  };
  // b=12, inner={12}:bit12=组内 slot,bit13=跨组。
  const StateLayout layout(20, 12);
  const std::vector<std::uint32_t> inner{12};
  const auto in = decide(layout, inner, std::uint64_t{1} << 12, 2);
  CHECK(in.trial_active);
  CHECK_FALSE(in.schedule.pair);
  CHECK(in.slot_xor == 1);
  const auto out = decide(layout, inner, std::uint64_t{1} << 13, 2);
  CHECK(out.trial_active);
  CHECK(out.schedule.pair);
  CHECK(out.schedule.group_xor != 0);
  // pairs < R:groups=2、pairs=1、R=4 → 普通调度且不建跨组 Alias。
  const StateLayout small(14, 12);
  const auto few = decide(small, inner, std::uint64_t{1} << 13, 4);
  CHECK_FALSE(few.schedule.pair);
  CHECK_FALSE(few.trial_active);
  // 非 2 的幂 rank(groups=8、pairs=4 >= R=3):允许配对,stage_block_bound
  // 按实际 2*ceil(pairs/R)=4 组给出上界(每组 2 块 -> 8 块)。
  const StateLayout mid(16, 12);
  const auto non_pow2 = decide(mid, inner, std::uint64_t{1} << 13, 3);
  CHECK(non_pow2.schedule.pair);
  CHECK(non_pow2.trial_active);
  CHECK(non_pow2.schedule.max_held_groups() == 4);
  CHECK(stage_block_bound(mid, inner, non_pow2.schedule) == 8);
  const StageDistribution non_pow2_dist(mid, inner, non_pow2.schedule);
  for (int r = 0; r < 3; ++r) {
    CHECK(non_pow2_dist.held_count(r) <= 8);
  }
  // exact/非有损阶段(pair_allowed=false)恒普通几何。
  const auto exact_stage = decide(layout, inner, std::uint64_t{1} << 13, 2, false);
  CHECK_FALSE(exact_stage.schedule.pair);
  CHECK_FALSE(exact_stage.trial_active);
  // flip=0 无 Trial。
  const auto none = decide(layout, inner, 0, 1);
  CHECK_FALSE(none.trial_active);
  CHECK_FALSE(none.schedule.pair);
}

TEST_CASE("alias mode restricts trial and pair geometry consistently",
          "[distribution][alias][mode]") {
  const StateLayout layout(20, 12);
  const std::vector<std::uint32_t> inner{12};
  const compqsim::pauli_orbit::Mask within{std::uint64_t{1} << 12, 0, 0, true};
  const compqsim::pauli_orbit::Mask across{std::uint64_t{1} << 13, 0, 0, true};
  compqsim::ExecutionPlan plan;
  plan.layout = layout;
  plan.stages.resize(2);
  plan.stages[0].inner = inner;
  plan.stages[1].inner = inner;
  const auto off = compqsim::pauli_orbit::build_stage_decisions(
      plan, {within, across}, 2, ExecutorPolicy::kRoundRobin,
      compqsim::AliasMode::kOff);
  for (const auto& d : off) {
    CHECK_FALSE(d.trial_active);
    CHECK_FALSE(d.schedule.pair);
  }
  const auto within_only = compqsim::pauli_orbit::build_stage_decisions(
      plan, {within, across}, 2, ExecutorPolicy::kRoundRobin,
      compqsim::AliasMode::kWithinGroupOnly);
  CHECK(within_only[0].trial_active);
  CHECK_FALSE(within_only[0].schedule.pair);
  CHECK_FALSE(within_only[1].trial_active);
  CHECK_FALSE(within_only[1].schedule.pair);
  const auto full = compqsim::pauli_orbit::build_stage_decisions(
      plan, {within, across}, 2, ExecutorPolicy::kRoundRobin,
      compqsim::AliasMode::kFull);
  CHECK(full[0].trial_active);
  CHECK(full[1].trial_active);
  CHECK(full[1].schedule.pair);
}

TEST_CASE("three-state alias workspace reservation follows plan decisions",
          "[distribution][alias][mode]") {
  compqsim::ExecutionPlan plan;
  plan.layout = StateLayout(22, 12);
  plan.stages.resize(2);
  plan.stages[0].inner = {12};
  plan.stages[1].inner = {12};
  const auto workspace = compqsim::workspace_shape(plan);
  plan.stage_decisions.resize(2);
  plan.stage_decisions[0].trial_active = true;
  plan.stage_decisions[0].schedule.group_count = 1;
  plan.stage_decisions[0].schedule.ranks = 2;
  plan.stage_decisions[1].trial_active = true;
  plan.stage_decisions[1].schedule.group_count = 1;
  plan.stage_decisions[1].schedule.ranks = 2;
  auto full = plan;
  full.config.alias_mode = compqsim::AliasMode::kFull;
  full.stage_decisions[0].schedule.pair = true;
  const auto full_req = compqsim::pauli_orbit::alias_workspace_requirement(
      full, full.stage_decisions, workspace, 1);
  CHECK(full_req.owner_snapshot);
  CHECK(full_req.storage_blocks == 2);  // blocks_per_group = 2
  auto within = plan;
  within.config.alias_mode = compqsim::AliasMode::kWithinGroupOnly;
  const auto within_req = compqsim::pauli_orbit::alias_workspace_requirement(
      within, within.stage_decisions, workspace, 1);
  CHECK_FALSE(within_req.owner_snapshot);
  CHECK(within_req.storage_blocks == 1);  // min(bpg, scratch) = 1
  auto off = plan;
  off.config.alias_mode = compqsim::AliasMode::kOff;
  const auto off_req = compqsim::pauli_orbit::alias_workspace_requirement(
      off, off.stage_decisions, workspace, 1);
  CHECK(off_req.slots == 0);
  CHECK(off_req.storage_blocks == 0);
}

TEST_CASE("stable physical placement proves power-of-two residency and stays conservative for non-power-of-two",
          "[distribution][placement][residency]") {
  using compqsim::AliasMode;
  using compqsim::StageSchedule;
  using compqsim::pauli_orbit::proves_global_residency;
  // Power-of-two ranks: changing the inner set while preserving the
  // normalized top-slot expressions keeps every block on the same rank.
  // Stage 0 activates the top outer bits {5,6,7} (sparse-prefix guard keeps
  // it flat); stages 1-2 are then contiguous with identical top-2 slots.
  const StateLayout pow2(8, 2);
  compqsim::ExecutionPlan pow2_plan;
  pow2_plan.layout = pow2;
  pow2_plan.stages.resize(3);
  pow2_plan.stages[0].inner = {5, 6, 7};
  pow2_plan.stages[1].inner = {7};
  pow2_plan.stages[2].inner = {2, 7};
  const auto decisions = compqsim::pauli_orbit::build_stage_decisions(
      pow2_plan, {}, 4, ExecutorPolicy::kRoundRobin, AliasMode::kOff);
  CHECK(decisions[0].schedule.effective_placement() ==
        compqsim::PlacementMode::kFlat);  // sparse prefix: nothing activated yet
  REQUIRE(decisions[1].schedule.effective_placement() ==
          compqsim::PlacementMode::kRankContiguous);
  REQUIRE(decisions[2].schedule.effective_placement() ==
          compqsim::PlacementMode::kRankContiguous);
  REQUIRE_FALSE(proves_global_residency(
      pow2, {5, 6, 7}, decisions[0].schedule, {7}, decisions[1].schedule, 4));
  const StageDistribution first(pow2, {7}, decisions[1].schedule);
  const StageDistribution second(pow2, {2, 7}, decisions[2].schedule);
  REQUIRE(proves_global_residency(
      pow2, {7}, decisions[1].schedule, {2, 7}, decisions[2].schedule, 4));
  for (compqsim::BlockId id = 0; id < pow2.num_blocks(); ++id)
    CHECK(first.holder(id) == second.holder(id));
  // Manual identical slot expressions across a stage change must prove.
  StageSchedule a, b;
  a.group_count = 32; a.ranks = 4; a.placement = compqsim::PlacementMode::kRankContiguous;
  b.group_count = 32; b.ranks = 4; b.placement = compqsim::PlacementMode::kRankContiguous;
  CHECK(proves_global_residency(pow2, {7}, a, {7}, b, 4));
  // Non-power-of-two ranks are conservatively unprovable (R=3, N=16 units
  // 5<->6 cross the rank 0/1 balanced-chunk boundary).
  const StateLayout np_layout(6, 2);
  StageSchedule np;
  np.group_count = 16; np.ranks = 3; np.placement = compqsim::PlacementMode::kRankContiguous;
  np.shift = 0;
  CHECK_FALSE(proves_global_residency(np_layout, {}, np, {}, np, 3));
  // Non-slot bits stay in canonical order for non-power-of-two ranks.
  compqsim::ExecutionPlan np_plan;
  np_plan.layout = StateLayout(6, 2);  // 16 blocks, N=16 when inner is empty
  np_plan.stages.resize(1);
  const auto np_decisions = compqsim::pauli_orbit::build_stage_decisions(
      np_plan, {}, 3, ExecutorPolicy::kRoundRobin, AliasMode::kOff);
  REQUIRE(np_decisions.size() == 1);
  const auto& np_sched = np_decisions[0].schedule;
  CHECK(np_sched.group_count == 16);
  // A fresh single stage has no activated top bits, so the sparse-prefix
  // guard keeps it flat with canonical (identity) placement.
  CHECK(np_sched.placement_bit_count == 0);
  CHECK(np_sched.effective_placement() == compqsim::PlacementMode::kFlat);
}

TEST_CASE("stable placement keeps pair owners and mates on one rank for every rank count",
          "[distribution][placement][alias]") {
  using compqsim::AliasMode;
  const StateLayout layout(16, 12);  // 16 blocks, inner {12} -> 8 groups, 4 pairs
  compqsim::ExecutionPlan plan;
  plan.layout = layout;
  plan.stages.resize(1);
  plan.stages[0].inner = {12};
  const compqsim::pauli_orbit::Mask mask{std::uint64_t{1} << 13, 0, 0, true};
  for (int ranks : {1, 2, 3, 4, 8, 16}) {
    const auto decisions = compqsim::pauli_orbit::build_stage_decisions(
        plan, {mask}, ranks, ExecutorPolicy::kRoundRobin, AliasMode::kFull);
    REQUIRE(decisions.size() == 1);
    const auto& decision = decisions[0];
    if (ranks <= 4) {
      REQUIRE(decision.schedule.pair);
      CHECK(decision.trial_active);
      for (std::uint64_t g = 0; g < decision.schedule.group_count; ++g) {
        const std::uint64_t mate = g ^ decision.schedule.group_xor;
        if (mate < decision.schedule.group_count)
          CHECK(decision.schedule.executor(g) == decision.schedule.executor(mate));
      }
      for (std::uint64_t v = 0; v < decision.schedule.group_count; ++v)
        CHECK(decision.schedule.visit_index(decision.schedule.group_at(v)) == v);
      // Single fresh stage: no top bit activated yet, so the guard keeps
      // flat round-robin (pair mates still share a rank under flat).
      if (ranks > 1)
        CHECK(decision.schedule.effective_placement() == compqsim::PlacementMode::kFlat);
    } else if (ranks == 8) {
      CHECK_FALSE(decision.schedule.pair);  // pairs=4 < R
      CHECK(decision.schedule.effective_placement() == compqsim::PlacementMode::kFlat);
    } else {
      // unit_count = 8 < R = 16 falls back to flat placement.
      CHECK(decision.schedule.effective_placement() == compqsim::PlacementMode::kFlat);
      CHECK(decision.schedule.placement_bit_count == 0);
    }
  }
}

TEST_CASE("multi-rank within-group orbit alias is scheduled at every stage",
          "[distribution][alias]") {
  const StateLayout layout(20, 12);
  const std::vector<std::uint32_t> inner{12};
  const compqsim::pauli_orbit::Mask within{std::uint64_t{1} << 12, 0, 0, true};
  const compqsim::pauli_orbit::Mask across{std::uint64_t{1} << 13, 0, 0, true};
  for (std::size_t stage = 0; stage < 3; ++stage) {
    (void)stage;
    const auto in = compqsim::pauli_orbit::decide_stage_schedule(
        layout, inner, within, 2, ExecutorPolicy::kRoundRobin, compqsim::AliasMode::kFull);
    CHECK(in.trial_active);
    CHECK_FALSE(in.schedule.pair);
    CHECK(in.schedule.group_xor == 0);
    CHECK(in.slot_xor == 1);
    const auto out = compqsim::pauli_orbit::decide_stage_schedule(
        layout, inner, across, 2, ExecutorPolicy::kRoundRobin, compqsim::AliasMode::kFull);
    CHECK(out.trial_active);
    CHECK(out.schedule.pair);
    CHECK(out.schedule.group_xor != 0);
  }
  const auto single = compqsim::pauli_orbit::decide_stage_schedule(
      layout, inner, within, 1, ExecutorPolicy::kRoundRobin, compqsim::AliasMode::kFull);
  CHECK(single.trial_active);
}

TEST_CASE("SWAP and CZ transport match their CX decompositions on every mask",
          "[distribution][alias]") {
  // Alias eligibility must not depend on how a two-qubit gate is spelled:
  // SWAP == CX(a,b) CX(b,a) CX(a,b) and CZ == H(b) CX(a,b) H(b) as
  // operators, so Pauli transport through the native spelling must match
  // transport through the decomposition for every flip/parity/phase
  // sector, in both qubit orders.
  using compqsim::GateOp;
  using compqsim::GateType;
  const auto gate1 = [](GateType type, std::uint32_t a) {
    GateOp op;
    op.type = type;
    op.qubits = {a};
    return op;
  };
  const auto gate2 = [](GateType type, std::uint32_t a, std::uint32_t b) {
    GateOp op;
    op.type = type;
    op.qubits = {a, b};
    return op;
  };
  const auto apply = [&](compqsim::pauli_orbit::Mask mask,
                         const std::vector<GateOp>& ops) {
    for (const auto& op : ops) REQUIRE(compqsim::pauli_orbit::transport(mask, op));
    REQUIRE(mask.known);
    return mask;
  };
  for (const auto order : {std::pair{0u, 1u}, std::pair{2u, 5u}}) {
    const auto [a, b] = order;
    const std::vector<GateOp> swap_cx{gate2(GateType::CX, a, b), gate2(GateType::CX, b, a),
                                      gate2(GateType::CX, a, b)};
    const std::vector<GateOp> cz_cx{gate1(GateType::H, b), gate2(GateType::CX, a, b),
                                    gate1(GateType::H, b)};
    for (unsigned bits = 0; bits < 16; ++bits) {
      for (unsigned phase = 0; phase < 4; ++phase) {
        compqsim::pauli_orbit::Mask start;
        start.flip = ((bits & 1u) ? std::uint64_t{1} << a : 0) |
                     ((bits & 2u) ? std::uint64_t{1} << b : 0);
        start.parity = ((bits & 4u) ? std::uint64_t{1} << a : 0) |
                       ((bits & 8u) ? std::uint64_t{1} << b : 0);
        start.phase = phase;
        start.known = true;
        const auto swap_native = apply(start, {gate2(GateType::SWAP, a, b)});
        const auto swap_decomp = apply(start, swap_cx);
        CHECK(swap_native.flip == swap_decomp.flip);
        CHECK(swap_native.parity == swap_decomp.parity);
        CHECK(swap_native.phase == swap_decomp.phase);
        const auto cz_native = apply(start, {gate2(GateType::CZ, a, b)});
        const auto cz_decomp = apply(start, cz_cx);
        CHECK(cz_native.flip == cz_decomp.flip);
        CHECK(cz_native.parity == cz_decomp.parity);
        CHECK(cz_native.phase == cz_decomp.phase);
        const auto cz_swapped = apply(start, {gate2(GateType::CZ, b, a)});
        CHECK(cz_swapped.flip == cz_native.flip);
        CHECK(cz_swapped.parity == cz_native.parity);
        CHECK(cz_swapped.phase == cz_native.phase);
      }
    }
  }
}

TEST_CASE("stage schedule visit_index inverts group_at; window local lookup matches scan",
          "[distribution]") {
  for (const int ranks : {1, 2, 3, 5}) {
    for (const bool pair : {false, true}) {
      for (const int shift : {0, 1}) {
        StageSchedule sched;
        sched.group_count = 16;
        sched.ranks = ranks;
        sched.shift = shift;
        sched.pair = pair;
        if (pair) {
          sched.group_xor = 8;
          sched.pivot = 8;
        }
        for (std::uint64_t v = 0; v < sched.group_count; ++v) {
          CHECK(sched.visit_index(sched.group_at(v)) == v);
        }
        for (std::uint64_t g = 0; g < sched.group_count; ++g) {
          CHECK(sched.group_at(sched.visit_index(g)) == g);
        }
        CHECK_THROWS_AS(sched.visit_index(sched.group_count), std::out_of_range);

        const WindowScheduler scheduler(ranks);
        const auto check_window = [&](const WindowSchedule& window) {
          for (int rank = -1; rank <= ranks; ++rank) {
            std::optional<std::uint64_t> expected_index;
            std::optional<std::uint64_t> expected_group;
            if (rank >= 0 && rank < ranks) {
              for (std::uint64_t i = 0; i < window.group_count(); ++i) {
                if (window.executor_at(i) == rank) {
                  expected_index = i;
                  expected_group = window.group_at(i);
                  break;
                }
              }
            }
            CHECK(window.local_index(rank) == expected_index);
            CHECK(window.local_group(rank) == expected_group);
          }
        };
        std::uint64_t cursor = 0;
        while (cursor < sched.group_count) {
          const auto cand = scheduler.candidate_count(sched, cursor);
          REQUIRE(cand > 0);
          const WindowSchedule window = scheduler.schedule(sched, cursor, cand);
          check_window(window);
          check_window(window.prefix(1));
          check_window(window.prefix(static_cast<std::uint64_t>(ranks)));
          cursor = window.visit_end();
        }
      }
    }
  }
}

TEST_CASE("ClusterTopology from_rank_nodes: blocked, interleaved and inhomogeneous",
          "[distribution][hierarchical]") {
  const auto check_inverse = [](const ClusterTopology& topo) {
    REQUIRE(topo.valid());
    for (int slot = 0; slot < topo.ranks; ++slot) {
      const int rank = topo.slot_to_rank[static_cast<std::size_t>(slot)];
      CHECK(rank >= 0);
      CHECK(rank < topo.ranks);
      CHECK(topo.rank_to_slot[static_cast<std::size_t>(rank)] == slot);
      CHECK(topo.node_of_rank(rank) == topo.node_of_slot(slot));
    }
    for (int rank = 0; rank < topo.ranks; ++rank) {
      CHECK(topo.slot_to_rank[static_cast<std::size_t>(
                topo.rank_to_slot[static_cast<std::size_t>(rank)])] == rank);
    }
  };

  {  // Homogeneous 2x4, blocked placement: canonical slots are the identity.
    const ClusterTopology topo =
        ClusterTopology::from_rank_nodes({0, 0, 0, 0, 1, 1, 1, 1});
    check_inverse(topo);
    CHECK(topo.multi_node());
    CHECK(topo.homogeneous());
    CHECK(topo.node_count == 2);
    CHECK(topo.node_offsets == std::vector<int>({0, 4, 8}));
    CHECK(topo.slot_to_rank == std::vector<int>({0, 1, 2, 3, 4, 5, 6, 7}));
    CHECK(topo.local_size(0) == 4);
    CHECK(topo.local_size(1) == 4);
    for (int slot = 0; slot < 8; ++slot) CHECK(topo.node_of_slot(slot) == slot / 4);
    for (int rank = 0; rank < 8; ++rank) CHECK(topo.node_of_rank(rank) == rank / 4);
  }
  {  // Homogeneous 2x4, interleaved MPI ranks: slots group ranks by node.
    const ClusterTopology topo =
        ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1});
    check_inverse(topo);
    CHECK(topo.multi_node());
    CHECK(topo.homogeneous());
    CHECK(topo.node_count == 2);
    CHECK(topo.node_offsets == std::vector<int>({0, 4, 8}));
    CHECK(topo.slot_to_rank == std::vector<int>({0, 2, 4, 6, 1, 3, 5, 7}));
    CHECK(topo.rank_to_slot == std::vector<int>({0, 4, 1, 5, 2, 6, 3, 7}));
    CHECK(topo.local_size(0) == 4);
    CHECK(topo.local_size(1) == 4);
    for (int slot = 0; slot < 8; ++slot) CHECK(topo.node_of_slot(slot) == slot / 4);
    for (int rank = 0; rank < 8; ++rank) CHECK(topo.node_of_rank(rank) == rank % 2);
  }
  {  // Inhomogeneous 2+3+1 ranks over three nodes.
    const ClusterTopology topo =
        ClusterTopology::from_rank_nodes({0, 0, 1, 1, 1, 2});
    check_inverse(topo);
    CHECK(topo.multi_node());
    CHECK_FALSE(topo.homogeneous());
    CHECK(topo.node_count == 3);
    CHECK(topo.node_offsets == std::vector<int>({0, 2, 5, 6}));
    CHECK(topo.slot_to_rank == std::vector<int>({0, 1, 2, 3, 4, 5}));
    CHECK(topo.local_size(0) == 2);
    CHECK(topo.local_size(1) == 3);
    CHECK(topo.local_size(2) == 1);
    const std::vector<int> want_node_of_slot{0, 0, 1, 1, 1, 2};
    for (int slot = 0; slot < 6; ++slot) {
      CHECK(topo.node_of_slot(slot) == want_node_of_slot[static_cast<std::size_t>(slot)]);
      CHECK(topo.node_of_rank(slot) == want_node_of_slot[static_cast<std::size_t>(slot)]);
    }
  }
}

TEST_CASE("hierarchical StageSchedule: inverses, held counts, ordinals and windows",
          "[distribution][hierarchical]") {
  const std::vector<std::shared_ptr<const ClusterTopology>> topologies{
      std::make_shared<const ClusterTopology>(
          ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1})),
      std::make_shared<const ClusterTopology>(
          ClusterTopology::from_rank_nodes({0, 0, 1, 1, 1, 2}))};
  for (const auto& topo : topologies) {
    REQUIRE(topo->valid());
    const int ranks = topo->ranks;
    for (const std::uint64_t group_count : {std::uint64_t{16}, std::uint64_t{17},
                                            std::uint64_t{32}}) {
      for (const bool pair : {false, true}) {
        if (pair && group_count % 2 != 0) continue;  // pairing needs an even count
        for (const int shift : {0, 1}) {
          StageSchedule sched;
          sched.group_count = group_count;
          sched.ranks = ranks;
          sched.shift = shift;
          sched.pair = pair;
          if (pair) {
            sched.group_xor = group_count / 2;
            sched.pivot = group_count / 2;
          }
          sched.placement = compqsim::PlacementMode::kNodeContiguous;
          sched.topology = topo;
          INFO("group_count=" << group_count << " pair=" << pair << " shift=" << shift
                              << " ranks=" << ranks);
          REQUIRE(sched.is_hierarchical());

          for (std::uint64_t v = 0; v < group_count; ++v) {
            CHECK(sched.visit_index(sched.group_at(v)) == v);
          }
          for (std::uint64_t g = 0; g < group_count; ++g) {
            CHECK(sched.group_at(sched.visit_index(g)) == g);
          }

          std::vector<std::uint64_t> actual(ranks, 0);
          for (std::uint64_t g = 0; g < group_count; ++g) {
            ++actual[static_cast<std::size_t>(sched.executor(g))];
          }
          std::uint64_t held_sum = 0;
          for (int rank = 0; rank < ranks; ++rank) {
            CHECK(sched.held_groups(rank) ==
                  actual[static_cast<std::size_t>(rank)]);
            CHECK(sched.held_groups(rank) <= sched.max_held_groups());
            held_sum += sched.held_groups(rank);
          }
          CHECK(held_sum == group_count);

          for (int rank = 0; rank < ranks; ++rank) {
            const std::uint64_t held = sched.held_groups(rank);
            std::vector<int> seen(static_cast<std::size_t>(held), 0);
            for (std::uint64_t g = 0; g < group_count; ++g) {
              if (sched.executor(g) != rank) continue;
              const std::uint64_t ordinal = sched.local_ordinal(g);
              REQUIRE(ordinal < held);
              CHECK(seen[static_cast<std::size_t>(ordinal)] == 0);
              seen[static_cast<std::size_t>(ordinal)] = 1;
            }
            for (const int filled : seen) CHECK(filled != 0);
          }

          const WindowScheduler scheduler(ranks);
          const auto check_window = [&sched](const WindowSchedule& window) {
            for (int rank = -1; rank <= sched.ranks; ++rank) {
              std::optional<std::uint64_t> expected_index;
              std::optional<std::uint64_t> expected_group;
              if (rank >= 0 && rank < sched.ranks) {
                for (std::uint64_t i = 0; i < window.group_count(); ++i) {
                  if (window.executor_at(i) == rank) {
                    expected_index = i;
                    expected_group = window.group_at(i);
                    break;
                  }
                }
              }
              CHECK(window.local_index(rank) == expected_index);
              CHECK(window.local_group(rank) == expected_group);
            }
          };
          std::uint64_t cursor = 0;
          while (cursor < group_count) {
            const auto cand = scheduler.candidate_count(sched, cursor);
            REQUIRE(cand > 0);
            const WindowSchedule window = scheduler.schedule(sched, cursor, cand);
            for (std::uint64_t len = 1; len <= window.group_count(); ++len) {
              check_window(window.prefix(len));
            }
            cursor = window.visit_end();
          }
        }
      }
    }
  }
}

TEST_CASE("hierarchical placement keeps the node when the top outer bit is preserved",
          "[distribution][hierarchical]") {
  const auto topo = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}));
  for (const bool pair : {false, true}) {
    StageSchedule sched;
    sched.group_count = 32;
    sched.ranks = 8;
    sched.shift = 0;
    sched.pair = pair;
    if (pair) {
      // Pivot below the top bit (bit 4): low/mid-bit changes, including the
      // paired mate, must not cross nodes while bit 4 is preserved.
      sched.group_xor = 8;
      sched.pivot = 8;
    }
    sched.placement = compqsim::PlacementMode::kNodeContiguous;
    sched.topology = topo;
    REQUIRE(sched.is_hierarchical());
    for (const int top_bit : {0, 1}) {
      int expected_node = -1;
      for (std::uint64_t g = 0; g < 32; ++g) {
        if (static_cast<int>((g >> 4) & 1) != top_bit) continue;
        const int node = topo->node_of_rank(sched.executor(g));
        if (expected_node < 0) {
          expected_node = node;
        } else {
          CHECK(node == expected_node);
        }
      }
      CHECK(expected_node == top_bit);
    }
  }
}

TEST_CASE("rank-contiguous StageSchedule: inverses, held counts, ordinals and windows",
          "[distribution][rank-contiguous]") {
  struct PlacementConfig {
    int ranks;
    std::shared_ptr<const ClusterTopology> topology;
  };
  std::vector<PlacementConfig> configs;
  for (const int ranks : {2, 3, 4, 5, 8}) {
    configs.push_back(PlacementConfig{ranks, nullptr});
  }
  configs.push_back(PlacementConfig{
      8, std::make_shared<const ClusterTopology>(
             ClusterTopology::from_rank_nodes({0, 1, 0, 1, 0, 1, 0, 1}))});
  configs.push_back(PlacementConfig{
      6, std::make_shared<const ClusterTopology>(
             ClusterTopology::from_rank_nodes({0, 0, 1, 1, 1, 2}))});

  for (const auto& config : configs) {
    const int ranks = config.ranks;
    for (const std::uint64_t group_count : {std::uint64_t{16}, std::uint64_t{17},
                                            std::uint64_t{32}}) {
      for (const bool pair : {false, true}) {
        if (pair && group_count % 2 != 0) continue;  // pairing needs an even count
        for (const int shift : {0, 1}) {
          StageSchedule sched;
          sched.group_count = group_count;
          sched.ranks = ranks;
          sched.shift = shift;
          sched.pair = pair;
          if (pair) {
            sched.group_xor = group_count / 2;
            sched.pivot = group_count / 2;
          }
          sched.placement = compqsim::PlacementMode::kRankContiguous;
          sched.topology = config.topology;
          INFO("group_count=" << group_count << " pair=" << pair << " shift=" << shift
                              << " ranks=" << ranks);
          REQUIRE(sched.effective_placement() ==
                  compqsim::PlacementMode::kRankContiguous);
          REQUIRE(sched.is_hierarchical());

          for (std::uint64_t v = 0; v < group_count; ++v) {
            CHECK(sched.visit_index(sched.group_at(v)) == v);
          }
          for (std::uint64_t g = 0; g < group_count; ++g) {
            CHECK(sched.group_at(sched.visit_index(g)) == g);
          }

          std::vector<std::uint64_t> actual(ranks, 0);
          for (std::uint64_t g = 0; g < group_count; ++g) {
            ++actual[static_cast<std::size_t>(sched.executor(g))];
          }
          std::uint64_t held_sum = 0;
          for (int rank = 0; rank < ranks; ++rank) {
            CHECK(sched.held_groups(rank) == actual[static_cast<std::size_t>(rank)]);
            CHECK(sched.held_groups(rank) <= sched.max_held_groups());
            held_sum += sched.held_groups(rank);
          }
          CHECK(held_sum == group_count);

          for (int rank = 0; rank < ranks; ++rank) {
            const std::uint64_t held = sched.held_groups(rank);
            std::vector<int> seen(static_cast<std::size_t>(held), 0);
            for (std::uint64_t g = 0; g < group_count; ++g) {
              if (sched.executor(g) != rank) continue;
              const std::uint64_t ordinal = sched.local_ordinal(g);
              REQUIRE(ordinal < held);
              CHECK(seen[static_cast<std::size_t>(ordinal)] == 0);
              seen[static_cast<std::size_t>(ordinal)] = 1;
            }
            for (const int filled : seen) CHECK(filled != 0);
          }

          const WindowScheduler scheduler(ranks);
          const auto check_window = [&sched](const WindowSchedule& window) {
            for (int rank = -1; rank <= sched.ranks; ++rank) {
              std::optional<std::uint64_t> expected_index;
              std::optional<std::uint64_t> expected_group;
              if (rank >= 0 && rank < sched.ranks) {
                for (std::uint64_t i = 0; i < window.group_count(); ++i) {
                  if (window.executor_at(i) == rank) {
                    expected_index = i;
                    expected_group = window.group_at(i);
                    break;
                  }
                }
              }
              CHECK(window.local_index(rank) == expected_index);
              CHECK(window.local_group(rank) == expected_group);
            }
          };
          std::uint64_t cursor = 0;
          while (cursor < group_count) {
            const auto cand = scheduler.candidate_count(sched, cursor);
            REQUIRE(cand > 0);
            const WindowSchedule window = scheduler.schedule(sched, cursor, cand);
            for (std::uint64_t len = 1; len <= window.group_count(); ++len) {
              check_window(window.prefix(len));
            }
            cursor = window.visit_end();
          }
        }
      }
    }
  }
}

TEST_CASE("rank-contiguous placement keeps the exact GPU when the top outer bits are preserved",
          "[distribution][rank-contiguous]") {
  for (const bool pair : {false, true}) {
    StageSchedule sched;
    sched.group_count = 32;
    sched.ranks = 4;
    sched.shift = 0;
    sched.pair = pair;
    if (pair) {
      sched.group_xor = 4;
      sched.pivot = 4;
    }
    sched.placement = compqsim::PlacementMode::kRankContiguous;
    REQUIRE(sched.effective_placement() == compqsim::PlacementMode::kRankContiguous);
    for (int top_value = 0; top_value < 4; ++top_value) {
      int expected_rank = -1;
      for (std::uint64_t g = 0; g < sched.group_count; ++g) {
        if (static_cast<int>(g >> 3) != top_value) continue;
        const int rank = sched.executor(g);
        if (expected_rank < 0) {
          expected_rank = rank;
        } else {
          CHECK(rank == expected_rank);
        }
      }
      CHECK(expected_rank == top_value);
    }
  }
}
