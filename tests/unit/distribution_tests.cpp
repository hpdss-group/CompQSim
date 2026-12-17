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
#include "runtime/native_orbit_schedule.hpp"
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

namespace {

// 质量直写下标与访问序恢复的等价性枚举(源自独立 CPU 对照实验:
// 远程 /tmp/compqsim-index.YRLmsU/check.cpp,38,078 组配置已重跑一致)。
// oracle 为独立枚举维护的期望数组;直写下标 (g/R)*B+k 为被测公式。
// local_ordinal=g/R 对 RoundRobin 与 Shifted 均成立:同 executor 等价于
// 同 (g mod R)(shift 只置换余数),先行同类组数恰为 floor(g/R)。
struct OrderSweepStats {
  std::uint64_t cases = 0, visits = 0, empty_shards = 0, xor_cases = 0;
};

OrderSweepStats run_order_sweep(bool single_rank) {
  OrderSweepStats stats;
  using U = std::uint64_t;
  for (unsigned h = 0; h <= 8; ++h) {
    const StateLayout layout(10 + h, 10);
    for (U mask = 0; mask < (1u << h); ++mask) {
      std::vector<unsigned> inner;
      for (unsigned k = 0; k < h; ++k)
        if (mask >> k & 1) inner.push_back(k + 10);
      const BlockGroupIterator it(layout, inner);
      const U groups = it.group_count(), bpg = it.blocks_per_group();
      for (int R : {1, 2, 3, 4, 5, 8, 16}) {
        if (single_rank != (R == 1)) continue;
        for (auto policy : {ExecutorPolicy::kRoundRobin, ExecutorPolicy::kRoundRobinShifted}) {
          const StageDistribution dist(layout, inner, R, policy);
          const WindowScheduler sched(R, policy);
          for (U x = 0; x < (single_rank ? groups : 1); ++x) {
            for (int cut = 0; cut < (single_rank ? 1 : 3); ++cut) {
              const compqsim::pauli_orbit::GroupSchedule map(
                  it, (it.block_id(x, bpg - 1) << 10) | 7);
              std::vector<std::vector<U>> expected(R), direct(R);
              for (int r = 0; r < R; ++r) {
                direct[r].assign(static_cast<std::size_t>(dist.held_count(r)), ~U(0));
                stats.empty_shards += direct[r].empty();
              }
              for (U v = 0; v < groups;) {
                const U w = sched.candidate_count(groups - v);
                const auto window = sched.schedule(map.group_at(v), w)
                                        .prefix(cut == 0 ? w : cut == 1 ? 1 : 1 + (v + mask) % w);
                for (U g = window.first_group(); g < window.end_group(); ++g) {
                  const int r = window.executor(g);
                  for (U k = 0; k < bpg; ++k) {
                    const auto id = it.block_id(g, k);
                    REQUIRE(dist.holder(id) == r);
                    auto& dest = direct[static_cast<std::size_t>(r)].at(
                        static_cast<std::size_t>((g / static_cast<U>(R)) * bpg + k));
                    REQUIRE(dest == ~U(0));  // 直写下标在 rank 内无重复
                    dest = id;
                    expected[static_cast<std::size_t>(r)].push_back(id);
                    ++stats.visits;
                  }
                }
                v += window.group_count();
              }
              if (single_rank) {
                // 独立逆置换 oracle(不依赖生产恢复实现):访问序第 v 组
                // 在物理序中的下标为 group_at(v)。
                std::vector<U> restored(expected[0].size());
                for (U v = 0; v < groups; ++v) {
                  const U g = map.group_at(v);
                  for (U k = 0; k < bpg; ++k)
                    restored[g * bpg + k] = expected[0][v * bpg + k];
                }
                expected[0] = std::move(restored);
              }
              for (int r = 0; r < R; ++r) {
                REQUIRE(expected[static_cast<std::size_t>(r)].size() ==
                        direct[static_cast<std::size_t>(r)].size());
                for (U idx = 0; idx < direct[static_cast<std::size_t>(r)].size(); ++idx) {
                  CHECK(expected[static_cast<std::size_t>(r)][idx] ==
                        direct[static_cast<std::size_t>(r)][idx]);
                }
              }
              ++stats.cases;
              stats.xor_cases += x != 0;
            }
          }
        }
      }
    }
  }
  return stats;
}

}  // namespace

TEST_CASE("quality direct index: single-rank XOR visit order restores to physical",
          "[distribution]") {
  // 判据仅单卡成立:restore_group_order 只在 R=1 时存在非平凡置换。
  const auto stats = run_order_sweep(true);
  CHECK(stats.cases > 0);
  CHECK(stats.xor_cases > 0);
  CHECK(stats.visits > 0);
}

TEST_CASE("production executor_rank/local_ordinal match independent oracle",
          "[distribution]") {
  // Step 2 起切片下标由生产纯函数计算:此处以独立计数(逐组枚举先行同
  // executor 组数)为 oracle,直接调用生产函数逐项对照。
  for (int R : {1, 2, 3, 4, 5, 8}) {
    for (auto policy : {ExecutorPolicy::kRoundRobin, ExecutorPolicy::kRoundRobinShifted}) {
      const WindowScheduler scheduler(R, policy);
      const WindowSchedule window = scheduler.schedule(0, 64);
      for (std::uint64_t g = 0; g < 64; ++g) {
        const int rank = compqsim::executor_rank(g, R, policy);
        CHECK(rank == window.executor(g));
        std::uint64_t prior = 0;
        for (std::uint64_t h = 0; h < g; ++h)
          if (compqsim::executor_rank(h, R, policy) == rank) ++prior;
        CHECK(compqsim::local_ordinal(g, R) == prior);
      }
    }
  }
}

TEST_CASE("quality direct index: multi-rank visit restriction equals physical order",
          "[distribution]") {
  // 多卡判据:访问序限制到各 rank 后与物理直写一致(恢复函数在此为恒等,
  // 不得把 identity 当作置换证据);含空分片与非连续 inner、缩窗前缀。
  const auto stats = run_order_sweep(false);
  CHECK(stats.cases > 0);
  CHECK(stats.empty_shards > 0);
  CHECK(stats.visits > 0);
}

TEST_CASE("multi-rank within-group orbit alias is scheduled at every stage",
          "[distribution][alias]") {
  // b=12, inner={12}: flip bit 12 is the slot xor inside a group (the
  // partner block sits in the same group on the same rank), while flip
  // bit 13 crosses groups. The group-order trial must run for the
  // within-group partner at non-last stages too: an alias committed there
  // is reloaded by later stages exactly like single-rank group-order and
  // cross-card aliases (local reads retirement-gated, remote owners
  // fetched per stage), so the former last-stage-only gate only lost
  // coverage. Cross-group partners keep the cross-card path.
  const StateLayout layout(20, 12);
  const std::vector<std::uint32_t> inner{12};
  const compqsim::pauli_orbit::Mask within{std::uint64_t{1} << 12, 0, 0, true};
  const compqsim::pauli_orbit::Mask across{std::uint64_t{1} << 13, 0, 0, true};
  for (std::size_t stage = 0; stage < 3; ++stage) {
    const auto in = compqsim::pauli_orbit::stage_alias_schedule(
        layout, inner, within, stage, 3, 2);
    CHECK(in.group_order);
    CHECK_FALSE(in.cross_card);
    CHECK(in.group_xor == 0);
    CHECK(in.slot_xor == 1);
    const auto out = compqsim::pauli_orbit::stage_alias_schedule(
        layout, inner, across, stage, 3, 2);
    CHECK_FALSE(out.group_order);
    CHECK(out.cross_card);
    CHECK(out.group_xor != 0);
  }
  const auto single = compqsim::pauli_orbit::stage_alias_schedule(
      layout, inner, within, 0, 3, 1);
  CHECK(single.group_order);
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
