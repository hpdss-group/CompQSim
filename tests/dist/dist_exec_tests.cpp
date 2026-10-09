// 分布式执行正确性矩阵(np∈{1,2,4,8},一卡一 rank;ADR 0008 §11)。
// 覆盖:强制分片(小 b/g,num_blocks ≥ 2R、单组跨多 owner)、真实多卡
// 覆盖(group_count ≥ R 且各 rank 实际执行组数与计划精确一致)、随机电路
// 对照 CPU 独立参考、集体查询(norm/amplitudes/z_expectation)、缩窗不变性
// (极小窗口预算结果不变)、hipSZ 误差预算与 engage、空分片边界
// (num_blocks < R)。MQT 全语料对照在 hip_runtime_tests(经 simulate)与
// run_dist_checks 脚本(np 扫描)中覆盖。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include <compqsim/simulator.hpp>
#include "planner/execution_plan.hpp"
#include "planner/planner.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using C = std::complex<double>;

namespace {

constexpr double kBoundFp = 1e-10;  // Raw 路径实测标定(hipsz_runtime_tests 同口径)

struct World {
  int rank = 0;
  int size = 1;
};
World world() {
  const compqsim::ExecutionSessionInfo info = compqsim::execution_session_info();
  return World{info.rank, info.size};
}

// 分层伪随机电路(种子固定 → 各 rank 构造一致)。
Circuit layered_random_circuit(std::size_t n, unsigned layers, unsigned seed) {
  std::mt19937 rng(seed);
  CircuitBuilder builder(n);
  for (unsigned layer = 0; layer < layers; ++layer) {
    for (std::size_t q = 0; q < n; ++q) {
      switch (rng() % 4) {
        case 0:
          builder.h(static_cast<std::uint32_t>(q));
          break;
        case 1:
          builder.t(static_cast<std::uint32_t>(q));
          break;
        case 2:
          builder.rz(0.3 * static_cast<double>(rng() % 7),
                     static_cast<std::uint32_t>(q));
          break;
        default:
          break;
      }
    }
    for (std::size_t q = 0; q + 1 < n; q += 2) {
      const std::uint32_t a = static_cast<std::uint32_t>(q);
      const std::uint32_t b = static_cast<std::uint32_t>(q + 1);
      switch (rng() % 3) {
        case 0:
          builder.cnot(a, b);
          break;
        case 1:
          builder.cz(a, b);
          break;
        case 2:
          builder.swap(a, b);
          break;
      }
    }
  }
  return builder.build();
}

// 计划推导:rank r 应执行的组数(executor = group mod R)。
std::uint64_t expected_groups_for_rank(const Circuit& circuit, const Options& options,
                                       int rank, int size) {
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  std::uint64_t groups = 0;
  for (const auto& stage : p.stages) {
    const compqsim::BlockGroupIterator it(p.layout, stage.inner);
    for (std::uint64_t g = 0; g < it.group_count(); ++g) {
      if (static_cast<int>(g % static_cast<std::uint64_t>(size)) == rank) {
        ++groups;
      }
    }
  }
  return groups;
}

std::vector<std::uint64_t> all_indices(std::size_t n) {
  const std::uint64_t dim = std::uint64_t{1} << n;
  std::vector<std::uint64_t> indices(static_cast<std::size_t>(dim));
  for (std::uint64_t i = 0; i < dim; ++i) {
    indices[static_cast<std::size_t>(i)] = i;
  }
  return indices;
}

}  // namespace

TEST_CASE("forced-sharding random circuits match the cpu reference", "[dist][exec]") {
  const World w = world();
  // n=7..10,b=2..3:多块多组,单组跨多 owner;group_count ≥ 2R。
  const std::size_t configs[][2] = {{7, 2}, {8, 2}, {10, 3}};
  for (const auto& cfg : configs) {
    const std::size_t n = cfg[0], b = cfg[1];
    const Circuit circuit = layered_random_circuit(n, 5, 20261009u + n);
    Options options;
    options.block_qubits = b;
    options.group_qubits = b + 2;

    const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
    REQUIRE(p.layout.num_blocks() >= 2 * static_cast<std::uint64_t>(w.size));

    auto result = compqsim::simulate(circuit, options);
    const std::vector<C> got = result.amplitudes(all_indices(n));
    compqsim::test::require_amplitudes_close(got,
                                             compqsim::test::reference_statevector(circuit));
    CHECK(std::abs(result.norm() - 1.0) < 1e-9);
  }
}

TEST_CASE("every rank executes exactly its planned groups", "[dist][exec]") {
  const World w = world();
  const Circuit circuit = layered_random_circuit(9, 4, 424242u);
  Options options;
  options.block_qubits = 3;
  options.group_qubits = 5;  // num_blocks = 64,组数充足(group_count ≥ R)

  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  std::uint64_t total_groups = 0;
  std::uint64_t min_groups_per_stage = ~std::uint64_t{0};
  for (const auto& stage : p.stages) {
    const compqsim::BlockGroupIterator it(p.layout, stage.inner);
    total_groups += it.group_count();
    min_groups_per_stage = std::min(min_groups_per_stage, it.group_count());
  }
  // 真实多卡覆盖:至少一个 Stage 的组数 ≥ R(多 executor 并行执行)。
  CHECK(min_groups_per_stage >= static_cast<std::uint64_t>(w.size));

  auto result = compqsim::simulate(circuit, options);
  const auto& stats = result.stats();
  // 各 rank 实际执行组数与计划精确一致(executor = group mod R)。
  CHECK(stats.groups == expected_groups_for_rank(circuit, options, w.rank, w.size));
  CHECK(stats.groups >= 1);
}

TEST_CASE("collective queries agree with the reference", "[dist][query]") {
  const World w = world();
  const Circuit circuit = layered_random_circuit(8, 4, 777u);
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;

  auto result = compqsim::simulate(circuit, options);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);

  // norm:全局汇总平方模后开方一次。
  CHECK(std::abs(result.norm() - 1.0) < 1e-9);
  // 单点/批量振幅与概率。
  const C a5 = result.amplitude(5);
  CHECK(std::abs(a5 - want[5]) < 1e-9);
  CHECK(std::abs(result.probability(5) - std::norm(want[5])) < 1e-9);
  const std::vector<C> got = result.amplitudes(all_indices(8));
  compqsim::test::require_amplitudes_close(got, want);
  // Pauli-Z 串期望:对照参考逐点求和。
  double z_ref = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const int parity = (__builtin_parityll(static_cast<std::uint64_t>(i) & 0b1001) != 0);
    z_ref += (parity ? -1.0 : 1.0) * std::norm(want[i]);
  }
  CHECK(std::abs(result.z_expectation({0, 3}) - z_ref) < 1e-9);
}

TEST_CASE("tiny window budget preserves results", "[dist][window]") {
  const Circuit circuit = layered_random_circuit(8, 3, 31337u);
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;
  options.window_host_budget_mb = 1;  // 强制缩窗(单组可容纳)

  auto result = compqsim::simulate(circuit, options);
  compqsim::test::require_amplitudes_close(result.amplitudes(all_indices(8)),
                                           compqsim::test::reference_statevector(circuit));
}

#if COMPQSIM_TESTS_WITH_HIPSZ
TEST_CASE("hipsz engages within the error budget across ranks", "[dist][hipsz]") {
  const Circuit circuit = layered_random_circuit(14, 4, 991u);
  Options options;
  options.block_qubits = 10;
  options.group_qubits = 12;
  options.codec = "hipsz";
  options.abs_error_bound = 1e-6;

  auto result = compqsim::simulate(circuit, options);
  const auto& stats = result.stats();
  CHECK(stats.encode_calls_hipsz > 0);   // 真实压缩路径
  CHECK(stats.raw_fallbacks < stats.blocks_encoded);  // 非全回退

  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = result.amplitudes(all_indices(14));
  double sum_eb = 0.0;
  for (const double eb : stats.encode_round_error_bounds) {
    sum_eb += eb;
  }
  const double bound = sum_eb * std::sqrt(2.0 * static_cast<double>(std::uint64_t{1} << 14));
  // 误差预算:‖ψ−ψ_ref‖₂ ≤ Σ ε_r √(2N) + bound_fp。
  double err2 = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double dre = got[i].real() - want[i].real();
    const double dim = got[i].imag() - want[i].imag();
    err2 += dre * dre + dim * dim;
  }
  CHECK(std::sqrt(err2) <= bound + kBoundFp);
  CHECK(std::abs(result.norm() - 1.0) <= bound + kBoundFp);
}
#endif

TEST_CASE("empty shard boundary: blocks fewer than ranks", "[dist][boundary]") {
  const World w = world();
  // n=3, b=2 → 2 块;R>2 时高号 rank 空分片(合法)。
  const Circuit circuit = CircuitBuilder(3).h(0).cnot(0, 1).t(2).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 3;

  auto result = compqsim::simulate(circuit, options);
  const std::vector<C> got = result.amplitudes(all_indices(3));
  compqsim::test::require_amplitudes_close(got,
                                           compqsim::test::reference_statevector(circuit));
  CHECK(std::abs(result.norm() - 1.0) < 1e-9);
}

TEST_CASE("single group window boundary", "[dist][boundary]") {
  const World w = world();
  // b = n(单块)且 g = n → 每 Stage 恰一组:窗口恒为单组。
  const Circuit circuit = CircuitBuilder(4).h(0).cnot(0, 3).t(1).build();
  Options options;  // 默认 b=min(n,16)=n → 单块单组

  auto result = compqsim::simulate(circuit, options);
  compqsim::test::require_amplitudes_close(result.amplitudes(all_indices(4)),
                                           compqsim::test::reference_statevector(circuit));
  CHECK(result.stats().groups == expected_groups_for_rank(circuit, options, w.rank, w.size));
}
