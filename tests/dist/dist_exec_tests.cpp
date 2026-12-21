// 分布式执行正确性矩阵(np∈{1,2,4,8},一卡一 rank)。
// 覆盖:强制分片(小 b/g,num_blocks ≥ 2R、单组跨多 owner)、真实多卡
// 覆盖(group_count ≥ R 且各 rank 实际执行组数与计划精确一致)、随机电路
// 对照 CPU 独立参考、集体查询(norm/amplitudes/z_expectation)、预算启用
// 等价性(极小窗口预算结果不变)、hipSZ 误差预算与 engage、空分片边界
// (num_blocks < R)。MQT 全语料对照在 hip_runtime_tests(经 simulate)与
// frontend_corpus_mqt(前端+金值)中覆盖;24q 档见本文件 [mqt24] 用例。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <utility>
#include <unistd.h>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_builder.hpp>
#include <compqsim/circuit_validation.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/options.hpp>
#include <compqsim/qasm.hpp>
#include <compqsim/simulator.hpp>
#include "planner/circuit_simplifier.hpp"
#include "planner/execution_plan.hpp"
#include "planner/planner.hpp"
#include "communication/mpi_session.hpp"
#include "compression/envelope_format.hpp"
#include "core/errors.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/result_parts.hpp"
#include "runtime/runtime.hpp"
#include "runtime/simulate_internal.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "support/index_helpers.hpp"
#include "support/reference_sim.hpp"
#include "support/sha256.hpp"
#include "backend/execution_context.hpp"
#include "communication/mpi_exchange.hpp"
#include "runtime/memory_payload_port.hpp"
#include "memory/device_allocator.hpp"
#include "runtime/device_binding.hpp"
#include "support/block_fixture.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::Options;
using C = std::complex<double>;

namespace {

struct World {
  int rank = 0;
  int size = 1;
  int node_count = 1;
};
World world() {
  const compqsim::ExecutionSessionInfo info = compqsim::execution_session_info();
  return World{info.rank, info.size, info.node_count};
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

// simulate() 实际消费的电路:与生产入口一致的语义化简结果。
Circuit effective_circuit(const Circuit& circuit, const Options&) {
  const auto simplified = compqsim::simplify_circuit(circuit);
  return simplified ? *simplified : circuit;
}

// 计划推导:全部组数(M4 起统计为全局归约口径)。executor = group mod R
// 且驱动强制每块 exactly-once —— 总数吻合即每组恰执行一次;某 Stage 的
// 组数 ≥ R 时,鸽笼保证 ≥R 个 executor 各实际执行。
std::uint64_t expected_groups_total(const Circuit& circuit, const Options& options) {
  const compqsim::ExecutionPlan p =
      compqsim::plan(effective_circuit(circuit, options), options, world().size);
  std::uint64_t groups = 0;
  for (const auto& stage : p.stages) {
    const compqsim::BlockGroupIterator it(p.layout, stage.inner);
    groups += it.group_count();
  }
  return groups;
}

}  // namespace

TEST_CASE("alternate deterministic executor policy yields identical results", "[dist][exec]") {
  // 计算与固定调度公式解耦的证据:以 kRoundRobinShifted((group+1) mod R,
  // 同为窗口内排列)走同一条模拟路径,结果与默认策略位级一致 —— 同一
  // 计划下每组的门序列不变,executor 只决定计算发生的 rank。
  const World w = world();
  const Circuit circuit = layered_random_circuit(9, 4, 919191u);
  Options options;
  options.codec = "raw";
  options.block_qubits = 3;
  options.group_qubits = 5;

  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options, w.size);
  REQUIRE(p.layout.num_blocks() >= 2 * static_cast<std::uint64_t>(w.size));

  auto baseline = compqsim::simulate(circuit, options);
  auto shifted = compqsim::detail::simulate_spmd(
      circuit, options, compqsim::ExecutorPolicy::kRoundRobinShifted);

  // 控制腿(防“策略参数被静默忽略”):在本测试的 R 与组数下,两种策略
  // 必须产生实质不同的 executor 分配 —— 若无差异,上面的位级一致断言对
  // “simulate_spmd 丢弃 policy 参数”不敏感。R==1 时两策略恒同(合法),
  // 控制腿自报告跳过。传播侧证据由 simulate_spmd 契约构建的策略一致性
  // 检查承担(MIN==MAX)。
  if (w.size >= 2) {
    const std::uint64_t groups = expected_groups_total(circuit, options);
    const compqsim::WindowScheduler def(static_cast<int>(w.size),
                                        compqsim::ExecutorPolicy::kRoundRobin);
    const compqsim::WindowScheduler alt(static_cast<int>(w.size),
                                        compqsim::ExecutorPolicy::kRoundRobinShifted);
    const auto def_sched =
        compqsim::ordinary_stage_schedule(groups, static_cast<int>(w.size),
                                          compqsim::ExecutorPolicy::kRoundRobin);
    const auto alt_sched =
        compqsim::ordinary_stage_schedule(groups, static_cast<int>(w.size),
                                          compqsim::ExecutorPolicy::kRoundRobinShifted);
    const compqsim::WindowSchedule def_window = def.schedule(def_sched, 0, groups);
    const compqsim::WindowSchedule alt_window = alt.schedule(alt_sched, 0, groups);
    bool any_differs = false;
    for (std::uint64_t g = 0; g < groups && !any_differs; ++g) {
      any_differs = def_window.executor(g) != alt_window.executor(g);
    }
    REQUIRE(any_differs);
  }

  // 位级一致:逐振幅 ==(不经容差;两路径每组浮点序列相同)。
  const auto indices = compqsim::test::all_indices(9);
  const auto a = baseline.amplitudes(indices);
  const auto b = shifted.amplitudes(indices);
  REQUIRE(a.size() == b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    CHECK(a[i] == b[i]);
  }
  CHECK(baseline.norm() == shifted.norm());
  CHECK(baseline.stats().attempted_groups == expected_groups_total(circuit, options));
  CHECK(shifted.stats().attempted_groups == expected_groups_total(circuit, options));
  compqsim::test::require_fp32_amplitudes_close(
      b, compqsim::test::reference_statevector(circuit),
      compqsim::test::fp32_tolerance(circuit.ops.size()));
}

TEST_CASE("forced-sharding random circuits match the cpu reference", "[dist][exec]") {
  const World w = world();
  // n=7..10,b=2..3:多块多组,单组跨多 owner;group_count ≥ 2R。
  const std::size_t configs[][2] = {{7, 2}, {8, 2}, {10, 3}};
  for (const auto& cfg : configs) {
    const std::size_t n = cfg[0], b = cfg[1];
    const Circuit circuit = layered_random_circuit(n, 5, 20261009u + n);
    Options options;
    options.codec = "raw";
    options.block_qubits = b;
    options.group_qubits = b + 2;

    const compqsim::ExecutionPlan p = compqsim::plan(circuit, options, w.size);
    REQUIRE(p.layout.num_blocks() >= 2 * static_cast<std::uint64_t>(w.size));

    auto result = compqsim::simulate(circuit, options);
    const std::vector<C> got = result.amplitudes(compqsim::test::all_indices(n));
    compqsim::test::require_fp32_amplitudes_close(
        got, compqsim::test::reference_statevector(circuit),
        compqsim::test::fp32_tolerance(circuit.ops.size()));
    CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
  }
}

TEST_CASE("execution covers each planned group exactly once with exact results",
          "[dist][exec]") {
  // 三个独立证据,任一构建(含普通 Release)都完整:
  //  ① 完整小态 vs 独立参考(数值正确性,不依赖统计构建);
  //  ② 全局逐组恰一次:COMPQSIM_RUNTIME_TRACE 的 EXEC 事件给出每 rank
  //    真实执行的 (stage,group) 集合,按计划枚举全部组 id 建指示向量,
  //    span 求和归约后每个 id 恰为 1 —— 0=遗漏,>1=跨 rank 重复;
  //    不复刻 executor 分配公式(与实现解耦);
  //  ③ 至少一个 Stage 组数 ≥ R(多 executor 真实并行)。
  const World w = world();
  const Circuit circuit = layered_random_circuit(9, 4, 424242u);
  Options options;
  options.codec = "raw";
  options.block_qubits = 3;
  options.group_qubits = 5;  // num_blocks = 64,组数充足(group_count ≥ R)

  const compqsim::ExecutionPlan p =
      compqsim::plan(effective_circuit(circuit, options), options, w.size);
  std::uint64_t total_groups = 0;
  std::uint64_t min_groups_per_stage = ~std::uint64_t{0};
  std::vector<std::uint64_t> stage_base;  // 每 Stage 组 id 的起始偏移
  for (const auto& stage : p.stages) {
    const compqsim::BlockGroupIterator it(p.layout, stage.inner);
    stage_base.push_back(total_groups);
    total_groups += it.group_count();
    min_groups_per_stage = std::min(min_groups_per_stage, it.group_count());
  }
  // 真实多卡覆盖:至少一个 Stage 的组数 ≥ R(多 executor 并行执行)。
  CHECK(min_groups_per_stage >= static_cast<std::uint64_t>(w.size));

  const std::string trace_path =
      "/tmp/compqsim_trace_exactonce_r" + std::to_string(w.rank);
  std::remove(trace_path.c_str());
  ::setenv("COMPQSIM_RUNTIME_TRACE", trace_path.c_str(), 1);
  auto result = compqsim::simulate(circuit, options);
  ::unsetenv("COMPQSIM_RUNTIME_TRACE");

  // ① 数值:全态对照独立参考。
  compqsim::test::require_fp32_amplitudes_close(
      result.amplitudes(compqsim::test::all_indices(9)),
      compqsim::test::reference_statevector(circuit),
      compqsim::test::fp32_tolerance(circuit.ops.size()));

  // ② 全局恰一次:本 rank EXEC 集合 → 指示向量;span 归约后全 1。
  std::vector<std::uint64_t> executed(static_cast<std::size_t>(total_groups), 0);
  std::size_t local_events = 0;
  {
    std::ifstream in(trace_path);
    std::string line;
    while (std::getline(in, line)) {
      std::size_t stage = 0, group = 0;
      if (std::sscanf(line.c_str(), "EXEC stage=%zu group=%zu", &stage, &group) != 2) {
        continue;
      }
      REQUIRE(stage < stage_base.size());
      const std::uint64_t id = stage_base[stage] + group;
      REQUIRE(id < total_groups);                            // 执行集合 ⊆ 计划
      REQUIRE(executed[static_cast<std::size_t>(id)] == 0);  // 本 rank 无重复
      executed[static_cast<std::size_t>(id)] = 1;
      ++local_events;
    }
  }
  REQUIRE(local_events >= 1);  // 每 rank 都实际执行(组数 ≥ R 时)
  compqsim::communication::allreduce_sum_u64_span(executed.data(), executed.size());
  for (const std::uint64_t count : executed) {
    REQUIRE(count == 1);  // 0 = 遗漏;>1 = 跨 rank 重复
  }
#if COMPQSIM_PROFILING
  // ③(统计构建追加)全局执行组数与计划精确一致(与 ② 独立互证)。
  CHECK(result.stats().groups == total_groups);
#endif
  std::remove(trace_path.c_str());
}

#if COMPQSIM_PROFILING
TEST_CASE("profiling host transient peak is sampled from the host ledger", "[dist][profiling]") {
  const Circuit circuit = layered_random_circuit(8, 3, 13579u);
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  auto result = compqsim::simulate(circuit, options);
  CHECK(result.stats().performance_collected);
  CHECK(result.stats().host_peak_transient_bytes > 0);
  CHECK(std::abs(result.norm() - 1.0) <=
        compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
  // A second run with a different block size resets the ledger peak at its
  // own assembly point and still records a positive sampled maximum.
  Options wider = options;
  wider.block_qubits = 3;
  wider.group_qubits = 5;
  auto second = compqsim::simulate(circuit, wider);
  CHECK(second.stats().host_peak_transient_bytes > 0);
  CHECK(std::abs(second.norm() - 1.0) <=
        compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
}
#endif

TEST_CASE("raw stage storage is global without a storage reduction",
          "[dist][raw][storage]") {
  // Raw stages always rewrite the complete state with fixed-length blocks.
  // The global stored-byte figure must therefore match the complete packet
  // reported by storage_summary() without a separate reduction.
  const Circuit circuit = layered_random_circuit(7, 3, 90210u);
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;

  auto result = compqsim::simulate(circuit, options);
  const auto storage = result.storage_summary();
  const auto& stages = result.stats().stage_storage;
  REQUIRE_FALSE(stages.empty());
  CHECK(storage.raw_blocks == storage.block_count);
  CHECK(storage.state_metadata_bytes == 0);
  const std::uint64_t expected = storage.raw_state_bytes +
      compqsim::compression::kEnvelopePrefixSize * storage.block_count;
  CHECK(storage.serialized_state_bytes == expected);
  for (const auto& stage : stages) {
    CHECK(stage.raw_bytes == storage.raw_state_bytes);
    CHECK(stage.stored_bytes == expected);
  }
  CHECK(stages.back().stored_bytes == storage.serialized_state_bytes);
}

TEST_CASE("collective queries agree with the reference", "[dist][query]") {
  const World w = world();
  const Circuit circuit = layered_random_circuit(8, 4, 777u);
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;

  auto result = compqsim::simulate(circuit, options);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);

  // norm:全局汇总平方模后开方一次。
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
  // 单点/批量振幅与概率。
  const C a5 = result.amplitude(5);
  CHECK(std::abs(a5 - want[5]) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
  CHECK(std::abs(result.probability(5) - std::norm(want[5])) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
  const std::vector<C> got = result.amplitudes(compqsim::test::all_indices(8));
  compqsim::test::require_fp32_amplitudes_close(
      got, want, compqsim::test::fp32_tolerance(circuit.ops.size()));
  // Pauli-Z 串期望:对照参考逐点求和。
  double z_ref = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const int parity = (__builtin_parityll(static_cast<std::uint64_t>(i) & 0b1001) != 0);
    z_ref += (parity ? -1.0 : 1.0) * std::norm(want[i]);
  }
  CHECK(std::abs(result.z_expectation({0, 3}) - z_ref) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
#if COMPQSIM_PROFILING
  // stats() root 本地读取契约(统计专项):读取经归约缓存本地返回,不触发
  // 集体 —— 若退化为集体,本用例在 np>=2 下挂起/超时即失败。
  const auto& st = result.stats();
  CHECK(st.stages >= 1);
#endif
}

TEST_CASE("amplitude fetch is bit-exact across np (owner decode + bcast)", "[dist][query]") {
  // X(1);Z(1):index 3 的振幅经 Z 乘 -1 得精确 -0.0。取块为 owner 解码 +
  // 振幅 Bcast(不经求和算术)—— 任何 np 下位模式必须一致;若实现退化为
  // 求和归约(np>=2 时 +0.0 + -0.0 = +0.0),signbit 断言在此失败。
  const Circuit circuit = CircuitBuilder(2).x(1).z(1).build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 1;  // 2 块;index 3 属块 1(owner = 1 mod R)
  options.group_qubits = 2;

  auto result = compqsim::simulate(circuit, options);
  const C a3 = result.amplitude(3);
  CHECK(a3.real() == 0.0);
  CHECK(std::signbit(a3.real()));
  CHECK_FALSE(std::signbit(result.amplitude(1).real()));  // 对照:+0.0 保持
}

TEST_CASE("window budget activation preserves results across ranks (np>=2)",
          "[dist][window]") {
  // 集体准入增量(np≥2):非零预算走足迹 + Allreduce 集体准入,结果仍与
  // 独立参考一致。np=1 的预算启用等价性(逐字节)由 hip_runtime 两腿
  // (Raw窗口预算夹具,support/window_budget_case.hpp)承载,此处不重复。
  // 注:本用例不触发部分缩窗(0 < admitted < candidate)——该状态在当前
  // 运行时结构不可达,见 tests/COVERAGE.md"窗口准入缩窗不可达"条目。
  const World w = world();
  if (w.size < 2) {
    return;
  }
  const Circuit circuit = layered_random_circuit(8, 3, 31337u);
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  options.window_host_budget_mb = 1;  // 启用准入路径(足印 ≪ 预算,不缩窗)

  auto result = compqsim::simulate(circuit, options);
  compqsim::test::require_fp32_amplitudes_close(
      result.amplitudes(compqsim::test::all_indices(8)),
      compqsim::test::reference_statevector(circuit),
      compqsim::test::fp32_tolerance(circuit.ops.size()));
}

TEST_CASE("admission participation mismatch rejects every rank at startup (np>=2)",
          "[dist][admission][startup]") {
  // P0 regression: one rank with both budgets off used to skip the admission
  // collectives while a budgeted peer entered MIN/AND, desynchronizing the
  // collective sequence. The participation flag now rides the startup
  // digest, so simulate() throws the same UniformConfigError on every rank
  // before any exchange; the test timeout turns a hang into a failure.
  const World w = world();
  if (w.size < 2) return;
#if COMPQSIM_CONTRACT_CHECKS
  // 契约构建恒参与准入集体(admission_participates 在 contract=true 时恒真),
  // 两 rank 的参与位与摘要必然一致,负例前提不成立——该拒绝只在正式构建
  // (参与位随预算分化)有意义,与 HEAD 的参与位设计一致。
  return;
#endif
  const Circuit circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  const auto expect_digest_mismatch = [&](const Options& local) {
    bool threw = false;
    std::string message;
    try {
      auto result = compqsim::simulate(circuit, local);
      (void)result;
    } catch (const compqsim::UniformConfigError& error) {
      threw = true;
      message = error.what();
    } catch (const std::exception& error) {
      FAIL("non-uniform startup failure: " << error.what());
    }
    REQUIRE(threw);
    CHECK(message.find("digest mismatch") != std::string::npos);
    // 精确比对:rank0 的错误文本广播到全员后逐字节相等(所有 rank 的
    // 本地文本必须与参考文本完全相同,而非仅非空)。
    std::vector<std::byte> reference;
    if (w.rank == 0)
      reference.assign(reinterpret_cast<const std::byte*>(message.data()),
                       reinterpret_cast<const std::byte*>(message.data() + message.size()));
    compqsim::communication::broadcast_bytes(reference, 0);
    const std::string expected(reinterpret_cast<const char*>(reference.data()),
                               reference.size());
    CHECK(message == expected);
    CHECK(compqsim::communication::allreduce_and(message == expected));
  };
  {
    Options local;
    local.codec = "raw";
    local.block_qubits = 2;
    local.group_qubits = 4;
    if (w.rank == 1) local.window_host_budget_mb = 1;
    expect_digest_mismatch(local);
  }
  {
    Options local;
    local.codec = "raw";
    local.block_qubits = 2;
    local.group_qubits = 4;
    if (w.rank == 1) local.host_memory_budget_mb = 4096;
    expect_digest_mismatch(local);
  }
  // Session stays reusable after the rejected startups.
  {
    Options local;
    local.codec = "raw";
    local.block_qubits = 2;
    local.group_qubits = 4;
    auto result = compqsim::simulate(circuit, local);
    CHECK(std::abs(result.norm() - 1.0) <=
          compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
  }
}

TEST_CASE("heterogeneous budget kinds still participate together (np>=2)",
          "[dist][admission]") {
  // Rank-local amounts and kinds may differ (rank 0 host-only, rank 1
  // window-only); participation agrees, so both ranks enter the same
  // MIN/AND sequence and the run completes.
  const World w = world();
  if (w.size < 2) return;
  const Circuit circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options local;
  local.codec = "raw";
  local.block_qubits = 2;
  local.group_qubits = 4;
  if (w.rank == 0) {
    local.host_memory_budget_mb = 4096;
  } else {
    local.window_host_budget_mb = 1;
  }
  auto result = compqsim::simulate(circuit, local);
  compqsim::test::require_fp32_amplitudes_close(
      result.amplitudes(compqsim::test::all_indices(6)),
      compqsim::test::reference_statevector(circuit),
      compqsim::test::fp32_tolerance(circuit.ops.size()));
}

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
TEST_CASE("dual-bank windows receive together even on ranks skipping zero groups",
          "[dist][window][ipc][prefetch]") {
  namespace comm = compqsim::communication;
  const auto info = compqsim::execution_session_info();
  if (info.size < 2 || info.size > 8) return;

  // Keep the real MPI exchange and observe whether publication advances
  // between begin and complete. Make the first poll miss deterministically,
  // irrespective of how fast a peer or GPU happens to be.
  struct ObservedExchange final : comm::BlockExchange {
    comm::MpiBlockExchange& mpi;
    const compqsim::RunStats& stats;
    unsigned started = 0, deferred = 0;
    std::uint64_t last_begin = 0;
    bool saw_lookahead = false;
    ObservedExchange(comm::MpiBlockExchange& m, const compqsim::RunStats& s)
        : mpi(m), stats(s) {}
    int rank() const override { return mpi.rank(); }
    int size() const override { return mpi.size(); }
    comm::ExchangeOperation begin(std::vector<comm::OutboundBlocks> out) override {
      struct Op final : comm::ExchangeOperation::Impl {
        comm::ExchangeOperation op;
        ObservedExchange& owner;
        std::uint64_t before;
        bool first = true;
        Op(comm::ExchangeOperation inner, ObservedExchange& e)
            : op(std::move(inner)), owner(e), before(e.stats.attempted_groups) {}
        bool poll() override { return !std::exchange(first, false) && op.poll(); }
        bool complete_may_block() const override { return op.complete_may_block(); }
        std::vector<compqsim::compression::CompressedBlock> complete() override {
          if (owner.stats.attempted_groups != before) ++owner.deferred;
          auto received = op.complete();
          finished = true;
          return received;
        }
        void abandon() override {}  // The inner operation owns all resources.
      };
      // The first two exchanges of a prefetching stage both start before
      // its first publication. A synchronous, no-lookahead loop cannot pass.
      if (started && last_begin == stats.attempted_groups) saw_lookahead = true;
      last_begin = stats.attempted_groups;
      ++started;
      return comm::ExchangeOperation::make(std::make_unique<Op>(mpi.begin(std::move(out)), *this));
    }
  };

  // Only the first group starts nonzero. H(12) then populates a later
  // window, and the last H(8) cancels the first by interference.
  const auto circuit = CircuitBuilder(14).h(8).h(12).h(9).h(8).build();
  Options options;
  options.device_id = compqsim::resolve_device_id(
      -1, compqsim::available_device_count(), info.local_rank);
  options.codec = "native";
  options.block_qubits = 8;
  options.group_qubits = 9;
  auto plan = compqsim::plan(circuit, options, info.size);
  plan.config.workspace = compqsim::WorkspaceMode::kPipeline;
  plan.config.alias_mode = compqsim::AliasMode::kOff;
  for (auto& decision : plan.stage_decisions) {
    const auto count = decision.schedule.group_count;
    decision = {};
    decision.schedule = compqsim::ordinary_stage_schedule(
        count, info.size, compqsim::ExecutorPolicy::kRoundRobin);
  }

  const compqsim::compression::RuntimeSwitches switches{};
  auto context = compqsim::create_execution_context(options, plan, {}, switches, info.size);
  REQUIRE(context->stage_pipeline_enabled());
  const auto id = comm::allocate_run_id();
  compqsim::CompressedState state(plan.layout, info.rank, info.size, id);
  compqsim::initialize_state(state, options, *context);
  comm::ExchangeConfig config;
  config.device_id = options.device_id;
  compqsim::runtime::MemoryPayloadPort port;
  comm::MpiBlockExchange mpi(config, port);
  ObservedExchange exchange(mpi, context->stats());
  auto distribution = compqsim::execute_distributed(
      plan, state, options, *context, exchange, compqsim::WindowScheduler(info.size), switches);
  const auto& stats = context->stats();
  REQUIRE(stats.compression_trials.size() == plan.stages.size());
  for (const auto& trial : stats.compression_trials) CHECK_FALSE(trial.exact);
  CHECK(exchange.started > plan.stages.size());
  if (info.node_count == 1 &&
      comm::allreduce_and(mpi.ipc_peer_count() == static_cast<std::size_t>(info.size - 1)))
    CHECK(comm::allreduce_max_u64(mpi.ipc_packets_sent()) > 0);
#if COMPQSIM_CONTRACT_CHECKS
  CHECK(exchange.deferred > 0);
#else
  CHECK(exchange.saw_lookahead);
  CHECK(exchange.deferred == 0);
#endif
  auto result = compqsim::detail::make_simulation_result(
      {std::move(state), std::move(distribution), 0., stats, options, id});
  // Native compression may change individual amplitudes. Check the entire
  // state against the analytical support, including the cancellation at q8.
  const auto got = result.amplitudes(compqsim::test::all_indices(14));
  REQUIRE(got.size() == (1u << 14));
  C overlap{};
  double error_sq = 0.;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double expected = (i & ~std::size_t{(1u << 9) | (1u << 12)}) ? 0. : 0.5;
    overlap += expected * got[i];
    error_sq += std::norm(got[i] - expected);
  }
  CHECK(1. - std::abs(1. - std::norm(overlap)) >= options.fidelity_target());
  CHECK(error_sq <= options.fidelity_error_budget);
}

TEST_CASE("compressed exchange preserves raw H and complete packets across ranks (np>=2)",
          "[dist][fidelity]") {
  const World w = world();
  if (w.size < 2) return;
  const Circuit circuit = layered_random_circuit(14, 4, 991u);
  const auto want = compqsim::test::reference_statevector(circuit);
  const auto indices = compqsim::test::all_indices(14);
  Options options;
  options.codec = "native";  // Keep the smaller-block native compression regression.
  options.fidelity_strategy = compqsim::FidelityStrategy::kRss;
  options.fidelity_layout = compqsim::FidelityLayout::kPlanar;
  options.block_qubits = 10; options.group_qubits = 12;
  auto result = compqsim::simulate(circuit, options);
  const auto got = result.amplitudes(indices);
  REQUIRE(got.size() == want.size());
  std::complex<long double> overlap{};
  for (std::size_t i = 0; i < got.size(); ++i) {
    REQUIRE(std::isfinite(got[i].real()));
    REQUIRE(std::isfinite(got[i].imag()));
    overlap += std::conj(std::complex<long double>(want[i].real(), want[i].imag())) *
               std::complex<long double>(got[i].real(), got[i].imag());
  }
  CHECK(1.0L - std::abs(1.0L - std::norm(overlap)) >= options.fidelity_target());
  REQUIRE(result.stats().native_compress_calls > 0);
  const auto storage = result.storage_summary();
  CHECK(storage.raw_state_bytes == (std::uint64_t{8} << 14));
  CHECK(storage.serialized_state_bytes == storage.payload_bytes +
      20 * (storage.raw_blocks + storage.zero_blocks + storage.template_blocks) +
      28 * (storage.generic_blocks + storage.real_blocks) +
      41 * storage.alias_blocks + storage.state_metadata_bytes);
  REQUIRE_FALSE(result.stats().compression_trials.empty());
  CHECK(storage.serialized_state_bytes == result.stats().compression_trials.back().stored_bytes);
#if COMPQSIM_PROFILING
  CHECK(result.stats().encode_calls_lossy > 0);
#endif
}
#endif

TEST_CASE("persistent concentration beyond every completable path is rejected",
          "[dist][admission]") {
  // ③容量集中:少组多 rank(8 块 × 4 MiB,inner=2 ⇒ 仅 2 个组)时
  // executor 发布使全部状态集中于 2 个 rank。Host 21 MiB 先容纳
  // 4 个 pinned 槽(16 MiB)、初始化 seed(4 MiB)及元数据,避免提前
  // 拒绝上下文。np=4 时设备 26 MiB 扣除工作集 16 MiB 与源分片
  // 8 MiB 后剩 2 MiB;Host 扣除 pinned 后仅余不足 5 MiB,不足以
  // 容纳 16 MiB 输出组的持久增量及交换 → 集体一致明确拒绝
  //(UniformConfigError,普通异常路径,不挂起/不 Abort)。
  // np ≤ 2 时组数 ≥ rank 数,无集中(每 rank 恰一组,占用不增),紧
  // 预算路径不触发 —— 仅在 np ≥ 4 断言拒绝;所有 np 断言放开预算正常。
  const World w = world();
  const Circuit circuit = layered_random_circuit(22, 3, 777u);

  if (w.size >= 4) {
    Options tight;
    tight.codec = "raw";
    tight.block_qubits = 19;
    tight.group_qubits = 21;
    tight.device_memory_budget_mb = 26;
    tight.host_memory_budget_mb = 21;
    bool rejected_at_window = false;
    try {
      auto result = compqsim::simulate(circuit, tight);
    } catch (const compqsim::UniformConfigError& error) {
      rejected_at_window = true;
      CHECK(std::string(error.what()).find(
                "window admission: a single group is inadmissible") != std::string::npos);
    }
    REQUIRE(rejected_at_window);
  }

  Options open;

  open.codec = "raw";
  open.block_qubits = 19;
  open.group_qubits = 21;
  auto result = compqsim::simulate(circuit, open);
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
}

TEST_CASE("oversized circuit returns planner width error before simplification",
          "[dist][config]") {
  // 64 位电路通过公共校验(声明上限 2^32)但超出 Planner 的 63 位上限:
  // 生产入口必须在化简前给出原规划配置错误,化简器不得先按位宽分配
  // O(n) 状态(2^32 位声明时将是 GB 级分配)。
  const Circuit circuit = CircuitBuilder(64).h(0).build();
  REQUIRE_NOTHROW(compqsim::validate_circuit(circuit));
  const Options options;
  bool rejected = false;
  try {
    auto result = compqsim::simulate(circuit, options);
  } catch (const compqsim::UniformConfigError& error) {
    rejected = true;
    CHECK(std::string(error.what()).find("num_qubits must be in [1, 63], got 64") !=
          std::string::npos);
  }
  REQUIRE(rejected);
}

TEST_CASE("empty shard boundary: blocks fewer than ranks", "[dist][boundary]") {
  const World w = world();
  // n=3, b=2 → 2 块;R>2 时高号 rank 空分片(合法)。
  const Circuit circuit = CircuitBuilder(3).h(0).cnot(0, 1).t(2).build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 3;

  auto result = compqsim::simulate(circuit, options);
  const std::vector<C> got = result.amplitudes(compqsim::test::all_indices(3));
  compqsim::test::require_fp32_amplitudes_close(
      got, compqsim::test::reference_statevector(circuit),
      compqsim::test::fp32_tolerance(circuit.ops.size()));
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
}

TEST_CASE("single group window boundary", "[dist][boundary]") {
  const World w = world();
  // b = n(单块)且 g = n → 每 Stage 恰一组:窗口恒为单组。
  const Circuit circuit = CircuitBuilder(4).h(0).cnot(0, 3).t(1).build();
  Options options;  // 默认 b=min(n,16)=n → 单块单组
  options.codec = "raw";

  auto result = compqsim::simulate(circuit, options);
  compqsim::test::require_fp32_amplitudes_close(
      result.amplitudes(compqsim::test::all_indices(4)),
      compqsim::test::reference_statevector(circuit),
      compqsim::test::fp32_tolerance(circuit.ops.size()));
#if COMPQSIM_PROFILING
  CHECK(result.stats().groups == expected_groups_total(circuit, options));
#endif
}

TEST_CASE("Sparse batch preserves scalar results, query order, duplicates and last block cache",
          "[dist][query][parallel-read]") {
  const auto w = world();
  CircuitBuilder cb(10);
  for (unsigned q = 0; q < 10; ++q) cb.h(q).p(.11 * (q + 1), q);
  auto c = cb.build();
  c.global_phase = -.412;
  for (bool quota : {false, true}) {
    Options o;
    o.codec = "raw";
    o.block_qubits = 4;
    o.group_qubits = 6;
    if (quota && w.rank == 0) o.device_memory_budget_mb = 4096;
    auto result = compqsim::simulate(c, o);
    const auto first = result.amplitude(7);
    for (const auto& indices : {std::vector<std::uint64_t>{963, 7, 18, 17, 7, 525, 30, 18, 169},
                                std::vector<std::uint64_t>{7, 17, 22, 523, 524, 534, 963, 964},
                                std::vector<std::uint64_t>{9, 8, 9, 7}}) {
      const auto out = result.amplitudes(indices);
      REQUIRE(out.size() == indices.size());
      for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto expected = result.amplitude(indices[i]);
        CHECK(out[i] == expected);
        CHECK(std::signbit(out[i].real()) == std::signbit(expected.real()));
        CHECK(std::signbit(out[i].imag()) == std::signbit(expected.imag()));
      }
    }
    CHECK(result.amplitude(7) == first);
  }
}

TEST_CASE("result batch and z-expectation boundaries", "[dist][query]") {
  // Result 查询边界(普通构建可见;越界/重复 z qubit 由实现抛
  // std::invalid_argument,空批次为合法空结果)。
  const Circuit circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  auto result = compqsim::simulate(circuit, options);

  // 空批次:合法,返回空(不是错误)。
  CHECK(result.amplitudes({}).empty());
  // 重复索引:合法,返回与输入同序(含重复)。
  const std::vector<C> dup = result.amplitudes({3, 0, 3});
  REQUIRE(dup.size() == 3);
  CHECK(dup[0] == dup[2]);
  // 跨块批量(块 0 与块 3 混合)与逐点一致。
  const C a0 = result.amplitude(0);
  const C a3 = result.amplitude(3);
  const std::vector<C> mixed = result.amplitudes({3, 0});
  CHECK(mixed[1] == a0);
  CHECK(mixed[0] == a3);

  // z_expectation 边界:越界、重复;空串为合法(空 Z 串期望恒 1)。
  REQUIRE_THROWS_AS(result.z_expectation({0, 6}), std::invalid_argument);
  REQUIRE_THROWS_AS(result.z_expectation({2, 2}), std::invalid_argument);
  CHECK(std::abs(result.z_expectation({}) - 1.0) <= compqsim::test::kFp32Short.l2);
}


TEST_CASE("startup failures are collective and leave the session reusable",
          "[dist][startup][config]") {
  const World w = world();
  if (w.size < 2) return;
  const Circuit circuit = CircuitBuilder(4).h(0).cnot(0, 3).t(1).build();
  Options base;
  base.codec = "native";
  base.block_qubits = 2;
  base.group_qubits = 4;
  const auto expect_uniform = [&](const Options& local, const char* needle) {
    bool threw = false;
    std::string message;
    try {
      auto result = compqsim::simulate(circuit, local);
      (void)result;
    } catch (const compqsim::UniformConfigError& error) {
      threw = true;
      message = error.what();
    } catch (const std::exception& error) {
      FAIL("non-uniform startup failure: " << error.what());
    }
    REQUIRE(threw);
    if (needle) CHECK(message.find(needle) != std::string::npos);
  };

  // One rank has an invalid local option; every rank still throws the same
  // collective configuration error instead of waiting in a later collective.
  {
    Options local = base;
    if (w.rank == 0) local.block_qubits = 64;
    expect_uniform(local, nullptr);
  }
  // One rank carries a different fidelity budget (plan fingerprint
  // digest mismatch, coordinated before any collective execution).
  {
    Options local = base;
    if (w.rank == 0) local.fidelity_error_budget = base.fidelity_error_budget * 2;
    expect_uniform(local, "digest mismatch");
  }
  // Raw and Native mixed across ranks (plan/config digest mismatch).
  {
    Options local = base;
    local.codec = (w.rank % 2 == 0) ? "raw" : "native";
    expect_uniform(local, nullptr);
  }
  // Window-host admission participation differs per rank (startup
  // digest admission term mismatch).
  {
    Options local = base;
    local.window_host_budget_mb = (w.rank % 2 == 0) ? 1 : 0;
    expect_uniform(local, "digest mismatch");
  }
  // The execution session stays reusable after all rejected startups.
  {
    auto result = compqsim::simulate(circuit, base);
    CHECK(std::abs(result.norm() - 1.0) <=
          compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
    CHECK(std::abs(result.amplitude(0) - C(std::sqrt(0.5), 0.0)) <=
          compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
  }
}


TEST_CASE("cross-card orbit alias resolves its remote owner in queries",
          "[dist][alias][cross-card]") {
  const World w = world();
  const Circuit circuit = compqsim::load_qasm2(
      std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/corpus/multicard/h.qasm");
  Options options;
  options.codec = "native";
  options.block_qubits = 16;
  // Eight groups give earlier-window owners for np<8; a single window cannot
  // satisfy the owner_group < window.first_group condition.
  options.group_qubits = 17;
  auto result = compqsim::simulate(circuit, options);
  REQUIRE(result.num_qubits() == 20);
  const auto storage = result.storage_summary();
  // 跨节点拓扑感知计划可合法提交 0 个 alias 块;>0 只在单节点断言。
  if (w.size < 8 && w.node_count == 1) CHECK(storage.alias_blocks > 0);
  CHECK(result.stats().aliases_committed >= storage.alias_blocks);
  const double uniform = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 20));
  const std::uint64_t last = (std::uint64_t{1} << 20) - 1;
  // One sample per block exercises every local and remote-alias block path.
  for (std::uint64_t block = 0; block < (std::uint64_t{1} << 4); ++block) {
    const std::uint64_t index = (block << 16) + 12345;
    CAPTURE(index);
    CHECK(std::abs(std::abs(result.amplitude(index)) - uniform) <=
          compqsim::test::kFp32Short.atol);
  }
  CHECK(std::abs(std::abs(result.amplitude(last)) - uniform) <=
        compqsim::test::kFp32Short.atol);
  const std::vector<C> batch = result.amplitudes({last, 0, last / 2});
  REQUIRE(batch.size() == 3);
  CHECK(std::abs(batch[0] - result.amplitude(last)) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(std::abs(result.norm()) - 1.0) <= compqsim::test::kFp32Short.l2);
  for (const std::uint32_t q : {std::uint32_t{0}, std::uint32_t{16},
                                std::uint32_t{17}, std::uint32_t{19}}) {
    CHECK(std::abs(result.z_expectation({q})) <= compqsim::test::kFp32Short.atol);
  }
}


TEST_CASE("phase circuit reproduces its analytic product state without hint files",
          "[dist][native][product]") {
  // The circuit-derived Product prior nominates this state; whether a
  // given stage publishes an exact or admitted-lossy product packet or
  // falls to the generic route is decided by the measured FP32
  // reconstruction and the live window budget. Final template counts
  // mix several template kinds and stage outcomes, so this test pins
  // the analytic state (tight budget) rather than a packet count.
  const auto circuit = compqsim::load_qasm2(
      std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/corpus/multicard/phase.qasm");
  Options options;
  options.codec = "native";
  options.block_qubits = 16;
  options.group_qubits = 18;
  options.fidelity_error_budget = 1e-7;
  auto result = compqsim::simulate(circuit, options);
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 20));
  const double pi = std::acos(-1.0);
  const C expected0 = std::polar(magnitude, -pi / 8.0);
  const C expected1 = std::polar(magnitude, pi / 8.0);
  const std::uint64_t last = (std::uint64_t{1} << 20) - 1;
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last, last - 1}) {
    CAPTURE(index);
    const C expected = (index & 1u) ? expected1 : expected0;
    CHECK(std::abs(result.amplitude(index) - expected) <=
          compqsim::test::kFp32Short.atol);
  }
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
  const auto storage = result.storage_summary();
  CHECK(storage.block_count == 16);

  // Loose budget: the separable state has a present Product prior at
  // every stage. FP32 gate products are not bitwise exact, so the fit
  // cannot publish exact products; under this budget the measured
  // moments are admitted and template packets (lossy products) are
  // published without any external hint file.
  Options loose = options;
  loose.fidelity_error_budget = 1e-3;
  auto loose_result = compqsim::simulate(circuit, loose);
  const auto loose_storage = loose_result.storage_summary();
  CHECK(loose_storage.block_count == 16);
  CHECK(loose_storage.template_blocks > 0);
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last, last - 1}) {
    CAPTURE(index);
    const C expected = (index & 1u) ? expected1 : expected0;
    CHECK(std::abs(loose_result.amplitude(index) - expected) <= 3e-3);
  }
  CHECK(std::abs(loose_result.norm() - 1.0) <= 1e-3);
}


TEST_CASE("multi-node GHZ and orbit alias resolve across nodes",
          "[dist][multinode]") {
  // Runs only under a true multi-node launch (node_count >= 2): the
  // collective queries below must agree with analytic values no matter
  // which rank owns the queried block, and the global storage summary
  // must close over all blocks. Single-node runs of the suite skip via
  // the early return (the multinode_* ctest legs drive this case).
  const World w = world();
  if (w.node_count < 2) return;

  {
    CircuitBuilder builder(20);
    builder.h(0);
    for (std::uint32_t q = 0; q + 1 < 20; ++q) builder.cnot(q, q + 1);
    Options options;
    options.codec = "native";
    options.block_qubits = 16;
    options.group_qubits = 20;
    options.fidelity_error_budget = 1e-3;
    auto result = compqsim::simulate(builder.build(), options);
    const double magnitude = 1.0 / std::sqrt(2.0);
    const std::uint64_t last = (std::uint64_t{1} << 20) - 1;
    for (const std::uint64_t index : {std::uint64_t{0}, last}) {
      CAPTURE(index);
      CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <=
            compqsim::test::kFp32Short.atol);
    }
    CHECK(std::abs(result.amplitude(last / 2) - C(0.0, 0.0)) <=
          compqsim::test::kFp32Short.atol);
    CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
    const auto storage = result.storage_summary();
    CHECK(storage.block_count == 16);
    CHECK(storage.raw_blocks + storage.zero_blocks + storage.generic_blocks +
              storage.template_blocks + storage.real_blocks + storage.alias_blocks ==
          storage.block_count);
  }

  {
    // Uniform-superposition blocks may resolve through orbit aliases
    // whose owner packets live on remote ranks; sampled amplitudes
    // (collective) must still be the analytic uniform value.
    const Circuit circuit = compqsim::load_qasm2(
        std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/corpus/multicard/h.qasm");
    Options options;
    options.codec = "native";
    options.block_qubits = 16;
    options.group_qubits = 17;
    auto result = compqsim::simulate(circuit, options);
    const double uniform = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 20));
    const std::uint64_t last = (std::uint64_t{1} << 20) - 1;
    for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{12345}, last}) {
      CAPTURE(index);
      CHECK(std::abs(std::abs(result.amplitude(index)) - uniform) <=
            compqsim::test::kFp32Short.atol);
    }
    CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
    const auto storage = result.storage_summary();
    CHECK(storage.block_count == 16);
    CHECK(storage.raw_blocks + storage.zero_blocks + storage.generic_blocks +
              storage.template_blocks + storage.real_blocks + storage.alias_blocks ==
          storage.block_count);
  }
}

TEST_CASE("30-qubit GHZ analytic reference matches b16/g22 geometry",
          "[dist][extended][analytic]") {
  const World w = world();
  if (w.size != 1) return;  // Data-volume regression; multi-rank coverage is elsewhere.
  CircuitBuilder builder(30);
  builder.h(0);
  for (std::uint32_t q = 0; q + 1 < 30; ++q) builder.cnot(q, q + 1);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "native";
  options.block_qubits = 16;
  options.group_qubits = 22;
  auto result = compqsim::simulate(circuit, options);
  const double inv = std::sqrt(0.5);
  const std::uint64_t last = (std::uint64_t{1} << 30) - 1;
  CHECK(std::abs(result.amplitude(0) - C(inv, 0.0)) <=
        compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.amplitude(last) - C(inv, 0.0)) <=
        compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.amplitude(1)) <= compqsim::test::kFp32Short.atol);
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
  const auto storage = result.storage_summary();
  CHECK(storage.block_count == 16384);
  // Exact orbit aliases may replace template/zero mates; every block is one
  // of the three structured forms and the amplitudes above already passed.
  CHECK(storage.zero_blocks + storage.template_blocks + storage.alias_blocks == 16384);
}


TEST_CASE("30-qubit uniform analytic state matches b16/g22 geometry",
          "[dist][extended][analytic]") {
  const World w = world();
  if (w.size != 1) return;
  CircuitBuilder builder(30);
  for (std::uint32_t q = 0; q < 30; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "native";
  options.block_qubits = 16;
  options.group_qubits = 22;
  auto result = compqsim::simulate(circuit, options);
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 30));
  const std::uint64_t last = (std::uint64_t{1} << 30) - 1;
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last / 3, last}) {
    CAPTURE(index);
    CHECK(std::abs(std::abs(result.amplitude(index)) - magnitude) <=
          compqsim::test::kFp32Short.atol);
  }
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
  const auto storage = result.storage_summary();
  CHECK(storage.block_count == 16384);
  CHECK(storage.template_blocks + storage.zero_blocks + storage.alias_blocks == 16384);
}


TEST_CASE("b<=16 alias tracks local and cross-card owners",
          "[dist][alias][geometry]") {
  const World w = world();
  CircuitBuilder builder(13);
  for (std::uint32_t q = 0; q < 13; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "native";
  options.block_qubits = 10;
  options.group_qubits = 11;
  auto result = compqsim::simulate(circuit, options);
  const auto storage = result.storage_summary();
  if (w.size <= 2 && w.node_count == 1) CHECK(storage.alias_blocks > 0);
  CHECK(result.stats().aliases_committed >= storage.alias_blocks);
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 13));
  const std::uint64_t last = (std::uint64_t{1} << 13) - 1;
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last}) {
    CAPTURE(index);
    // Full complex amplitude (not only magnitude): the alias rotation must
    // preserve phase as well as modulus.
    CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <= 1e-4);
  }
  CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
}

TEST_CASE("pair-ineligible geometry runs ordinary scheduling correctly at np4",
          "[dist][alias][geometry]") {
  // groups=4、pairs=2 < R=4:跨组配对资格不成立(decide 真值表由单元
  // 测试钉死),本几何在 np4 走普通调度;结果仍须与解析参考一致。
  const World w = world();
  if (w.size != 4) return;
  CircuitBuilder builder(13);
  for (std::uint32_t q = 0; q < 13; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "native";
  options.block_qubits = 10;
  options.group_qubits = 11;
  auto result = compqsim::simulate(circuit, options);
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 13));
  const std::uint64_t last = (std::uint64_t{1} << 13) - 1;
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last}) {
    CAPTURE(index);
    CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <= 1e-4);
  }
  CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
}

TEST_CASE("stage-start owner cache serves ordinary inputs without retransmission",
          "[dist][alias][geometry]") {
  // 多阶段几何:前一阶段提交 Alias,下一阶段某 owner 块的普通 executor 与
  // Alias dest 同 rank 时,阶段起始副本应直接供普通输入(命中计数>0),
  // 且结果与无复用口径一致(解析参考)。
  const World w = world();
  if (w.size != 2) return;
  CircuitBuilder builder(20);
  for (std::uint32_t q = 0; q < 20; ++q) builder.h(q);
  const Circuit circuit = builder.build();
  const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << 20));
  const std::uint64_t last = (std::uint64_t{1} << 20) - 1;
  std::uint64_t total_hits = 0;
  for (const auto policy :
       {compqsim::ExecutorPolicy::kRoundRobin, compqsim::ExecutorPolicy::kRoundRobinShifted}) {
    Options options;
    options.codec = "native";
    options.block_qubits = 16;
    options.group_qubits = 18;
    {
      // 每轮结果在下一轮 simulate 前销毁,避免同进程显存叠加干扰查询准入。
      auto result = compqsim::detail::simulate_spmd(circuit, options, policy);
      total_hits += result.stats().alias_owner_cache_hits;
      for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1}, last}) {
        CAPTURE(index, static_cast<int>(policy));
        CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <= 1e-4);
      }
      CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
      CHECK(result.stats().transfer_payload_bytes > 0);
    }
  }
  CHECK(total_hits > 0);
}

TEST_CASE("alias tracks owners beyond b16 across ranks", "[dist][alias][geometry]") {
  // Uniform H^n state at b=17/18 with g=b+1 (8 groups, one inner bit):
  // the cross-group partner (outer-bit flip) must be measured/committed
  // through the actual block geometry on both compute layouts. np=2
  // exercises the cross-card owner fetch + host measurement; np=1
  // exercises the local trial snapshot path. A fixed b<=16 gate or a
  // wrong owner shift fails the hit and/or analytic sample checks.
  const World w = world();
  for (const std::uint32_t b : {std::uint32_t{17}, std::uint32_t{18}}) {
    const std::uint32_t n = b + 4;
    CircuitBuilder builder(n);
    for (std::uint32_t q = 0; q < n; ++q) builder.h(q);
    const Circuit circuit = builder.build();
    const double magnitude = 1.0 / std::sqrt(static_cast<double>(std::uint64_t{1} << n));
    const std::uint64_t last = (std::uint64_t{1} << n) - 1;
    for (const auto layout : {compqsim::FidelityLayout::kInterleaved,
                              compqsim::FidelityLayout::kPlanar}) {
      CAPTURE(b, int(layout));
      Options options;
      options.codec = "native";
      options.fidelity_layout = layout;
      options.fidelity_error_budget = 1e-3;
      options.block_qubits = b;
      options.group_qubits = b + 1;
      auto result = compqsim::simulate(circuit, options);
      const auto storage = result.storage_summary();
      if (w.size <= 2 && w.node_count == 1) CHECK(storage.alias_blocks > 0);
      CHECK(result.stats().aliases_committed >= storage.alias_blocks);
      for (const std::uint64_t index :
           {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{12345}, last}) {
        CAPTURE(index);
        CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <= 1e-4);
      }
      CHECK(std::abs(result.norm() - 1.0) <= 1e-3);
    }
  }
}

TEST_CASE("oversized block transfer segments across ranks", "[dist][exchange][segmented]") {
  // A 2^25-amplitude Raw block serializes to a packet just over the
  // 256 MiB MPI segment bound; np=2 must deliver it intact through the
  // segmented exchange (multi-segment posting + int64 length negotiation).
  const World w = world();
  if (w.size < 2) return;
  CircuitBuilder builder(26);
  builder.h(25).h(0);
  const Circuit circuit = builder.build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 25;
  options.group_qubits = 26;
  auto result = compqsim::simulate(circuit, options);
  const double magnitude = 0.5;
  for (const std::uint64_t index : {std::uint64_t{0}, std::uint64_t{1},
                                    std::uint64_t{1} << 25, (std::uint64_t{1} << 25) + 1}) {
    CAPTURE(index);
    CHECK(std::abs(result.amplitude(index) - C(magnitude, 0.0)) <= 1e-6);
  }
  CHECK(std::abs(result.amplitude((std::uint64_t{1} << 26) - 1)) <= 1e-6);
  CHECK(std::abs(result.norm() - 1.0) <= 1e-6);
}

// 契约负例:digest 校验仅存在于契约检查构建(Debug/显式开启),
// 与被测行为同一步门控 —— 正式构建下这两条用例不编译。
#if COMPQSIM_CONTRACT_CHECKS
TEST_CASE("query digest rejects mismatched arguments across ranks", "[dist][digest]") {
  const Circuit circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  auto result = compqsim::simulate(circuit, options);

  // 各 rank 以不同参数调用同一查询 → digest 不一致 → 全体协同抛出
  //(发生在任何数据归约之前,无悬挂)。np=1 时摘要恒一致,不适用。
  const World w = world();
  if (w.size > 1) {
    REQUIRE_THROWS_AS(result.amplitude(static_cast<std::uint64_t>(w.rank)),
                      std::runtime_error);
    REQUIRE_THROWS_AS(result.probability(static_cast<std::uint64_t>(w.rank + 1)),
                      std::runtime_error);
    // z_expectation:一 rank 传合法位、其余传越界位 → 仍须全体在 digest
    // 集体校验处协同失败(本地先行校验会让合法 rank 阻塞在 Allreduce 上)。
    const std::vector<std::uint32_t> zq =
        w.rank == 0 ? std::vector<std::uint32_t>{0} : std::vector<std::uint32_t>{99};
    REQUIRE_THROWS_AS(result.z_expectation(zq), std::runtime_error);
  }
  // 一致的查询恢复正常。
  CHECK_NOTHROW(result.amplitude(3));

  // 查询类型区分:amplitude(0) 与 probability(0) 摘要不同,但各自一致
  // 即可通过(此处验证顺序调用不串线)。
  CHECK(!std::isnan(result.amplitude(0).real()));
  CHECK(!std::isnan(result.probability(0)));
}

TEST_CASE("query digest rejects cross-result queries", "[dist][digest]") {
  const Circuit circuit = CircuitBuilder(5).h(0).cnot(0, 4).t(1).build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  auto first = compqsim::simulate(circuit, options);
  auto second = compqsim::simulate(circuit, options);

  const World w = world();
  // rank0 查询第 1 次结果、其余查询第 2 次 → run_id 不同 → 协同抛出
  //(np=1 不适用)。
  if (w.size > 1) {
    if (w.rank == 0) {
      REQUIRE_THROWS_AS(first.amplitude(0), std::runtime_error);
    } else {
      REQUIRE_THROWS_AS(second.amplitude(0), std::runtime_error);
    }
  }
  // 各自一致的对象仍可查询(全体同步配对)。
  CHECK_NOTHROW(second.amplitude(0));
}
#endif  // COMPQSIM_CONTRACT_CHECKS

TEST_CASE("stats is cached: root alone reading does not hang", "[dist][stats]") {
  const Circuit circuit = CircuitBuilder(6).h(0).cnot(0, 5).t(2).build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 2;
  options.group_qubits = 4;
  auto result = compqsim::simulate(circuit, options);

  const World w = world();
  if (w.rank == 0) {
    // 归约缓存的统计:root 单独读取不触发隐式集合(若为集合调用,
    // 此处会悬挂并由 wrapper 超时暴露)—— 两种构建都必须本地下读。
    const auto& stats = result.stats();
#if COMPQSIM_PROFILING
    CHECK(stats.groups == expected_groups_total(circuit, options));
    CHECK(stats.blocks_encoded == stats.blocks_materialized);
#else
    CHECK(!stats.performance_collected);
#endif
    CHECK(stats.encode_round_error_bounds.size() >= 1);
  }
  // 后续集体操作正常到达(证明无 rank 卡在 stats 里)。
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
}

TEST_CASE("mqt 24q tier: analytic families exact, others invariant; dynamic rejected",
          "[dist][mqt24]") {
  // 语料路径经编译宏注入(同 qasm/corpus 测试);环境变量可覆盖。
  // 历史缺陷修复:此前仅读环境变量,而 CMake 只传编译宏 —— 该用例在
  // 直跑二进制的场景被静默 SKIP(SKIP 不计失败),矩阵覆盖实际缺失。
  // 24q 档读取入库副本(tests/data/qasm/corpus/mqt24/,生成器自动发布),
  // 不依赖本地 MQT 语料。
  // 判据分层:GHZ/W 态解析可解,在此精确断言振幅模(端点与 weight-1
  // 指数集合对位序约定不变,与生成器位序解耦);其余族无廉价解析解,
  // 只查范数+轮次不变量 —— 此项不提供非解析族的独立数值正确性证据。
  const char* env_dir = std::getenv("COMPQSIM_TESTS_DATA_DIR");
  const std::string data_dir =
      std::string(env_dir != nullptr ? env_dir : COMPQSIM_TESTS_DATA_DIR);
  const std::string base = data_dir + "/qasm/corpus/mqt24/";
  const char* ok_cases[] = {"ghz",    "wstate", "qft", "qftentangled",
                            "qaoa",   "vqe_su2", "randomcircuit"};
  const std::uint64_t dim24 = std::uint64_t{1} << 24;
  for (const char* name : ok_cases) {
    const Circuit circuit = compqsim::load_qasm2(base + name + "_24q.qasm");
    Options options;  // 默认 b=min(24,16)=16 → 256 块,np=8 时 32 块/rank
    options.codec = "raw";
    auto result = compqsim::simulate(circuit, options);
    if (std::string(name) == "ghz") {
      // GHZ = (|0…0⟩ + |1…1⟩)/√2:两端点模 1/√2,其余为 0。
      const double inv = std::sqrt(0.5);
      CHECK(std::abs(std::abs(result.amplitude(0)) - inv) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
      CHECK(std::abs(std::abs(result.amplitude(dim24 - 1)) - inv) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
      CHECK(std::abs(result.amplitude(1)) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
      CHECK(std::abs(result.amplitude((dim24 >> 1) + 1)) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
    } else if (std::string(name) == "wstate") {
      // |W⟩ = Σ_k |e_k⟩/√24:weight-1 指数集合 {2^k} 模 1/√24,
      // |0⟩ 与 weight-2 索引为 0(集合对位序翻转不变)。
      const double w = 1.0 / std::sqrt(24.0);
      for (unsigned k = 0; k < 24; ++k) {
        CHECK(std::abs(std::abs(result.amplitude(std::uint64_t{1} << k)) - w) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
      }
      CHECK(std::abs(result.amplitude(0)) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
      CHECK(std::abs(result.amplitude(3)) <= compqsim::test::fp32_tolerance(circuit.ops.size()).atol);
    }
    CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::fp32_tolerance(circuit.ops.size()).l2);  // Raw FP32:预设执行误差内范数保持
#if COMPQSIM_PROFILING
    CHECK(result.stats().groups == expected_groups_total(circuit, options));
#endif
    CHECK(result.stats().encode_round_error_bounds.size() >= 2);
  }
  // if_3q:动态电路,前端明确拒绝(定位 11:1 的 conditional 'if';
  // 拒绝语义与规模无关,故用 3q 夹具承载,替代原 cc_n24)。
  bool rejected = false;
  try {
    static_cast<void>(compqsim::load_qasm2(data_dir + "/qasm/reject/if_3q.qasm"));
  } catch (const compqsim::QasmError& e) {
    rejected = std::string(e.what()).find("11:1") != std::string::npos;
  }
  CHECK(rejected);
}

namespace {

// ---- golden 采集(仅 COMPQSIM_GOLDEN_CAPTURE 置位时运行)。
// 基线 tests/data/golden/multicard_np{1,2}.txt 由 scripts/golden_check.sh
// 采集(extended 档 dist_golden_np* 比对);采集强制
// COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY=1,real_projection 的 dither 同样
// 逐字节确定,不做字段掩码。更新流程见该目录 README.md。 ----
using compqsim::test::Sha256;

struct GoldenCapture {
  const char* scenario = "";
  int rank = 0;
  std::vector<std::byte> scratch;
};

std::string golden_params(const compqsim::compression::BlockMeta& meta) {
  char buf[160];
  return std::visit(
      [&](const auto& p) {
        using P = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<P, compqsim::compression::RawParams>) {
          return std::string{"raw"};
        } else if constexpr (std::is_same_v<P, compqsim::compression::ZeroParams>) {
          return std::string{"zero"};
        } else if constexpr (std::is_same_v<P, compqsim::compression::StructuralParams>) {
          return std::string{"structural"};
        } else if constexpr (std::is_same_v<P, compqsim::compression::InterleavedParams> ||
                             std::is_same_v<P, compqsim::compression::RealParams>) {
          std::snprintf(buf, sizeof(buf), "err=%.17g", p.error_bound);
          return std::string{buf};
        } else {
          std::snprintf(buf, sizeof(buf), "own=%llu,par=%llu,xor=%u,ph=%u",
                        static_cast<unsigned long long>(p.owner),
                        static_cast<unsigned long long>(p.parity),
                        static_cast<unsigned>(p.local_xor),
                        static_cast<unsigned>(p.phase));
          return std::string{buf};
        }
      },
      meta.params);
}

void golden_capture_block(void* user, std::size_t stage,
                          const compqsim::CompressedState& state) {
  auto* capture = static_cast<GoldenCapture*>(user);
  std::printf("GOLDEN1 scenario=%s rank=%d stage=%zu gain=%.17g\n", capture->scenario,
              capture->rank, stage, static_cast<double>(state.reconstruction_gain()));
  const auto& layout = state.layout();
  auto& manager = compqsim::memory::MemoryManager::instance();
  for (std::uint64_t id = 0; id < layout.num_blocks(); ++id) {
    if (!state.is_held(id)) continue;
    const auto& block = state.read_held(id);
    const auto& meta = block.meta;
    std::string digest;
    if (meta.payload_len == 0) {
      digest = Sha256::hex(nullptr, 0);
    } else if (block.payload.tier == compqsim::MemoryTier::kDevice) {
      // 拷入临时缓冲后哈希,不迁移驻留层级(不走 host_materialize)。
      capture->scratch.resize(meta.payload_len);
      manager.copy_device_to_host(block.payload, capture->scratch.data(), meta.payload_len);
      digest = Sha256::hex(capture->scratch.data(), meta.payload_len);
    } else {
      digest = Sha256::hex(compqsim::memory::block_payload_read(block), meta.payload_len);
    }
    std::printf("GOLDEN1 scenario=%s rank=%d stage=%zu block=%llu codec=%s fv=%u scalar=%d "
                "amps=%u plen=%u params=%s digest=%s\n",
                capture->scenario, capture->rank, stage,
                static_cast<unsigned long long>(id), compqsim::compression::representation_name(meta.representation),
                static_cast<unsigned>(meta.format_version),
                static_cast<int>(meta.scalar_type), meta.amplitude_count, meta.payload_len,
                golden_params(meta).c_str(), digest.c_str());
  }
  std::fflush(stdout);
}

}  // namespace

TEST_CASE("golden packet capture per stage (env-gated)", "[dist][golden]") {
  if (!std::getenv("COMPQSIM_GOLDEN_CAPTURE")) return;
  // SHA-256 自检(abc 的已知摘要),hash 实现错误时采集结论无效。
  REQUIRE(Sha256::hex(reinterpret_cast<const std::byte*>("abc"), 3).substr(0, 8) == "ba7816bf");
  const World w = world();
  const std::string dir = std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/corpus/multicard/";
  struct Scenario {
    const char* name;
    Circuit circuit;
    Options options;
    const char* expect;  // alias / template / real / native 触发种类
  };
  std::vector<Scenario> scenarios;
  {
    Options o;
    o.codec = "native";
    o.block_qubits = 16;
    o.group_qubits = 17;
    scenarios.push_back({"alias", compqsim::load_qasm2(dir + "h.qasm"), o, "alias"});
  }
  // The hinted phase scenario is intentionally not golden-captured:
  // FP32-produced phase states are not bitwise Phase-exact (Scheme B),
  // so they encode as generic packets whose dither keys are drawn
  // from kernel entropy per encode and cannot form a byte baseline.
  // Phase-template behavior is covered by [phase-template] and the
  // [structure] codec tests instead.
  {
    Options o;
    o.codec = "native";
    o.block_qubits = 16;
    o.group_qubits = 20;
    // RY product state: separable, so the circuit-derived Product prior
    // publishes first (exact or admitted lossy); Real no longer fires
    // for this scenario under Design 2 ordering.
    scenarios.push_back({"real", compqsim::load_qasm2(dir + "real.qasm"), o, "template"});
  }
  {
    Options o;
    o.codec = "native";
    o.block_qubits = 10;
    o.group_qubits = 12;
    scenarios.push_back({"generic", layered_random_circuit(13, 3, 777), o, "native"});
  }
  for (const auto& scenario : scenarios) {
    for (auto strategy : {compqsim::FidelityStrategy::kTriangle,
                          compqsim::FidelityStrategy::kRss}) {
      Options options = scenario.options;
      options.fidelity_error_budget = 0.001;
      options.fidelity_strategy = strategy;
      const std::string name = std::string(scenario.name) +
                               (strategy == compqsim::FidelityStrategy::kTriangle ? "-tri"
                                                                                   : "-rss");
      GoldenCapture capture;
      capture.scenario = name.c_str();
      capture.rank = w.rank;
      auto result = compqsim::detail::simulate_spmd(
          scenario.circuit, options, compqsim::ExecutorPolicy::kRoundRobin,
          &golden_capture_block, &capture);
      const auto& stats = result.stats();
      std::printf("GOLDENSTATS scenario=%s rank=%d aliases=%llu native_calls=%llu\n",
                  name.c_str(), w.rank,
                  static_cast<unsigned long long>(stats.aliases_committed),
                  static_cast<unsigned long long>(stats.native_compress_calls));
      for (const auto& trial : stats.compression_trials) {
        std::printf("GOLDENTRIAL scenario=%s rank=%d stage=%zu l2=%.17g angle=%.17g "
                    "lognorm=%.17g exact=%d stored=%llu\n",
                    name.c_str(), w.rank, trial.stage, trial.relative_l2, trial.angle,
                    trial.log_norm, static_cast<int>(trial.exact),
                    static_cast<unsigned long long>(trial.stored_bytes));
      }
      std::fflush(stdout);
      // 触发断言:目标路径必须真实发生,防止退化到精确路径后假通过。
      const auto storage = result.storage_summary();
      const std::string expect = scenario.expect;
      if (expect == "alias") {
        if (w.size < 8 && w.node_count == 1) CHECK(storage.alias_blocks > 0);
      } else if (expect == "template") {
        CHECK(storage.template_blocks > 0);
      } else if (expect == "real") {
        CHECK(storage.real_blocks > 0);
      } else {
        CHECK(stats.native_compress_calls > 0);
      }
      CHECK(std::abs(result.norm() - 1.0) <= 0.01);
    }
  }
}

TEST_CASE("hip ipc direct device block exchange round-trip", "[dist][hip][ipc]") {
  // No <hip/...> or <mpi.h> here (check_deps): device access goes through
  // DeviceAllocator / MemoryManager only. Every rank runs the identical
  // ring sequence, so all collectives match by construction.
  const World w = world();
  const auto info = compqsim::execution_session_info();
  const int visible = compqsim::available_device_count();
  // 节点内 IPC + 节点间 Wire 混合验证:单节点目标走 IPC,跨节点目标
  // 自动回落 wire(各段按 has_ipc_peer 核对 IPC 计数与落点层级),
  // 整例不再按 node_count 跳过(多节点下 local_size-1 断言照常成立)。
  bool capable = w.size >= 2 && visible >= 2 && info.local_rank < visible;
  capable = compqsim::communication::allreduce_and(capable);
  if (!capable) return;
  const int dev = compqsim::resolve_device_id(-1, visible, info.local_rank);
  const int dst = (w.rank + 1) % w.size;
  const int pred = (w.rank + w.size - 1) % w.size;

  auto& manager = compqsim::memory::MemoryManager::instance();
  if (manager.device_allocator(dev) == nullptr) {
    manager.attach_device_allocator(dev, compqsim::memory::create_device_allocator(dev));
  }
  auto* alloc = manager.device_allocator(dev);
  REQUIRE(alloc != nullptr);

  using Block = compqsim::compression::CompressedBlock;
  const auto pattern_byte = [](std::uint8_t seed, std::size_t i) -> std::byte {
    return static_cast<std::byte>(static_cast<unsigned char>(seed + 131u * i));
  };
  const auto seed_for = [](unsigned tag, std::size_t i) -> std::uint8_t {
    return static_cast<std::uint8_t>(tag * 17u + i * 29u + 3u);
  };
  const auto make_id = [](int sender, std::uint64_t seq) -> std::uint64_t {
    return static_cast<std::uint64_t>(sender) * 100000 + seq;
  };
  const auto make_device_block = [&](std::uint64_t id, std::uint32_t len,
                                     std::uint8_t seed) -> Block {
    Block block;
    block.id = id;
    block.meta = compqsim::test::raw_meta(len / 8, len);
    auto handle = manager.try_allocate_device(len, dev, 256, 1);
    REQUIRE(!handle.null());
    block.payload = handle;
    std::vector<std::byte> host(len);
    for (std::size_t i = 0; i < host.size(); ++i) host[i] = pattern_byte(seed, i);
    alloc->copy_h2d(host.data(), manager.device_write(block.payload, len), len);
    return block;
  };
  const auto make_host_block = [&](std::uint64_t id, std::uint32_t len,
                                   std::uint8_t seed) -> Block {
    Block block = compqsim::test::raw_block(id, std::byte{0}, len);
    std::byte* dst_ptr = manager.host_write(block.payload, len);
    for (std::size_t i = 0; i < len; ++i) dst_ptr[i] = pattern_byte(seed, i);
    return block;
  };
  const auto make_zero_block = [&](std::uint64_t id) -> Block {
    Block block;
    block.id = id;
    block.meta.representation = compqsim::compression::Representation::kZero;
    block.meta.params = compqsim::compression::ZeroParams{};
    block.meta.amplitude_count = 128;
    block.meta.payload_len = 0;
    return block;
  };
  const auto ptrs_of = [](const std::vector<Block>& blocks) {
    std::vector<const Block*> ptrs;
    ptrs.reserve(blocks.size());
    for (const auto& b : blocks) ptrs.push_back(&b);
    return ptrs;
  };
  const auto count_mismatch = [&](const std::byte* got, std::size_t len,
                                  std::uint8_t seed) -> std::size_t {
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < len; ++i) {
      if (got[i] != pattern_byte(seed, i)) ++mismatches;
    }
    return mismatches;
  };
  const auto check_device_pattern = [&](const Block& block, std::uint8_t seed) {
    REQUIRE(block.payload.tier == compqsim::MemoryTier::kDevice);
    std::vector<std::byte> got(block.meta.payload_len);
    manager.copy_device_to_host(block.payload, got.data(), got.size());
    CHECK(count_mismatch(got.data(), got.size(), seed) == 0);
  };
  const auto check_any_tier_pattern = [&](const Block& block, std::uint8_t seed) {
    if (block.payload.tier == compqsim::MemoryTier::kDevice) {
      check_device_pattern(block, seed);
    } else {
      REQUIRE(block.payload.tier == compqsim::MemoryTier::kHost);
      const std::byte* got = manager.host_read(block.payload, block.meta.payload_len);
      CHECK(count_mismatch(got, block.meta.payload_len, seed) == 0);
    }
  };

  compqsim::communication::ExchangeConfig cfg;
  cfg.device_id = dev;
  cfg.device_memory_budget_mb = 256;
  cfg.enable_device_ipc = true;
  // One packet per dst so 12-block rounds exercise the >8 gather/scatter kernels.
  cfg.packing.max_blocks_per_message = 64;
  cfg.packing.max_message_bytes = std::uint64_t{16} << 20;
  compqsim::runtime::MemoryPayloadPort payload_port;
  compqsim::communication::MpiBlockExchange ex(cfg, payload_port);
  // HIP IPC 仅节点内可达:期望对端数是本节点 local_size-1,而非全局
  // size-1(多节点下每 rank 至多与同节点 peer 建 IPC,跨节点走 wire)。
  REQUIRE(ex.ipc_peer_count() == static_cast<std::size_t>(info.local_size - 1));

  // 1) kDevice -> kDevice round-trip (12 blocks > kDirectMemcpyThreshold=8).
  {
    std::vector<Block> src;
    src.reserve(12);
    for (std::uint32_t i = 0; i < 12; ++i) {
      src.push_back(make_device_block(make_id(w.rank, i), 64u * 1024, seed_for(1, i)));
    }
    const std::uint64_t ipc_before = ex.ipc_packets_sent();
    auto op = ex.begin({compqsim::communication::OutboundBlocks{dst, ptrs_of(src)}});
    auto received = op.complete();
    REQUIRE(received.size() == 12);
    // 发送侧看 dst:同节点 IPC 对端本轮必发 IPC 包,跨节点目标零 IPC。
    // 接收侧看来源 pred:IPC 收到的块必为 Device 落点;wire 落点层级
    // 由解码侧预算决定,不预设(两条判定不可混用,节点边界处分叉)。
    if (ex.has_ipc_peer(dst)) {
      CHECK(ex.ipc_packets_sent() - ipc_before >= 1);
    } else {
      CHECK(ex.ipc_packets_sent() == ipc_before);
    }
    for (std::uint32_t i = 0; i < 12; ++i) {
      CHECK(received[i].id == make_id(pred, i));
      if (ex.has_ipc_peer(pred)) {
        check_device_pattern(received[i], seed_for(1, i));
      } else {
        check_any_tier_pattern(received[i], seed_for(1, i));
      }
      CHECK(src[i].payload.tier == compqsim::MemoryTier::kDevice);
      check_device_pattern(src[i], seed_for(1, i));
    }
  }

  // 2) Mixed kDevice + kZero + kHost + kDevice stream, exact order/tiers.
  {
    std::vector<Block> src;
    src.reserve(4);
    src.push_back(make_device_block(make_id(w.rank, 100), 8192, seed_for(2, 0)));
    src.push_back(make_zero_block(make_id(w.rank, 101)));
    src.push_back(make_host_block(make_id(w.rank, 102), 4096, seed_for(2, 2)));
    src.push_back(make_device_block(make_id(w.rank, 103), 16384, seed_for(2, 3)));
    auto op = ex.begin({compqsim::communication::OutboundBlocks{dst, ptrs_of(src)}});
    auto received = op.complete();
    REQUIRE(received.size() == 4);
    for (std::uint32_t i = 0; i < 4; ++i) {
      CHECK(received[i].id == make_id(pred, 100 + i));
    }
    check_device_pattern(received[0], seed_for(2, 0));
    CHECK(received[1].meta.payload_len == 0);
    CHECK(received[1].payload.null());
    check_any_tier_pattern(received[2], seed_for(2, 2));
    check_device_pattern(received[3], seed_for(2, 3));
  }

  // 3) begin() snapshot: mutating/releasing sources after begin() returns
  // must not affect what the receiver gets.
  {
    const std::uint32_t len = 32u * 1024;
    std::vector<Block> src;
    src.reserve(4);
    for (std::uint32_t i = 0; i < 4; ++i) {
      src.push_back(make_device_block(make_id(w.rank, 200 + i), len, seed_for(3, i)));
    }
    auto op = ex.begin({compqsim::communication::OutboundBlocks{dst, ptrs_of(src)}});
    const std::vector<std::byte> ff(len, std::byte{0xFF});
    for (auto& block : src) {
      alloc->copy_h2d(ff.data(), manager.device_write(block.payload, len), len);
    }
    src.clear();
    auto received = op.complete();
    REQUIRE(received.size() == 4);
    for (std::uint32_t i = 0; i < 4; ++i) {
      CHECK(received[i].id == make_id(pred, 200 + i));
      check_device_pattern(received[i], seed_for(3, i));
    }
  }

  // 4) Send-slab growth across consecutive rounds (1 MiB, then 6 MiB > 4 MiB
  // initial slab): the second round retires and regrows the slab.
  {
    {
      std::vector<Block> src;
      src.reserve(4);
      for (std::uint32_t i = 0; i < 4; ++i) {
        src.push_back(
            make_device_block(make_id(w.rank, 300 + i), 256u * 1024, seed_for(4, i)));
      }
      auto op = ex.begin({compqsim::communication::OutboundBlocks{dst, ptrs_of(src)}});
      auto received = op.complete();
      REQUIRE(received.size() == 4);
      for (std::uint32_t i = 0; i < 4; ++i) {
        CHECK(received[i].id == make_id(pred, 300 + i));
        check_device_pattern(received[i], seed_for(4, i));
      }
    }
    {
      std::vector<Block> src;
      src.reserve(6);
      for (std::uint32_t i = 0; i < 6; ++i) {
        src.push_back(
            make_device_block(make_id(w.rank, 400 + i), std::uint32_t{1} << 20, seed_for(5, i)));
      }
      auto op = ex.begin({compqsim::communication::OutboundBlocks{dst, ptrs_of(src)}});
      auto received = op.complete();
      REQUIRE(received.size() == 6);
      for (std::uint32_t i = 0; i < 6; ++i) {
        CHECK(received[i].id == make_id(pred, 400 + i));
        check_device_pattern(received[i], seed_for(5, i));
      }
    }
  }

  // 5) Tight receiver budget: 2 MiB of kDevice blocks through a 1 MiB-budget
  // exchange must arrive bit-exact (spilled to Host where budget exhausted).
  {
    compqsim::communication::ExchangeConfig tight_cfg = cfg;
    tight_cfg.device_memory_budget_mb = 1;
    compqsim::runtime::MemoryPayloadPort payload_port;
    compqsim::communication::MpiBlockExchange tight_ex(tight_cfg, payload_port);
    std::vector<Block> src;
    src.reserve(4);
    for (std::uint32_t i = 0; i < 4; ++i) {
      src.push_back(make_device_block(make_id(w.rank, 500 + i), 512u * 1024, seed_for(6, i)));
    }
    // P1 regression: slab physical capacity must be admitted before
    // allocation. Occupied device bytes already exceed the 1 MiB budget
    // by orders of magnitude at this point, so the 2 MiB slab round has
    // zero room and must take the wire path — the pre-fix code allocated
    // the 4 MiB minimum slab unconditionally and sent IPC1 packets.
    // (Net occupied-delta would be masked by receiver-side idle reclaim.)
    auto op = tight_ex.begin({compqsim::communication::OutboundBlocks{dst, ptrs_of(src)}});
    auto received = op.complete();
    REQUIRE(received.size() == 4);
    for (std::uint32_t i = 0; i < 4; ++i) {
      CHECK(received[i].id == make_id(pred, 500 + i));
      check_any_tier_pattern(received[i], seed_for(6, i));
    }
    CHECK(tight_ex.ipc_packets_sent() == 0);
  }

  // 6) Multi-peer all-to-all: 12 device blocks per peer (> kDirectMemcpyThreshold)
  // in a single begin(); received order is ascending src, then send order.
  {
    const std::uint64_t ipc_before = ex.ipc_packets_sent();
    std::vector<std::vector<Block>> src_by_dst(static_cast<std::size_t>(w.size));
    for (int other = 0; other < w.size; ++other) {
      if (other == w.rank) continue;
      auto& src = src_by_dst[static_cast<std::size_t>(other)];
      src.reserve(12);
      for (std::size_t i = 0; i < 12; ++i) {
        src.push_back(make_device_block(
            make_id(w.rank, std::uint64_t{600} +
                                static_cast<std::uint64_t>(other) * 100 + i),
            64u * 1024, seed_for(7 + static_cast<unsigned>(other), i)));
      }
    }
    std::vector<compqsim::communication::OutboundBlocks> outbound;
    outbound.reserve(static_cast<std::size_t>(w.size - 1));
    for (int other = 0; other < w.size; ++other) {
      if (other == w.rank) continue;
      outbound.push_back(compqsim::communication::OutboundBlocks{
          other, ptrs_of(src_by_dst[static_cast<std::size_t>(other)])});
    }
    auto op = ex.begin(std::move(outbound));
    auto received = op.complete();
    REQUIRE(received.size() == static_cast<std::size_t>(w.size - 1) * 12);
    // 混合通信核对:每同节点 IPC 对端恰 1 个 IPC 包(12 块单批),
    // 跨节点对端零 IPC 包(走 wire)。
    std::uint64_t expected_ipc_packets = 0;
    for (int other = 0; other < w.size; ++other) {
      if (other != w.rank && ex.has_ipc_peer(other)) ++expected_ipc_packets;
    }
    CHECK(ex.ipc_packets_sent() - ipc_before == expected_ipc_packets);
    std::size_t idx = 0;
    for (int src_rank = 0; src_rank < w.size; ++src_rank) {
      if (src_rank == w.rank) continue;
      for (std::size_t i = 0; i < 12; ++i) {
        CHECK(received[idx].id ==
              make_id(src_rank, std::uint64_t{600} +
                                    static_cast<std::uint64_t>(w.rank) * 100 + i));
        check_device_pattern(received[idx],
                             seed_for(7 + static_cast<unsigned>(w.rank), i));
        ++idx;
      }
    }
    REQUIRE(idx == received.size());
    // IPC 包数已在上方按同节点对端数精确核对(无对端时增量为 0 合法)。
  }

  // 7) Oversized chunked SDMA: 40 x 1 MiB (= 40 MiB > 32 MiB rx chunk cap)
  // in a single begin() to the next rank.
  {
    const std::uint64_t ipc_before = ex.ipc_packets_sent();
    std::vector<Block> src;
    src.reserve(40);
    for (std::size_t i = 0; i < 40; ++i) {
      src.push_back(make_device_block(make_id(w.rank, std::uint64_t{1000} + i),
                                      std::uint32_t{1} << 20, seed_for(7, i)));
    }
    auto op = ex.begin({compqsim::communication::OutboundBlocks{dst, ptrs_of(src)}});
    auto received = op.complete();
    REQUIRE(received.size() == 40);
    // 发送看 dst(节点边界 rank 的 dst 跨节点时走 wire,增量合法为 0);
    // 接收看 pred:IPC 来源必 Device 落点,wire 来源不预设层级。
    if (ex.has_ipc_peer(dst)) {
      CHECK(ex.ipc_packets_sent() - ipc_before >= 1);
    } else {
      CHECK(ex.ipc_packets_sent() == ipc_before);
    }
    for (std::size_t i = 0; i < 40; ++i) {
      CHECK(received[i].id == make_id(pred, std::uint64_t{1000} + i));
      if (ex.has_ipc_peer(pred)) {
        check_device_pattern(received[i], seed_for(7, i));
      } else {
        check_any_tier_pattern(received[i], seed_for(7, i));
      }
    }
  }
  // Every Block local above is scoped and destroyed: no lease leaks.
}
