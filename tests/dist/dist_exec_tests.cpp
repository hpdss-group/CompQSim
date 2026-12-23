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
#include "runtime/window_driver_internal.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "support/index_helpers.hpp"
#include "support/reference_sim.hpp"
#include "support/sha256.hpp"
#include "backend/execution_context.hpp"
#include "communication/rccl_exchange.hpp"
#include "runtime/transport_setup.hpp"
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

TEST_CASE("fp64 reference: asymmetric phase-sensitive circuit matches per amplitude",
          "[dist][fp64]") {
  // 独立 FP64 参考逐振幅核对(计划 Step 4):非对称相位敏感电路(含 rz/t 数值
  // 角、跨块 cnot、swap),Raw 精确路径,显式断言有限性/范数/max 误差/L2/保真度。
  const Circuit circuit = CircuitBuilder(10)
                              .h(0).rz(0.7, 1).t(2).cnot(0, 3).rz(-1.3, 4)
                              .h(5).cnot(5, 9).t(9).rz(2.1, 7).swap(1, 8)
                              .cnot(3, 6).rz(0.31, 9).h(4).cnot(9, 2).t(5)
                              .build();
  Options options;
  options.codec = "raw";
  options.block_qubits = 3;
  options.group_qubits = 5;
  auto result = compqsim::simulate(circuit, options);
  const auto got = result.amplitudes(compqsim::test::all_indices(10));
  const auto want = compqsim::test::reference_statevector(circuit);
  const auto tol = compqsim::test::fp32_tolerance(circuit.ops.size());
  REQUIRE(got.size() == want.size());
  double max_err = 0.0, err_sq = 0.0;
  std::complex<double> overlap{};
  for (std::size_t i = 0; i < got.size(); ++i) {
    CHECK(std::isfinite(got[i].real()));
    CHECK(std::isfinite(got[i].imag()));
    const double e = std::abs(got[i] - want[i]);
    max_err = std::max(max_err, e);
    err_sq += e * e;
    overlap += std::conj(want[i]) * got[i];
  }
  CHECK(max_err <= tol.atol);
  CHECK(std::sqrt(err_sq) <= tol.l2);
  CHECK(std::abs(result.norm() - 1.0) <= tol.l2);
  CHECK(std::abs(overlap) >= 1.0 - 1e-5);  // Raw 精确:保真度 ≈ 1
  compqsim::test::require_fp32_amplitudes_close(got, want, tol);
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
          "[dist][window][prefetch]") {
  namespace comm = compqsim::communication;
  const auto info = compqsim::execution_session_info();
  if (info.size < 2 || info.size > 8) return;

  // Keep the real MPI exchange and observe whether publication advances
  // between begin and complete. Make the first poll miss deterministically,
  // irrespective of how fast a peer or GPU happens to be.
  struct ObservedExchange final : comm::BlockExchange {
    comm::RcclBlockExchange& mpi;
    const compqsim::RunStats& stats;
    unsigned started = 0, deferred = 0;
    std::uint64_t last_begin = 0;
    bool saw_lookahead = false;
    ObservedExchange(comm::RcclBlockExchange& m, const compqsim::RunStats& s)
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

  const compqsim::RuntimeSwitches switches{};
  auto context = compqsim::create_execution_context(options, plan, {}, switches, info.size);
  REQUIRE(context->stage_pipeline_enabled());
  const auto id = comm::allocate_run_id();
  compqsim::CompressedState state(plan.layout, info.rank, info.size, id);
  compqsim::initialize_state(state, options, *context);
  {
    compqsim::runtime::SessionTransportRequest request;
    request.device_id = options.device_id;
    request.device_memory_budget_mb = options.device_memory_budget_mb;
    compqsim::runtime::ensure_session_transport(request);
  }
  comm::RcclExchangeConfig config;
  config.device_id = options.device_id;
  compqsim::runtime::MemoryPayloadPort port;
  comm::RcclBlockExchange mpi(comm::detail::session_bulk_slot().transport.get(), &port, config);
  ObservedExchange exchange(mpi, context->stats());
  auto distribution = compqsim::execute_distributed(
      plan, state, options, *context, exchange, compqsim::WindowScheduler(info.size), switches);
  const auto& stats = context->stats();
  REQUIRE(stats.compression_trials.size() == plan.stages.size());
  for (const auto& trial : stats.compression_trials) CHECK_FALSE(trial.exact);
  CHECK(exchange.started > plan.stages.size());
  CHECK(comm::allreduce_max_u64(mpi.waves_submitted()) > 0);
#if COMPQSIM_CONTRACT_CHECKS
  CHECK(exchange.deferred > 0);
#else
  // C5 后继提供器:发布在 complete 前推进(安全点接管),两构建 deferred>0。
  CHECK(exchange.saw_lookahead);
  CHECK(exchange.deferred > 0);
#endif
  auto result = compqsim::detail::make_simulation_result(
      {std::move(state), std::move(distribution), 0., stats, options, id, options.device_id});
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
  // RCCL 固定占用(comm ~478MiB + 双 arena)下紧设备预算在 transport 创建/占用
  // 复核阶段一致拒绝(计划 C6);通过创建但 Host 不足以容纳集中后持久增量时
  // 仍在窗口准入拒绝。np>=4 时少组多 rank 集中触发窗口拒绝;np<=2 组数足够,
  // 紧预算路径不触发。
  const World w = world();
  const Circuit circuit = layered_random_circuit(22, 3, 777u);

  if (w.size >= 2) {
    // (a) 低于 comm+arena 的创建拒绝(数值按 GATE0 实测重定,不跳过断言)。
    Options tiny;
    tiny.codec = "raw";
    tiny.block_qubits = 19;
    tiny.group_qubits = 21;
    tiny.device_memory_budget_mb = 26;
    tiny.host_memory_budget_mb = 21;
    bool rejected = false;
    std::string message;
    try {
      auto result = compqsim::simulate(circuit, tiny);
    } catch (const compqsim::UniformConfigError& error) {
      rejected = true;
      message = error.what();
    }
    REQUIRE(rejected);
    CHECK(message.find("budget") != std::string::npos);
  }

  if (w.size >= 4) {
    // (b) 通过创建、触发窗口准入拒绝:设备自动预算,Host 仅容上下文
    // (pinned ~16MiB)而非 16MiB 输出组的持久集中增量。
    Options tight;
    tight.codec = "raw";
    tight.block_qubits = 19;
    tight.group_qubits = 21;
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


TEST_CASE("Native codec with quota only on rank zero reproduces Bell amplitudes", "[dist][native]") {
  const auto w = world();
  CircuitBuilder cb(10);
  cb.h(0).cnot(0, 9);
  const auto c = cb.build();
  Options o;
  o.codec = "native";
  o.block_qubits = 4;
  o.group_qubits = 6;
  if (w.rank == 0) o.device_memory_budget_mb = 4096;
  auto result = compqsim::simulate(c, o);
  const auto values = result.amplitudes(
      std::vector<std::uint64_t>{0ULL, (1ULL << 9) | 1ULL, 1ULL, (1ULL << 9)});
  const double expected = 1.0 / std::sqrt(2.0);
  REQUIRE(values.size() == 4);
  REQUIRE(std::abs(values[0].real() - expected) < 1e-3);
  REQUIRE(std::abs(values[0].imag()) < 1e-3);
  REQUIRE(std::abs(values[1].real() - expected) < 1e-3);
  REQUIRE(std::abs(values[1].imag()) < 1e-3);
  REQUIRE(std::abs(values[2].real()) < 1e-3);
  REQUIRE(std::abs(values[2].imag()) < 1e-3);
  REQUIRE(std::abs(values[3].real()) < 1e-3);
  REQUIRE(std::abs(values[3].imag()) < 1e-3);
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
  // digest admission term mismatch). 契约构建强制共同参与(计划 Step 0.3):
  // 异预算一起完成且数值正确,随后会话仍可复用。
  {
    Options local = base;
    local.window_host_budget_mb = (w.rank % 2 == 0) ? 1 : 0;
#if COMPQSIM_CONTRACT_CHECKS
    auto result = compqsim::simulate(circuit, local);
    CHECK(std::abs(result.norm() - 1.0) <=
          compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
#else
    expect_uniform(local, "digest mismatch");
#endif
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

#if COMPQSIM_TESTS_WITH_NATIVE_CODEC
namespace {

struct StagePrefetchObserverGuard {
  compqsim::window_detail::StagePrefetchObserver observer;
  StagePrefetchObserverGuard() {
    compqsim::window_detail::set_stage_prefetch_observer_for_test(&observer);
  }
  ~StagePrefetchObserverGuard() {
    compqsim::window_detail::set_stage_prefetch_observer_for_test(nullptr);
  }
};

// 构造全局 X^n 对称多层电路,在多阶段配对调度下可触发跨阶段预取。
Circuit build_x_symmetric_multistage_circuit(int n_qubits, int layers,
                                             int active_qubits = -1,
                                             bool break_last_layer_symmetry = false) {
  if (active_qubits < 0) active_qubits = n_qubits;
  CircuitBuilder b(n_qubits);
  for (int q = 0; q < active_qubits; ++q) b.h(q);
  for (int layer = 0; layer < layers; ++layer) {
    // 每层选用不同跨距的 RZZ(CX-RZ-CX) 迫使 planner 切分为多个相邻 stage。
    const int stride = 1 + ((layer * 5 + 3) % (active_qubits - 1));
    for (int q = 0; q < active_qubits; ++q) {
      const int target = (q + stride) % active_qubits;
      if (q < target) {
        b.cnot(q, target);
        b.rz(0.25 + 0.05 * layer, target);
        b.cnot(q, target);
      }
    }
    if (break_last_layer_symmetry && layer + 1 == layers) {
      for (int q = 0; q < active_qubits; ++q) b.rz(0.37 + 0.02 * q, q);
    } else {
      for (int q = 0; q < active_qubits; ++q) b.rx(0.41 + 0.03 * layer, q);
    }
  }
  return b.build();
}

}  // namespace

TEST_CASE("two-node Release cross-stage prefetch empirical matrix",
          "[dist][multinode][stage-prefetch]") {
  const World w = world();
  const auto mesh = compqsim::communication::session_topology();
#if COMPQSIM_CONTRACT_CHECKS
  return;
#endif
  if (!mesh || mesh->node_count != 2 || !mesh->homogeneous() || w.size < 2) {
    return;
  }

  // 选择 n_qubits / group_qubits 使 group_count = 2 * R,落入 [2R, 4R] 预取区间。
  int log2_r = 0;
  while ((1 << log2_r) < w.size) ++log2_r;
  REQUIRE((1 << log2_r) == w.size);
  const int n_qubits = 18 + (log2_r >= 2 ? 2 : 0);
  const int group_qubits = n_qubits - (log2_r + 1);
  const int block_qubits = 10;
  REQUIRE(block_qubits < group_qubits);
  REQUIRE((1u << (n_qubits - group_qubits)) == static_cast<unsigned>(2 * w.size));

  auto base_options = [&]() {
    Options opt;
    opt.block_qubits = block_qubits;
    opt.group_qubits = group_qubits;
    opt.fidelity_error_budget = 1e-3;
    return opt;
  };

  auto sum_u64 = [](std::uint64_t v) {
    compqsim::communication::allreduce_sum_u64_span(&v, 1);
    return v;
  };
  auto min_u64 = [](std::uint64_t v) {
    return compqsim::communication::allreduce_min_u64(v);
  };
  auto max_u64 = [](std::uint64_t v) {
    return compqsim::communication::allreduce_max_u64(v);
  };

  // 场景 1 & 场景 5 & 场景 6:
  // 满足完整条件 + 连续多阶段满足条件 + 已提前发送块不被普通交换重发。
  const Circuit sym_multi = build_x_symmetric_multistage_circuit(n_qubits, 5);
  {
    StagePrefetchObserverGuard guard;
    const auto opt = base_options();
    auto res = simulate(sym_multi, opt);
    const auto& obs = guard.observer;

    const std::uint64_t min_stages = min_u64(obs.stages_started);
    const std::uint64_t max_stages = max_u64(obs.stages_started);
    const std::uint64_t total_sent = sum_u64(obs.packets_sent);
    const std::uint64_t total_recv = sum_u64(obs.packets_received);
    const std::uint64_t total_consumed = sum_u64(obs.packets_consumed);
    const std::uint64_t total_dedup = sum_u64(obs.duplicates_suppressed);

    // 场景 1: 所有 rank 一致启动跨阶段预取,实际发送并消费非空载荷。
    CHECK(min_stages == max_stages);
    CHECK(min_stages >= 2);  // 场景 5: 连续多阶段满足条件。
    CHECK(total_sent > 0);
    CHECK(total_recv == total_sent);
    CHECK(total_consumed == total_recv);
    // 场景 6: 已提前发送的块在普通交换中被精确去重,不向同一目标重发。
    CHECK(total_dedup == total_sent);
    const double base_norm = res.norm();
    CHECK(std::abs(base_norm - 1.0) <= 0.05);

    // 场景 2: 任一 rank 设置显式设备预算 -> 全体 rank 关闭跨阶段预取。
    StagePrefetchObserverGuard budget_guard;
    Options budget_opt = base_options();
    if (w.rank == 0) budget_opt.device_memory_budget_mb = 4096;
    auto budget_res = simulate(sym_multi, budget_opt);
    CHECK(max_u64(budget_guard.observer.stages_started) == 0);
    CHECK(sum_u64(budget_guard.observer.packets_sent) == 0);
    CHECK(sum_u64(budget_guard.observer.packets_received) == 0);
    CHECK(sum_u64(budget_guard.observer.packets_consumed) == 0);
    CHECK(sum_u64(budget_guard.observer.duplicates_suppressed) == 0);
    CHECK(std::abs(budget_res.norm() - base_norm) <= 1e-3);
  }

  // 场景 3: 后继阶段不满足配对条件 -> 不触发跨阶段预取。
  {
    CircuitBuilder b(n_qubits);
    for (int q = 0; q < n_qubits; ++q) b.h(q);
    // 前半段仅在低 group_qubits 内局部作用且保持 X^n 对称 -> 单一配对 stage。
    b.cnot(0, 1);
    b.rz(0.27, 1);
    b.cnot(0, 1);
    // 后半段用 RZ + RY 彻底破坏全部 X/Y/Z Pauli 对称性并跨最高外层比特纠缠 -> 后继 stage 非配对。
    for (int q = 0; q < n_qubits; ++q) {
      b.rz(0.37 + 0.02 * q, q);
      b.ry(0.29 + 0.01 * q, q);
    }
    b.cnot(0, n_qubits - 1);
    b.cnot(1, n_qubits - 2);
    const Circuit asym_next = b.build();
    StagePrefetchObserverGuard guard;
    auto res = simulate(asym_next, base_options());
    CHECK(max_u64(guard.observer.stages_started) == 0);
    CHECK(sum_u64(guard.observer.packets_sent) == 0);
    CHECK(std::abs(res.norm() - 1.0) <= 0.05);
  }

  // 场景 4: 部分 rank 无可发块(高外层比特恒为 |0>,对应全零块) -> 集体顺序仍一致。
  {
    const Circuit partial_zero =
        build_x_symmetric_multistage_circuit(n_qubits, 4, n_qubits - 1, false);
    StagePrefetchObserverGuard guard;
    auto res = simulate(partial_zero, base_options());
    const auto& obs = guard.observer;
    const std::uint64_t min_stages = min_u64(obs.stages_started);
    const std::uint64_t max_stages = max_u64(obs.stages_started);
    const std::uint64_t total_sent = sum_u64(obs.packets_sent);
    const std::uint64_t total_recv = sum_u64(obs.packets_received);
    const std::uint64_t total_consumed = sum_u64(obs.packets_consumed);

    CHECK(min_stages == max_stages);
    CHECK(min_stages >= 1);
    CHECK(min_u64(obs.packets_sent) == 0);
    CHECK(max_u64(obs.packets_sent) > 0);
    CHECK(total_recv == total_sent);
    CHECK(total_consumed == total_recv);
    CHECK(std::abs(res.norm() - 1.0) <= 0.05);
  }
}
#endif
