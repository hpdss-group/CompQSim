#include "dist_exec_test_fixture.hpp"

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

