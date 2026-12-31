#include "dist_exec_test_fixture.hpp"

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
    // (b) 通过上下文创建、触发初始化联合准入拒绝:Host 仅容上下文
    // (pinned ~16MiB),不足以容纳初始化种子临时量(4MiB)。
    Options init_tight;
    init_tight.codec = "raw";
    init_tight.block_qubits = 19;
    init_tight.group_qubits = 21;
    init_tight.host_memory_budget_mb = 18;
    bool rejected_at_init = false;
    try {
      auto result = compqsim::simulate(circuit, init_tight);
    } catch (const compqsim::UniformConfigError& error) {
      rejected_at_init = true;
      CHECK(std::string(error.what()).find("initialization host budget exceeded") !=
            std::string::npos);
    }
    REQUIRE(rejected_at_init);

    // (c) 通过创建与初始化、触发窗口准入拒绝:设备自动预算,Host 容
    // 上下文(pinned ~16MiB)与单块种子临时量(4MiB),但不容 16MiB 输出组
    // 的持久集中增量。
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


