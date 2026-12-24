#include "dist_exec_test_fixture.hpp"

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

