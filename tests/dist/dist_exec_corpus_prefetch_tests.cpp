#include "dist_exec_test_fixture.hpp"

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
  compqsim::window_detail::StagePrefetchObserver* prev = nullptr;
  StagePrefetchObserverGuard()
      : prev(compqsim::window_detail::stage_prefetch_observer_for_test()) {
    compqsim::window_detail::set_stage_prefetch_observer_for_test(&observer);
  }
  ~StagePrefetchObserverGuard() {
    compqsim::window_detail::set_stage_prefetch_observer_for_test(prev);
  }
  StagePrefetchObserverGuard(const StagePrefetchObserverGuard&) = delete;
  StagePrefetchObserverGuard& operator=(const StagePrefetchObserverGuard&) = delete;
};

// 构造全局 X^n 对称多层电路,在多阶段配对调度下可触发跨阶段预取。
Circuit build_x_symmetric_multistage_circuit(int n_qubits, int layers,
                                             int active_qubits = -1,
                                             bool break_last_layer_symmetry = false) {
  if (active_qubits < 0) active_qubits = n_qubits;
  CircuitBuilder b(n_qubits);
  for (int q = 0; q < active_qubits; ++q) b.h(q);
  for (int layer = 0; layer < layers; ++layer) {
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

template <class T>
void check_unique_and_equal_sets(std::vector<T> a, std::vector<T> b) {
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  CHECK(std::adjacent_find(a.begin(), a.end()) == a.end());
  CHECK(std::adjacent_find(b.begin(), b.end()) == b.end());
  CHECK(a == b);
}

}  // namespace

// 标记为 [.] 避免在单机 dist_exec_np1/2/4/8 中被静默执行并计为 PASS;
// 仅在显式按标签/名称或由独立 2 节点 CTest 触发时运行,拓扑或构建不符时明确失败。
TEST_CASE("two-node Release cross-stage prefetch empirical matrix",
          "[.][dist][multinode][stage-prefetch]") {
  const World w = world();
  const auto mesh = compqsim::communication::session_topology();
#if COMPQSIM_CONTRACT_CHECKS
  FAIL("NOT_APPLICABLE: cross-stage prefetch empirical test requires Release build (CONTRACT=OFF)");
#endif
  REQUIRE(mesh != nullptr);
  REQUIRE(mesh->node_count == 2);
  REQUIRE(mesh->homogeneous());
  REQUIRE(w.size >= 2);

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
  // 满足完整条件 + 连续多阶段触发 + 逐包身份/去重集合精确一致 + 禁用预取同电路振幅对照。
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

    CHECK(min_stages == max_stages);
    CHECK(min_stages >= 2);
    // 明确证明存在相邻连续阶段触发预取(s[i+1] == s[i] + 1),而非仅累计次数 >= 2。
    bool has_consecutive_stages = false;
    for (std::size_t i = 1; i < obs.started_stage_indices.size(); ++i) {
      if (obs.started_stage_indices[i] == obs.started_stage_indices[i - 1] + 1) {
        has_consecutive_stages = true;
        break;
      }
    }
    CHECK(has_consecutive_stages);
    CHECK(total_sent > 0);
    CHECK(total_recv == total_sent);
    CHECK(total_consumed == total_recv);
    CHECK(total_dedup == total_sent);
    // 逐包身份与唯一性校验:
    // 1) 每个 (producer_stage, block, dst_rank) 至多发送一次,且与普通交换去重集合完全一致;
    // 2) 每个 rank 接收到的 (producer_stage, block) 无重复且与下一阶段消费集合完全一致。
    check_unique_and_equal_sets(obs.sent_keys, obs.suppressed_keys);
    check_unique_and_equal_sets(obs.received_keys, obs.consumed_keys);

    const double base_norm = res.norm();
    CHECK(std::abs(base_norm - 1.0) <= 0.05);

    // 场景 2: 任一 rank 设置显式设备预算 -> 全体 rank 关闭跨阶段预取,并与预取版做振幅对照。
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

    // 跨全部 rank 抽样 64 个基态振幅,比对预取版与禁用预取版的相对 L2 误差与保真度代理。
    const std::uint64_t dim = std::uint64_t{1} << n_qubits;
    const std::uint64_t stride = std::max<std::uint64_t>(1, dim / 64);
    double diff_sq = 0.0;
    double ref_sq = 0.0;
    double pref_sq = 0.0;
    std::complex<double> inner{0.0, 0.0};
    for (std::uint64_t idx = 0; idx < dim; idx += stride) {
      const auto a = res.amplitude(idx);
      const auto b = budget_res.amplitude(idx);
      const auto d = a - b;
      diff_sq += std::norm(d);
      pref_sq += std::norm(a);
      ref_sq += std::norm(b);
      inner += std::conj(a) * b;
    }
    if (ref_sq > 0.0 && pref_sq > 0.0) {
      const double rel_l2 = std::sqrt(diff_sq / ref_sq);
      const double sampled_fid = std::abs(inner) / std::sqrt(pref_sq * ref_sq);
      CHECK(rel_l2 <= 0.08);
      CHECK(sampled_fid >= 0.99);
    }
  }

  // 场景 3: 后继阶段不满足配对条件 -> 明确验证规划确为多阶段,且因非配对原因关闭预取。
  {
    CircuitBuilder b(n_qubits);
    for (int q = 0; q < n_qubits; ++q) b.h(q);
    b.cnot(0, 1);
    b.rz(0.27, 1);
    b.cnot(0, 1);
    for (int q = 0; q < n_qubits; ++q) {
      b.rz(0.37 + 0.02 * q, q);
      b.ry(0.29 + 0.01 * q, q);
    }
    b.cnot(0, n_qubits - 1);
    b.cnot(1, n_qubits - 2);
    const Circuit asym_next = b.build();
    const auto planned = compqsim::plan(asym_next, base_options(), w.size);
    REQUIRE(planned.stages.size() >= 2);
    StagePrefetchObserverGuard guard;
    auto res = simulate(asym_next, base_options());
    CHECK(max_u64(guard.observer.stages_started) == 0);
    CHECK(sum_u64(guard.observer.packets_sent) == 0);
    CHECK(std::abs(res.norm() - 1.0) <= 0.05);
  }

  // 场景 4: 部分 rank 无可发块(高外层比特恒为 |0>,对应全零块) -> 集体顺序与逐包身份仍一致。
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
    check_unique_and_equal_sets(obs.sent_keys, obs.suppressed_keys);
    check_unique_and_equal_sets(obs.received_keys, obs.consumed_keys);
    CHECK(std::abs(res.norm() - 1.0) <= 0.05);
  }
}
#endif
