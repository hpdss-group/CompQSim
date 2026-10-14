// hipSZ 编码状态 × Runtime/HIP 执行(仅 COMPQSIM_WITH_HIPSZ=ON 构建编入)。
// 覆盖:编码守护与逐块 Raw 回退(小块元数据开销、量化不安全配置)、
// 混合编码按块自身元数据解码、全零块解码陷阱(|0..0> 起步多 Stage)、
// 流式初始化(Host 峰值不出现全稠密态)、误差预算(Σ_r ε_r · √(2N) +
// bound_fp;bound_fp 由 Raw 路径实测标定,口径见 dev-doc 验收记录)、
// 结果查询的延迟设备解码。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>

#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "communication/wire_format.hpp"
#include "memory/memory_manager.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "planner/planner.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_driver.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::ExecutionContext;
using compqsim::Options;
using compqsim::SimulationResult;
using C = std::complex<double>;

namespace {

// Raw 路径实测标定的浮点执行误差预算(测试预算,非理论界;
// 口径:MQT 49 金值 + 参考解释器对照的最大二范数偏差量级 + 余量)。
constexpr double kBoundFp = 1e-10;

double l2_error(const std::vector<C>& got, const std::vector<C>& want) {
  double sum = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double dre = got[i].real() - want[i].real();
    const double dim = got[i].imag() - want[i].imag();
    sum += dre * dre + dim * dim;
  }
  return std::sqrt(sum);
}

Options hipsz_options(std::size_t b, std::size_t g, double eb) {
  Options options;
  options.device_id = 0;  // 驱动级组合不含装配层解析,显式指定设备 0
  options.block_qubits = b;
  options.group_qubits = g;
  options.codec = "hipsz";
  options.abs_error_bound = eb;
  return options;
}

// 驱动级组合(与 simulate 生产路径同一 execute_distributed;R=1 分片)。
struct DistRun {
  compqsim::CompressedState state;
  std::unique_ptr<ExecutionContext> context;
};
DistRun run_dist(const Circuit& circuit, const Options& options) {
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  compqsim::initialize_state(state, options, *context);
  compqsim::communication::ExchangeConfig cfg;
  cfg.message_bound = compqsim::communication::message_upper_bound(
      options.aggregate_bytes, options.codec, p.layout.block_qubits);
  compqsim::communication::MpiBlockExchange exchange(cfg);
  { const compqsim::WindowScheduler scheduler(state.shard_size()); compqsim::execute_distributed(p, state, options, *context, exchange, scheduler); }
  return DistRun{std::move(state), std::move(context)};
}

std::vector<C> full_state(SimulationResult& result, std::size_t n) {
  const std::uint64_t dim = std::uint64_t{1} << n;
  std::vector<std::uint64_t> indices(dim);
  for (std::uint64_t i = 0; i < dim; ++i) {
    indices[static_cast<std::size_t>(i)] = i;
  }
  return result.amplitudes(indices);
}

}  // namespace

TEST_CASE("hipsz tiny blocks fall back to raw and stay exact", "[runtime][hipsz]") {
  // b=5:nbEle=64,元数据区 1024B ≥ raw 512B → 逐块回退,结果应为精确 Raw。
  const Circuit circuit = CircuitBuilder(8).h(0).cnot(0, 5).t(3).rz(0.5, 7).build();
  const Options options = hipsz_options(5, 7, 1e-6);
  auto result = compqsim::simulate(circuit, options);

  // 计数断言仅在统计构建;误差轮次恒记录。
#if COMPQSIM_PROFILING
  const auto& stats = result.stats();
  // 计数语义:raw_fallbacks(hipSZ 尝试后回退)与 encode_calls_raw(直接
  // raw 编码)分开计;小块全部回退。
  CHECK(stats.encode_calls_hipsz == 0);
  CHECK(stats.raw_fallbacks > 0);
  CHECK(stats.encode_calls_raw + stats.raw_fallbacks > 0);
#endif
  CHECK(result.stats().encode_round_error_bounds.size() >= 2);  // init + stage

  // 全回退 → 无压缩误差:对参考解释器达到 Raw 级容差。
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  compqsim::test::require_amplitudes_close(full_state(result, 8), want);
}

TEST_CASE("hipsz unsafe error bound falls back per block", "[runtime][hipsz]") {
  // eb=1e-12,|amp|~0.7:量化不安全 → 每块回退 Raw(有限但超支持域 ⇒ 回退,
  // 不是模拟失败)。结果应与 Raw 同级精确。
  const Circuit circuit = CircuitBuilder(8).h(0).cnot(0, 4).h(2).build();
  const Options options = hipsz_options(8, 10, 1e-12);
  auto result = compqsim::simulate(circuit, options);
#if COMPQSIM_PROFILING
  CHECK(result.stats().raw_fallbacks > 0);
#endif
  compqsim::test::require_amplitudes_close(
      full_state(result, 8), compqsim::test::reference_statevector(circuit));
}

TEST_CASE("hipsz engages for large blocks within the error budget", "[runtime][hipsz]") {
  // n=14, b=10, g=12:2 段 + 初始化 = 3 个编码轮次,全部 engage。
  CircuitBuilder builder(14);
  builder.h(0).cnot(0, 11).cnot(0, 12).cnot(0, 13).t(1).rz(0.3, 5);
  const Circuit circuit = builder.build();

  const double eb = 1e-6;
  const Options options = hipsz_options(10, 12, eb);
  auto result = compqsim::simulate(circuit, options);

#if COMPQSIM_PROFILING
  const auto& stats = result.stats();
  INFO("encode hipsz=" << stats.encode_calls_hipsz << " raw=" << stats.encode_calls_raw
                      << " fallbacks=" << stats.raw_fallbacks);
  CHECK(stats.encode_calls_hipsz > 0);
#else
  const auto& stats = result.stats();
#endif

  // 误差预算:‖ψ−ψ_ref‖₂ ≤ Σ_r ε_r · √(2N) + bound_fp。
  const std::size_t n = 14;
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = full_state(result, n);
  double sum_eb = 0.0;
  for (const double round_eb : stats.encode_round_error_bounds) {
    sum_eb += round_eb;
  }
  const double bound_codec = sum_eb * std::sqrt(2.0 * static_cast<double>(std::uint64_t{1} << n));
  const double err = l2_error(got, want);
  INFO("err=" << err << " bound_codec=" << bound_codec << " sum_eb=" << sum_eb);
  CHECK(err <= bound_codec + kBoundFp);

  // 范数漂移记录(不做重归一化):漂移同样受编码误差界约束。
  CHECK(std::abs(result.norm() - 1.0) <= bound_codec + kBoundFp);
}

TEST_CASE("hipsz zero blocks decode correctly from |0..0> across stages", "[runtime][hipsz]") {
  // |0..0> 初始态绝大多数块全零 → rate-0 块;多 Stage 重物化时若解码缺
  // memset 0,残留毒化值即暴露。n=12, b=8。
  CircuitBuilder builder(12);
  builder.h(0).cnot(0, 9).cnot(0, 10).cnot(0, 11).t(3);
  const Circuit circuit = builder.build();

  const Options options = hipsz_options(8, 10, 1e-6);
  auto result = compqsim::simulate(circuit, options);

  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = full_state(result, 12);
  double sum_eb = 0.0;
  for (const double round_eb : result.stats().encode_round_error_bounds) {
    sum_eb += round_eb;
  }
  const double bound_codec = sum_eb * std::sqrt(2.0 * 4096.0);
  CHECK(l2_error(got, want) <= bound_codec + kBoundFp);
}

TEST_CASE("hipsz streaming init never materializes a dense host state", "[runtime][hipsz]") {
  // 以初始化期间 Host 暂存峰值统计断言(不以最终压缩率反推)。
  const Circuit circuit = CircuitBuilder(14).h(0).cnot(0, 11).build();
  const Options options = hipsz_options(10, 12, 1e-6);

  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  compqsim::initialize_state(state, options, *context);

  const std::uint64_t dense_bytes = (std::uint64_t{1} << 14) * 16;
  const auto storage = state.storage_statistics();
  INFO("payload=" << storage.payload_bytes << " peak=" << storage.peak_transient_bytes
                  << " dense=" << dense_bytes);
  // 峰值 = 持久载荷 + 单块暂存,远小于全稠密态。峰值为统计字段:仅契约/
  // 统计构建维护(正式构建恒 0,断言只在维护它的构建中有意义)。
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
  CHECK(storage.peak_transient_bytes < dense_bytes / 2);
#endif
  CHECK(storage.payload_bytes < dense_bytes);
  CHECK(context->stats().init_wall_ms >= 0.0);
}

TEST_CASE("mixed per-block codec decodes by its own metadata", "[runtime][hipsz]") {
  // 大块 engage hipSZ 后,把一个块手工改写为 Raw(载荷 = 该块解码后的字节),
  // 查询仍正确:解码按块自身元数据分派,不依赖全局 codec。
  const Circuit circuit = CircuitBuilder(12).h(0).cnot(0, 9).t(2).build();
  const Options options = hipsz_options(8, 10, 1e-6);

  DistRun run = run_dist(circuit, options);
  auto& state = run.state;
  auto& context = run.context;
  REQUIRE(state.storage_statistics().block_count == (std::uint64_t{1} << 4));

  // 用查询上下文解出块 3 的字节(与结果查询同一路径)。
  const compqsim::StateLayout& layout = state.layout();
  const compqsim::compression::CompressedBlock& block3 = state.read_held(3);
  REQUIRE(block3.meta.codec == compqsim::compression::kCodecHipSZ);
  auto query_ctx = compqsim::create_query_context(options, layout);
  query_ctx->upload_block(0, block3.meta, state.host_materialize(3),
                          block3.meta.payload_len);
  query_ctx->decode_block(0, block3.meta);
  std::vector<std::byte> decoded(static_cast<std::size_t>(layout.block_bytes()));
  query_ctx->read_workspace(decoded.data(), layout.block_bytes());
  query_ctx->synchronize();

  // 手工把块 3 改写为 Raw(其载荷即上面解出的字节)。
  compqsim::compression::CompressedBlock raw_block;
  raw_block.id = 3;
  raw_block.meta.codec = compqsim::compression::kCodecRaw;
  raw_block.meta.format_version = compqsim::compression::kFormatVersion;
  raw_block.meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  raw_block.meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
  raw_block.meta.params = compqsim::compression::RawParams{};
  raw_block.payload = compqsim::memory::MemoryManager::instance().allocate_payload(
      raw_block.meta.payload_len);
  std::memcpy(compqsim::memory::MemoryManager::instance().host_write(
                  raw_block.payload, raw_block.meta.payload_len),
              decoded.data(), decoded.size());
  state.publish(std::move(raw_block));

  // 混合状态查询:块 3 走 Raw 路径,其余走 hipSZ;与参考态在误差预算内。
  compqsim::StageDistribution final_dist =
      compqsim::StageDistribution::initial(state.layout(), 1);
  auto result = compqsim::make_simulation_result(std::move(state), std::move(final_dist),
                                                 circuit.global_phase,
                                                 context->stats(), options,
                                                 /*run_id=*/1);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = full_state(result, 12);
  double sum_eb = 0.0;
  for (const double round_eb : result.stats().encode_round_error_bounds) {
    sum_eb += round_eb;
  }
  CHECK(l2_error(got, want) <= sum_eb * std::sqrt(2.0 * 4096.0) + kBoundFp);
}

TEST_CASE("hipsz result queries use lazy device decode and stay correct", "[runtime][hipsz]") {
  const Circuit circuit = CircuitBuilder(10).h(0).cnot(0, 8).rz(0.7, 4).t(9).build();
  const Options options = hipsz_options(8, 10, 1e-6);
  auto result = compqsim::simulate(circuit, options);

  // 查询发生在模拟返回之后(结果拥有最终态与自有解码资源)。
  CHECK(std::abs(result.norm() - 1.0) < 1e-6);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = full_state(result, 10);
  double sum_eb = 0.0;
  for (const double round_eb : result.stats().encode_round_error_bounds) {
    sum_eb += round_eb;
  }
  CHECK(l2_error(got, want) <= sum_eb * std::sqrt(2.0 * 1024.0) + kBoundFp);
  CHECK(std::abs(result.z_expectation({0}) - 0.0) < 1e-3);  // H(0) 后 ⟨Z⟩≈0
}

TEST_CASE("hipsz window budget activation leaves published outputs byte-identical",
          "[runtime][hipsz]") {
  // ①输出独立性回归,hipSZ 腿:预算路径启用(足迹 + Allreduce 准入)与
  // 不限窗产出逐字节一致(编码按块独立且确定,窗口划分不得改变已发布
  // 载荷;池槽复用不覆盖)。
  // 注:部分缩窗(0 < admitted < candidate)在当前运行时结构不可达,
  // 本用例验证的是预算启用等价性而非缩窗 —— 依据见 runtime_raw_tests
  // 同名用例注释与 tests/COVERAGE.md"窗口准入缩窗不可达"条目。
  const Circuit circuit = CircuitBuilder(12)
                              .h(0)
                              .cnot(0, 11)
                              .t(5)
                              .cnot(3, 11)
                              .h(11)
                              .cnot(1, 10)
                              .rz(0.4, 7)
                              .build();
  const Options wide = hipsz_options(8, 10, 1e-6);  // 16 块,4 组
  Options narrow = wide;
  narrow.window_host_budget_mb = 1;  // 启用准入路径(足印 ≪ 预算,不缩窗)

  const DistRun a = run_dist(circuit, wide);
  const DistRun b = run_dist(circuit, narrow);
  REQUIRE(a.state.layout().num_blocks() == 16);
  for (compqsim::BlockId id = 0; id < a.state.layout().num_blocks(); ++id) {
    REQUIRE(a.state.read_held(id).meta.payload_len ==
            b.state.read_held(id).meta.payload_len);
    CHECK(std::memcmp(a.state.host_materialize(id),
                      b.state.host_materialize(id),
                      a.state.read_held(id).meta.payload_len) == 0);
  }
}
