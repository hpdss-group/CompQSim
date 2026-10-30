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
#include "hip/support/hip_diff_helpers.hpp"
#include "hip/support/runtime_options.hpp"
#include "hip/support/window_budget_case.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::ExecutionContext;
using compqsim::Options;
using compqsim::SimulationResult;
using C = std::complex<double>;

namespace {

Options hipsz_options(std::size_t b, std::size_t g, double eb) {
  auto options = compqsim::test::runtime_options(b, g, "hipsz", eb);
  options.hipsz_layout = compqsim::HipSZLayout::kPlanar;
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


}  // namespace

TEST_CASE("interleaved ABS empty circuit retains original encoded seed and zero templates",
          "[runtime][hipsz-interleaved][stage-storage]") {
  const auto circuit = CircuitBuilder(14).build();
  auto options = compqsim::test::runtime_options(12, 13, "hipsz", 1e-6);
  REQUIRE(compqsim::plan(circuit, options).stages.empty());
  auto result = compqsim::simulate(circuit, options);
  REQUIRE(result.stats().encode_round_error_bounds.size() == 1);
  CHECK(result.stats().encode_round_error_bounds.front() == options.abs_error_bound);
  CHECK(result.stats().stage_storage.empty());
  CHECK(result.stats().native_compress_calls == 2);  // One zero template, one |0> block.
  const auto storage = result.storage_summary();
  CHECK(storage.block_count == 4);
  CHECK(storage.interleaved_blocks == 4);
  CHECK(storage.zero_blocks == 0);
  CHECK(storage.raw_blocks == 0);
  CHECK(storage.planar_blocks == 0);
  CHECK(storage.payload_bytes >= 4 * 1024);
  CHECK(storage.serialized_state_bytes == storage.payload_bytes + 4 * 31);
  const auto values = compqsim::test::all_amplitudes(result, 14);
  REQUIRE(values.size() == (std::size_t{1} << 14));
  CHECK(std::abs(values[0] - C{1.0, 0.0}) <= 1e-6);
  for (std::size_t i = 1; i < values.size(); ++i) CHECK(values[i] == C{});
}

TEST_CASE("interleaved ABS preserves multi-stage FP32 simulation and complete storage",
          "[runtime][hipsz-interleaved][stage-storage]") {
  CircuitBuilder builder(14);
  for (unsigned q = 0; q < 14; ++q) builder.ry(.13 + .031*q, q).rz(-.17 + .017*q, q);
  builder.cnot(0, 12).ry(.37, 13).cnot(3, 12).rx(.23, 13).ry(-.31, 12);
  const auto circuit = builder.build();
  auto options = compqsim::test::runtime_options(12, 13, "hipsz", 1e-6);
  const auto planned = compqsim::plan(circuit, options);
  REQUIRE(planned.stages.size() >= 2);
  const auto reference = compqsim::test::reference_statevector(circuit);
  auto result = compqsim::simulate(circuit, options);
  const auto values = compqsim::test::all_amplitudes(result, 14);
  std::complex<double> overlap{};
  for (std::size_t i = 0; i < values.size(); ++i) overlap += std::conj(reference[i]) * values[i];
  const double h = 1.0 - std::abs(1.0 - std::norm(overlap));
  CHECK(h >= .999);
  const auto storage = result.storage_summary();
  CHECK(storage.interleaved_blocks > 0);
  CHECK(storage.planar_blocks == 0);
  CHECK(storage.block_count == storage.raw_blocks + storage.zero_blocks + storage.interleaved_blocks);
  CHECK(storage.serialized_state_bytes == storage.payload_bytes +
        21 * storage.block_count + 10 * storage.interleaved_blocks);
  // Native ABS has no controller trials; its completed states still use the
  // same payload-plus-envelope denominator as H, without counting init.
  CHECK(result.stats().compression_trials.empty());
  const auto& stages = result.stats().stage_storage;
  REQUIRE(stages.size() == planned.stages.size());
  for (std::size_t i = 0; i < stages.size(); ++i) {
    CHECK(stages[i].stage == i);
    CHECK(stages[i].raw_bytes == (std::uint64_t{1} << 14) * sizeof(compqsim::StateAmplitude));
    CHECK(stages[i].stored_bytes >= storage.block_count * 21);
  }
  CHECK(stages.back().stored_bytes == storage.serialized_state_bytes);
}

TEST_CASE("interleaved ABS retains exact Raw on unsafe quantization and packet expansion",
          "[runtime][hipsz-interleaved]") {
  for (const unsigned bits : {5u, 12u}) {
    const double bound = bits == 5 ? 1e-6 : 1e-12;
    const auto circuit = CircuitBuilder(bits).h(0).ry(.37, bits - 1).cnot(0, bits - 1).build();
    auto options = compqsim::test::runtime_options(bits, bits, "hipsz", bound);
    auto compressed = compqsim::simulate(circuit, options);
    const auto storage = compressed.storage_summary();
    CHECK(storage.raw_blocks == 1);
    CHECK(storage.interleaved_blocks == 0);
    auto raw = compqsim::simulate(circuit, compqsim::test::runtime_options(bits, bits));
    CHECK(compqsim::test::all_amplitudes(compressed, bits) ==
          compqsim::test::all_amplitudes(raw, bits));
  }
}

TEST_CASE("hipsz tiny blocks retain exact raw or zero planes", "[runtime][hipsz]") {
  // b=5:原生平面包大于 Raw 平面；保留 Raw/Zero 平面，结果不含量化误差。
  const Circuit circuit = CircuitBuilder(8).h(0).cnot(0, 5).t(3).rz(0.5, 7).build();
  const Options options = hipsz_options(5, 7, 1e-6);
  auto result = compqsim::simulate(circuit, options);

  // 每个真实原生尝试都记录；无收益的候选必须恢复原平面。
  CHECK(result.stats().native_compress_calls > 0);
  REQUIRE(result.stats().encode_round_error_bounds.size() >= 2);  // exact init + stage
  CHECK(result.stats().encode_round_error_bounds.front() == 0.0);

  // 全回退 → 无压缩误差:对参考解释器达到 Raw 级容差。
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  compqsim::test::require_fp32_amplitudes_close(compqsim::test::all_amplitudes(result, 8), want);
  auto raw_result = compqsim::simulate(circuit, compqsim::test::runtime_options(5, 7));
  CHECK(compqsim::test::all_amplitudes(result, 8) ==
        compqsim::test::all_amplitudes(raw_result, 8));
}

TEST_CASE("hipsz unsafe error bound retains planes exactly", "[runtime][hipsz]") {
  // eb=1e-12,|amp|~0.7:量化不安全 → Raw/Zero 平面，不调用原生量化。
  const Circuit circuit = CircuitBuilder(8).h(0).cnot(0, 4).h(2).build();
  const Options options = hipsz_options(8, 10, 1e-12);
  auto result = compqsim::simulate(circuit, options);
  CHECK(result.stats().native_compress_calls == 0);
  compqsim::test::require_fp32_amplitudes_close(
      compqsim::test::all_amplitudes(result, 8), compqsim::test::reference_statevector(circuit));
  auto raw_result = compqsim::simulate(circuit, compqsim::test::runtime_options(8, 10));
  CHECK(compqsim::test::all_amplitudes(result, 8) ==
        compqsim::test::all_amplitudes(raw_result, 8));
}

TEST_CASE("hipsz engages for large blocks within the error budget", "[runtime][hipsz]") {
  // n=14, b=10, g=12:初始化精确保留，门执行后才尝试有损编码。
  CircuitBuilder builder(14);
  builder.h(0).cnot(0, 11).cnot(0, 12).cnot(0, 13).t(1).rz(0.3, 5);
  const Circuit circuit = builder.build();

  const double eb = 1e-6;
  const Options options = hipsz_options(10, 12, eb);
  auto result = compqsim::simulate(circuit, options);
  CHECK(result.stats().native_compress_calls > 0);
  REQUIRE_FALSE(result.stats().encode_round_error_bounds.empty());
  CHECK(result.stats().encode_round_error_bounds.front() == 0.0);

#if COMPQSIM_PROFILING
  const auto& stats = result.stats();
  INFO("encode hipsz=" << stats.encode_calls_hipsz << " raw=" << stats.encode_calls_raw
                      << " fallbacks=" << stats.raw_fallbacks);
  CHECK(stats.encode_calls_hipsz > 0);
#else
  const auto& stats = result.stats();
#endif

  // 误差预算:‖ψ−ψ_ref‖₂ ≤ Σ_r ε_r · √(2N) + bound_fp(共享判据)。
  const std::size_t n = 14;
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = compqsim::test::all_amplitudes(result, n);
  const double bound_codec =
      compqsim::test::encode_error_l2_bound(stats.encode_round_error_bounds,
                                            std::uint64_t{1} << n);
  const double err = compqsim::test::l2_error(got, want);
  INFO("err=" << err << " bound_codec=" << bound_codec);
  CHECK(err <= bound_codec + compqsim::test::fp32_tolerance(circuit.ops.size()).l2);

  // 范数漂移记录(不做重归一化):漂移同样受编码误差界约束。
  CHECK(std::abs(result.norm() - 1.0) <= bound_codec + compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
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
  const std::vector<C> got = compqsim::test::all_amplitudes(result, 12);
  CHECK(compqsim::test::l2_error(got, want) <=
        compqsim::test::encode_error_l2_bound(
            result.stats().encode_round_error_bounds, std::uint64_t{1} << 12) +
            compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
}

TEST_CASE("hipsz streaming init never materializes a dense host state", "[runtime][hipsz]") {
  // 以初始化期间 Host 暂存峰值统计断言(不以最终压缩率反推)。
  const Circuit circuit = CircuitBuilder(14).h(0).cnot(0, 11).build();
  const Options options = hipsz_options(10, 12, 1e-6);

  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  compqsim::initialize_state(state, options, *context);

  const std::uint64_t dense_bytes = (std::uint64_t{1} << 14) * 8;
  const auto storage = state.storage_statistics();
  REQUIRE(context->stats().encode_round_error_bounds.size() == 1);
  CHECK(context->stats().encode_round_error_bounds.front() == 0.0);
  CHECK(context->stats().native_compress_calls == 0);
  CHECK(state.read_held(0).meta.codec == compqsim::compression::kCodecRaw);
  for (compqsim::BlockId id = 1; id < p.layout.num_blocks(); ++id) {
    CHECK(state.read_held(id).meta.codec == compqsim::compression::kCodecZero);
    CHECK(state.read_held(id).meta.payload_len == 0);
    CHECK(state.read_held(id).payload.null());
  }
  INFO("payload=" << storage.payload_bytes << " peak=" << storage.peak_transient_bytes
                  << " dense=" << dense_bytes);
  // 峰值 = 持久载荷 + 单块暂存,远小于全稠密态。峰值为统计字段:仅契约/
  // 统计构建维护(正式构建恒 0,断言只在维护它的构建中有意义)。
#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
  CHECK(storage.peak_transient_bytes < dense_bytes / 2);
#endif
  CHECK(storage.payload_bytes < dense_bytes);
}

TEST_CASE("mixed per-block codec decodes by its own metadata", "[runtime][hipsz]") {
  // 大块 engage hipSZ 后,把一个块手工改写为 Raw(载荷 = 该块解码后的字节),
  // 查询仍正确:解码按块自身元数据分派,不依赖全局 codec。
  const Circuit circuit = CircuitBuilder(14).h(0).cnot(0, 11).t(2).build();
  const Options options = hipsz_options(10, 12, 1e-6);

  DistRun run = run_dist(circuit, options);
  auto& state = run.state;
  auto& context = run.context;
  REQUIRE(state.storage_statistics().block_count == (std::uint64_t{1} << 4));

  // 用查询上下文解出块 0 的字节(与结果查询同一路径)。
  const compqsim::StateLayout& layout = state.layout();
  const compqsim::compression::CompressedBlock& block0 = state.read_held(0);
  REQUIRE(block0.meta.codec == compqsim::compression::kCodecHipSZ);
  auto query_ctx = compqsim::create_query_context(options, layout);
  query_ctx->upload_block(0, block0.meta, state.host_materialize(0),
                          block0.meta.payload_len);
  query_ctx->decode_block(0, block0.meta);
  std::vector<std::byte> decoded(static_cast<std::size_t>(layout.block_bytes()));
  query_ctx->read_workspace(decoded.data(), layout.block_bytes());
  query_ctx->synchronize();

  // 手工把块 0 改写为 Raw(其载荷即上面解出的字节)。
  compqsim::compression::CompressedBlock raw_block;
  raw_block.id = 0;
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

  // 混合状态查询:块 0 走 Raw 路径,其余走 hipSZ;与参考态在误差预算内。
  compqsim::StageDistribution final_dist =
      compqsim::StageDistribution::initial(state.layout(), 1);
  auto result = compqsim::make_simulation_result(std::move(state), std::move(final_dist),
                                                 circuit.global_phase,
                                                 context->stats(), options,
                                                 /*run_id=*/1);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = compqsim::test::all_amplitudes(result, 14);
  CHECK(compqsim::test::l2_error(got, want) <=
        compqsim::test::encode_error_l2_bound(
            result.stats().encode_round_error_bounds, std::uint64_t{1} << 14) +
            compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
}

TEST_CASE("hipsz result queries use lazy device decode and stay correct", "[runtime][hipsz]") {
  const Circuit circuit = CircuitBuilder(10).h(0).cnot(0, 8).rz(0.7, 4).t(9).build();
  const Options options = hipsz_options(8, 10, 1e-6);
  auto result = compqsim::simulate(circuit, options);

  // 查询发生在模拟返回之后(结果拥有最终态与自有解码资源)。
  CHECK(std::abs(result.norm() - 1.0) < 1e-6);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const std::vector<C> got = compqsim::test::all_amplitudes(result, 10);
  CHECK(compqsim::test::l2_error(got, want) <=
        compqsim::test::encode_error_l2_bound(
            result.stats().encode_round_error_bounds, std::uint64_t{1} << 10) +
            compqsim::test::fp32_tolerance(circuit.ops.size()).l2);
  CHECK(std::abs(result.z_expectation({0}) - 0.0) < 1e-3);  // H(0) 后 ⟨Z⟩≈0
}

TEST_CASE("hipsz window budget activation leaves published outputs byte-identical",
          "[runtime][hipsz]") {
  // ①输出独立性回归,hipSZ 腿:预算路径启用(足迹 + Allreduce 准入)与
  // 不限窗产出逐字节一致(编码按块独立且确定,窗口划分不得改变已发布
  // 载荷;池槽复用不覆盖)。电路与比较循环与 raw 腿共享
  //(support/window_budget_case.hpp)。
  const Circuit circuit = compqsim::test::window_budget_circuit();
  const Options wide = hipsz_options(8, 10, 1e-6);  // 16 块,4 组
  Options narrow = wide;
  narrow.window_host_budget_mb = 1;  // 启用准入路径(足印 ≪ 预算,不缩窗)

  const DistRun a = run_dist(circuit, wide);
  const DistRun b = run_dist(circuit, narrow);
  compqsim::test::require_budget_equivalence(a, b);
}
