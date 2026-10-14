// 块组执行 Runtime × Raw 恒等编解码(HIP 设备测试,singleton 会话运行)。
// 覆盖:统一执行流程(Raw)、同块/跨块门、多 Stage 串行写回→再物化、
// 上下文跨组复用统计、|0..0> 分片初始化、确定性、不同 b/g 容差一致、
// 失败边界(规划期容量错误先于上下文创建;执行前验证保持已提交状态;
// Host 预算一次性持久检查)。
// 正确性对照:reference_sim(CPU 独立解释器,独立数值来源)与稠密 HIP
// 执行(差分对照,共用执行器);容差采用分级口径。
// 执行组织:window_driver(R=1 分片,交换层 self fast path)—— 与
// simulate() 生产路径同一驱动,仅省略装配层的指纹/容量协调。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/executor.hpp"
#include "backend/hip/executor.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "communication/wire_format.hpp"
#include "memory/memory_manager.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "hip/support/device_amplitude_buffer.hpp"
#include "planner/planner.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "runtime/window_driver.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Amplitude;
using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::ExecutionContext;
using compqsim::ExecutionPlan;
using compqsim::Options;
using compqsim::StateLayout;
using compqsim::initialize_state;
using compqsim::plan;
using C = std::complex<double>;
namespace comm = compqsim::communication;

namespace {

// 把 Raw 编码状态按布局拼回全态向量(解码与写回同一布局规则的读取侧)。
std::vector<C> state_to_vector(const compqsim::CompressedState& state) {
  const StateLayout& layout = state.layout();
  std::vector<C> out(std::size_t{1} << layout.num_qubits, C(0.0, 0.0));
  for (compqsim::BlockId id = 0; id < layout.num_blocks(); ++id) {
    const auto& block = state.read_held(id);
    REQUIRE(block.meta.codec == "raw");
    std::memcpy(out.data() + id * layout.block_amplitudes(),
                state.host_materialize(id), layout.block_bytes());
  }
  return out;
}

std::vector<C> run_reference(const Circuit& circuit) {
  return compqsim::test::reference_statevector(circuit);
}

// 稠密 HIP 差分对照(P1 路径,整态单缓冲)。
std::vector<C> run_dense_hip(const Circuit& circuit) {
  const std::size_t dim = std::size_t{1} << circuit.num_qubits;
  std::vector<C> initial(dim, C(0.0, 0.0));
  initial[0] = C(1.0, 0.0);
  const auto prepared = compqsim::prepare_gates(circuit.ops, circuit.num_qubits);
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);
  compqsim::test::DeviceAmplitudeBuffer buffer(dim);
  buffer.upload(initial.data(), stream);
  compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(),
                                      prepared.size(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  std::vector<C> got(dim);
  buffer.download(got.data(), stream);
  REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  REQUIRE(hipStreamDestroy(stream) == hipSuccess);
  return got;
}

struct BlockedRun {
  compqsim::CompressedState state;
  std::unique_ptr<ExecutionContext> context;
};

// 驱动级组合(与 simulate 生产路径同一 execute_distributed;R=1 分片)。
BlockedRun run_blocked(const Circuit& circuit, const Options& options) {
  const ExecutionPlan p = plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  initialize_state(state, options, *context);

  comm::ExchangeConfig cfg;
  cfg.message_bound = comm::message_upper_bound(options.aggregate_bytes, options.codec,
                                                p.layout.block_qubits);
  comm::MpiBlockExchange exchange(cfg);
  { const compqsim::WindowScheduler scheduler(state.shard_size()); compqsim::execute_distributed(p, state, options, *context, exchange, scheduler); }
  return BlockedRun{std::move(state), std::move(context)};
}

Options make_options(std::size_t b, std::size_t g) {
  Options options;
  options.device_id = 0;  // 驱动级组合不含装配层解析,显式指定设备 0
  options.block_qubits = b;
  options.group_qubits = g;
  return options;
}

}  // namespace

TEST_CASE("blocked raw execution matches reference and dense paths", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(5)
                              .h(0)
                              .cnot(0, 3)
                              .rz(0.7, 4)
                              .t(1)
                              .swap(0, 1)
                              .rx(1.3, 3)
                              .cz(2, 4)
                              .h(4)
                              .build();
  const Options options = make_options(2, 4);

  const BlockedRun run = run_blocked(circuit, options);
  const std::vector<C> got = state_to_vector(run.state);
  compqsim::test::require_amplitudes_close(got, run_reference(circuit));
  compqsim::test::require_amplitudes_close(got, run_dense_hip(circuit));

  // 统计(R=1:本 rank 执行全部组):块次 = stages × num_blocks。计数/时间
  // 断言仅在统计构建。
#if COMPQSIM_PROFILING
  const ExecutionPlan p = plan(circuit, options);
  const auto& stats = run.context->stats();
  CHECK(stats.stages == p.stages.size());
  std::uint64_t expect_groups = 0;
  for (const auto& st : p.stages) {
    compqsim::BlockGroupIterator it(p.layout, st.inner);
    expect_groups += it.group_count();
  }
  CHECK(stats.groups == expect_groups);
  CHECK(stats.blocks_materialized == p.stages.size() * p.layout.num_blocks());
  CHECK(stats.blocks_encoded == stats.blocks_materialized);
  // ②口径(R=1 设备驻留):初始化轮设备持久化 = 分配器直拷 H2D(计入
  // 上传字节,不产生编码调用);窗口输出 persist 走 D2D,不再有 D2H。
  CHECK(stats.encode_calls_raw == stats.blocks_encoded);
  CHECK(stats.bytes_h2d ==
        (stats.blocks_materialized + p.layout.num_blocks()) *
            p.layout.block_bytes());
  CHECK(stats.bytes_d2h == 0);
  CHECK(stats.device_resident_bytes > 0);
  CHECK(stats.execute_wall_ms >= 0.0);
  CHECK(stats.host_submit_ms >= 0.0);
  CHECK(stats.device_ms >= 0.0);
#endif

  // 存储统计:raw 恰为全态字节。
  CHECK(run.state.storage_statistics().payload_bytes == (std::uint64_t{1} << 5) * 16);
}

TEST_CASE("multi-stage blocked run re-materializes written-back blocks", "[runtime][raw]") {
  // b=1, g=2:两个 mixing 高位 {1} 与 {2} 超容量 → 分段(写回→再物化);
  // t(1) 为对角门,不参与分段。
  const Circuit circuit = CircuitBuilder(3).cnot(0, 1).cnot(0, 2).t(1).build();
  const Options options = make_options(1, 2);

  const ExecutionPlan p = plan(circuit, options);
  REQUIRE(p.stages.size() == 2);  // cnot(0,1) 与 cnot(0,2) 分段;t(1) 不分段
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  initialize_state(state, options, *context);

  // 初始化后即 |0..0>(流式初始化,Host 无全稠密态)。
  {
    std::vector<C> initial = state_to_vector(state);
    REQUIRE(initial.size() == 8);
    CHECK(initial[0] == C(1.0, 0.0));
    for (std::size_t i = 1; i < initial.size(); ++i) {
      CHECK(initial[i] == C(0.0, 0.0));
    }
  }

  comm::ExchangeConfig cfg;
  cfg.message_bound = comm::message_upper_bound(options.aggregate_bytes, options.codec,
                                                p.layout.block_qubits);
  comm::MpiBlockExchange exchange(cfg);
  { const compqsim::WindowScheduler scheduler(state.shard_size()); compqsim::execute_distributed(p, state, options, *context, exchange, scheduler); }
  compqsim::test::require_amplitudes_close(state_to_vector(state), run_reference(circuit));
}

TEST_CASE("blocked raw execution is deterministic", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(4).h(0).cnot(0, 2).t(3).swap(1, 2).build();
  const Options options = make_options(2, 3);

  const BlockedRun a = run_blocked(circuit, options);
  const BlockedRun b = run_blocked(circuit, options);
  for (compqsim::BlockId id = 0; id < a.state.layout().num_blocks(); ++id) {
    CHECK(std::memcmp(a.state.host_materialize(id),
                      b.state.host_materialize(id),
                      a.state.read_held(id).meta.payload_len) == 0);
  }
}

TEST_CASE("published outputs survive subsequent group encodes", "[runtime][raw]") {
  // 输出独立性回归(阶段①核心验收):同一执行槽位连续执行两组,第一组
  // 已持久化载荷在第二组编码/持久化后逐字节不变 —— 显式编码结果 +
  // 按实际长度独立分配的池缓冲,使持久输出不被临时编码缓冲复用波及。
  const Circuit circuit = CircuitBuilder(4).h(0).cnot(0, 2).t(1).swap(1, 3).build();
  const Options options = make_options(2, 3);
  const ExecutionPlan p = plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  initialize_state(state, options, *context);

  REQUIRE(!p.stages.empty());
  const compqsim::Stage& stage = p.stages.front();
  compqsim::BlockGroupIterator it(p.layout, stage.inner);
  REQUIRE(it.group_count() >= 2);
  const compqsim::StagePreparation prep =
      compqsim::prepare_stage(stage, p.layout.block_qubits);

  const auto run_group = [&](std::uint64_t g) {
    std::vector<const compqsim::compression::CompressedBlock*> inputs;
    for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
      inputs.push_back(&state.read_held(it.block_id(g, r)));
    }
    compqsim::GroupOperation op(stage, prep, it, g, options, *context,
                                std::move(inputs), {});
    while (!op.advance()) {
    }
    return op.take_outputs();
  };

  std::vector<compqsim::compression::CompressedBlock> first = run_group(0);
  // 快照第一组载荷字节(独立副本,不经池)。
  std::vector<std::vector<std::byte>> snapshot;
  for (const auto& block : first) {
    const std::byte* data = compqsim::memory::block_payload_read(block);
    snapshot.emplace_back(data, data + block.meta.payload_len);
  }
  const std::vector<compqsim::compression::CompressedBlock> second = run_group(1);
  REQUIRE(first.size() == snapshot.size());
  REQUIRE(second.size() == first.size());
  for (std::size_t i = 0; i < first.size(); ++i) {
    const std::byte* data = compqsim::memory::block_payload_read(first[i]);
    CHECK(std::equal(data, data + first[i].meta.payload_len, snapshot[i].begin()));
  }
}

TEST_CASE("window admission path leaves outputs byte-identical", "[runtime][raw]") {
  // budget==0(跳过足迹/准入)与足额有限预算(走 footprint + Allreduce
  // 准入路径)产出逐字节一致;编码轮次(逐轮约定误差界)一致。
  const Circuit circuit = CircuitBuilder(5).h(0).cnot(0, 3).t(2).swap(1, 4).rx(0.5, 3).build();
  Options unbudgeted = make_options(2, 4);
  Options budgeted = unbudgeted;
  budgeted.window_host_budget_mb = 64;  // 足额:不缩窗,仅启用准入路径

  const BlockedRun a = run_blocked(circuit, unbudgeted);
  const BlockedRun b = run_blocked(circuit, budgeted);
  REQUIRE(a.state.layout().num_blocks() == b.state.layout().num_blocks());
  for (compqsim::BlockId id = 0; id < a.state.layout().num_blocks(); ++id) {
    REQUIRE(a.state.read_held(id).meta.payload_len ==
            b.state.read_held(id).meta.payload_len);
    CHECK(std::memcmp(a.state.host_materialize(id),
                      b.state.host_materialize(id),
                      a.state.read_held(id).meta.payload_len) == 0);
  }
  const auto& rounds_a = a.context->stats().encode_round_error_bounds;
  const auto& rounds_b = b.context->stats().encode_round_error_bounds;
  REQUIRE(rounds_a.size() == rounds_b.size());
  for (std::size_t i = 0; i < rounds_a.size(); ++i) {
    CHECK(rounds_a[i] == rounds_b[i]);
  }
}

TEST_CASE("window budget activation leaves published outputs byte-identical",
          "[runtime][raw]") {
  // 预算路径启用等价性:非零预算(足迹 + Allreduce 准入)与不限窗产出
  // 逐字节一致 —— 已发布块的载荷独立于后续窗口的编码/持久化(池槽复用
  // 不覆盖;①输出独立性回归,raw 腿)。
  // 注:本用例不(也不可能)触发"部分缩窗"(0 < admitted < candidate)——
  // R=1 时候选恒 1 组;实证(2026-10-15,np∈{2,4},b∈[13,15],预算
  // 1/2/4 MiB,经 COMPQSIM_RUNTIME_TRACE 的 ADMIT 观察)表明瞬态足印
  // 按 2 的幂量化、预算粒度为 MiB、跨组堆叠比 ≤1.5,收口窗口内不存在
  // 可达量化值,admitted 恒等于 candidate;超过预算则整组拒绝(w=0)。
  // 详见 tests/COVERAGE.md"窗口准入缩窗不可达"条目。
  const Circuit circuit = CircuitBuilder(12)
                              .h(0)
                              .cnot(0, 11)
                              .t(5)
                              .cnot(3, 11)
                              .h(11)
                              .cnot(1, 10)
                              .rz(0.4, 7)
                              .build();
  Options wide = make_options(8, 10);  // 16 块,4 组
  Options narrow = wide;
  narrow.window_host_budget_mb = 1;  // 启用准入路径(足印 ≪ 预算,不缩窗)

  const BlockedRun a = run_blocked(circuit, wide);
  const BlockedRun b = run_blocked(circuit, narrow);
  REQUIRE(a.state.layout().num_blocks() == 16);
  for (compqsim::BlockId id = 0; id < a.state.layout().num_blocks(); ++id) {
    REQUIRE(a.state.read_held(id).meta.payload_len ==
            b.state.read_held(id).meta.payload_len);
    CHECK(std::memcmp(a.state.host_materialize(id),
                      b.state.host_materialize(id),
                      a.state.read_held(id).meta.payload_len) == 0);
  }
  const auto& rounds_a = a.context->stats().encode_round_error_bounds;
  const auto& rounds_b = b.context->stats().encode_round_error_bounds;
  REQUIRE(rounds_a.size() == rounds_b.size());
  for (std::size_t i = 0; i < rounds_a.size(); ++i) {
    CHECK(rounds_a[i] == rounds_b[i]);
  }
}

TEST_CASE("different block/group splits agree within tolerance", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(6)
                              .h(0)
                              .cnot(0, 5)
                              .rz(0.4, 2)
                              .swap(1, 4)
                              .cz(3, 5)
                              .h(5)
                              .t(0)
                              .build();
  const std::vector<C> want = run_reference(circuit);
  const std::vector<std::pair<std::size_t, std::size_t>> configs = {
      {1, 3}, {2, 4}, {3, 5}, {6, 6}};
  for (const auto& [b, g] : configs) {
    const BlockedRun run = run_blocked(circuit, make_options(b, g));
    compqsim::test::require_amplitudes_close(state_to_vector(run.state), want);
  }
}

TEST_CASE("capacity error at planning precedes context creation", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(2).cnot(0, 1).build();
  const Options options = make_options(1, 1);
  REQUIRE_THROWS_AS(plan(circuit, options), std::invalid_argument);
  // 规划失败时不创建上下文(无设备分配)——异常即先行返回。
}

TEST_CASE("failing execution leaves committed state intact", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(3).cnot(0, 1).cnot(0, 2).build();
  const Options options = make_options(1, 2);

  // 基准:完整计划执行。
  const BlockedRun baseline_run = run_blocked(circuit, options);
  const auto& baseline = baseline_run.state;

  // 另一状态:先执行,再用“结构非法的计划”(第二段效果位号越界)执行
  // ——执行前验证在任何交换/提交之前抛出,状态保持已提交内容。
  const BlockedRun run = run_blocked(circuit, options);
  auto& state = const_cast<compqsim::CompressedState&>(run.state);
  ExecutionPlan full = plan(circuit, options);
  ExecutionPlan sabotaged;
  sabotaged.layout = full.layout;
  sabotaged.stages = full.stages;
  auto effect = sabotaged.stages[1].ops[0].effects[0];
  effect.gate.qubits = {0, 9};  // 局部位号越出工作集宽度
  sabotaged.stages[1].ops[0].effects[0] = effect;

  comm::ExchangeConfig cfg;
  cfg.message_bound = comm::message_upper_bound(options.aggregate_bytes, options.codec,
                                                full.layout.block_qubits);
  comm::MpiBlockExchange exchange(cfg);
  auto context = compqsim::create_execution_context(options, full);
  REQUIRE_THROWS_AS(
      [&] {
        const compqsim::WindowScheduler scheduler(state.shard_size());
        compqsim::execute_distributed(sabotaged, state, options, *context, exchange,
                                      scheduler);
      }(),
      std::invalid_argument);
  for (compqsim::BlockId id = 0; id < state.layout().num_blocks(); ++id) {
    CHECK(std::memcmp(state.host_materialize(id),
                      baseline.host_materialize(id),
                      state.read_held(id).meta.payload_len) == 0);
  }
}

TEST_CASE("device spill respects host budget; persistent check rejects overflow",
          "[runtime][raw]") {
  // ②语义:设备层先驻留,容量不足降级 Host(可完成路径);Host 预算
  // 约束 Host 层占用 —— 16 MiB 状态、设备预算 8 MiB(够建上下文,容不下
  // 全部块 → 部分降级)、Host 预算 1 MiB:降级块落在 Host 后被持久检查
  // 拒绝(初始化本身不做预算检查;窗口期暂存由集体准入约束)。
  const Circuit circuit = CircuitBuilder(20).h(0).cnot(0, 9).build();
  Options options = make_options(12, 14);
  options.host_memory_budget_mb = 1;
  options.device_memory_budget_mb = 8;

  const ExecutionPlan p = plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  initialize_state(state, options, *context);
  CHECK(compqsim::memory::MemoryManager::instance().device_spill_count() > 0);
  REQUIRE_THROWS_AS(compqsim::check_host_budget(state, options, 0, 0),
                    std::invalid_argument);
  // 未进入执行:全部块保持 |0..0> 字节。
  const std::vector<C> after = state_to_vector(state);
  REQUIRE(after.size() == (std::size_t{1} << 20));
  CHECK(after[0] == C(1.0, 0.0));
  CHECK(after[1] == C(0.0, 0.0));
}

TEST_CASE("codec mismatch is rejected clearly", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(2).h(0).build();
  Options options;
  options.device_id = 0;
  options.codec = "hipsz";
  options.abs_error_bound = 1e-6;
  // 本二进制未编入 hipSZ(测试目标以 WITH_HIPSZ=OFF 构建;ON 构建中
  // 该路径由 hipSZ 契约测试覆盖)。
#if !COMPQSIM_TESTS_WITH_HIPSZ
  const ExecutionPlan p = plan(circuit, options);
  CHECK_THROWS_AS(compqsim::create_execution_context(options, p), std::runtime_error);
#endif
}
