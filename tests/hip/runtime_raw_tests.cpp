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

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include <vector>

#include "backend/execution_context.hpp"
#include "backend/executor.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "runtime/memory_payload_port.hpp"
#include "communication/wire_format.hpp"
#include "memory/memory_manager.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "planner/planner.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "hip/support/state_snapshot.hpp"
#include "runtime/window_driver.hpp"
#include "state/compressed_state.hpp"
#include "support/amplitude_checks.hpp"
#include "hip/support/hip_diff_helpers.hpp"
#include "hip/support/group_harness.hpp"
#include "hip/support/runtime_options.hpp"
#include "hip/support/window_budget_case.hpp"
#include "support/reference_sim.hpp"

using compqsim::StateAmplitude;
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
std::vector<C> state_to_vector(compqsim::CompressedState& state) {
  const auto raw = compqsim::test::raw_state_snapshot(state);
  std::vector<C> out;
  out.reserve(raw.size());
  for (const auto amp : raw) out.push_back(C(amp));
  return out;
}

std::vector<C> run_reference(const Circuit& circuit) {
  return compqsim::test::reference_statevector(circuit);
}

struct BlockedRun {
  compqsim::CompressedState state;
  std::unique_ptr<ExecutionContext> context;
};

// 驱动级组合(与 simulate 生产路径同一 execute_distributed;R=1 分片)。
BlockedRun run_blocked(const Circuit& circuit, const Options& options) {
  const ExecutionPlan p = plan(circuit, options, 1);
  auto context = compqsim::create_execution_context(options, p, {}, compqsim::compression::RuntimeSwitches{});
  compqsim::CompressedState state(p.layout, 0, 1);
  initialize_state(state, options, *context);

  comm::ExchangeConfig cfg;
  cfg.message_bound = comm::message_upper_bound(options.aggregate_bytes, compqsim::compression::representation_for_options_codec(options.codec),
                                                p.layout.block_qubits);
  compqsim::runtime::MemoryPayloadPort payload_port;
  comm::MpiBlockExchange exchange(cfg, payload_port);
  { const compqsim::WindowScheduler scheduler(state.shard_size()); compqsim::execute_distributed(p, state, options, *context, exchange, scheduler,
                                  compqsim::compression::RuntimeSwitches{}); }
  return BlockedRun{std::move(state), std::move(context)};
}

}  // namespace

TEST_CASE("completed raw stages count every payload and envelope without initialization",
          "[runtime][raw][stage-storage]") {
  const Circuit circuit = CircuitBuilder(3).cnot(0, 1).cnot(0, 2).t(1).build();
  const Options options = compqsim::test::runtime_options(1, 2);
  const auto planned = plan(circuit, options, 1);
  REQUIRE(planned.stages.size() >= 2);
  auto run = run_blocked(circuit, options);
  const auto& stages = run.context->stats().stage_storage;
  REQUIRE(stages.size() == planned.stages.size());
  const std::uint64_t raw_bytes = (std::uint64_t{1} << 3) * sizeof(StateAmplitude);
  const std::uint64_t stored_bytes = raw_bytes + planned.layout.num_blocks() * 20;
  for (std::size_t i = 0; i < stages.size(); ++i) {
    CHECK(stages[i].stage == i);
    CHECK(stages[i].raw_bytes == raw_bytes);
    CHECK(stages[i].stored_bytes == stored_bytes);
  }
}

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
  const Options options = compqsim::test::runtime_options(2, 4);

  BlockedRun run = run_blocked(circuit, options);
  const std::vector<C> got = state_to_vector(run.state);
  compqsim::test::require_fp32_amplitudes_close(got, run_reference(circuit));
  compqsim::test::require_fp32_amplitudes_close(got, compqsim::test::dense_hip(circuit));

  // 统计(R=1:本 rank 执行全部组)。计数断言仅在统计构建;组/段数钉
  // 计划覆盖(契约),物化/H2D 只钉下界与整块对齐 —— 精确计数随驻留
  // 策略(跨段缓存/持久化/直拷)属实现形状,不钉。
#if COMPQSIM_PROFILING
  const ExecutionPlan p = plan(circuit, options, 1);
  const auto& stats = run.context->stats();
  CHECK(stats.stages == p.stages.size());
  std::uint64_t expect_groups = 0;
  for (const auto& st : p.stages) {
    compqsim::BlockGroupIterator it(p.layout, st.inner);
    expect_groups += it.group_count();
  }
  CHECK(stats.groups == expect_groups);
  CHECK(stats.blocks_materialized >= p.layout.num_blocks());
  CHECK(stats.blocks_encoded >= p.layout.num_blocks());  // 至少初始化编码轮
  CHECK(stats.encode_calls_raw == stats.blocks_encoded);  // raw codec 恒等
  CHECK(stats.bytes_h2d >= p.layout.num_blocks() * p.layout.block_bytes());
  CHECK(stats.bytes_h2d % p.layout.block_bytes() == 0);
  CHECK(stats.device_resident_bytes > 0);
#endif

  // 存储核算:raw 恰为全态字节。
  CHECK(compqsim::memory::MemoryManager::instance()
            .set_accounting(run.state.storage_set())
            .payload_bytes == (std::uint64_t{1} << 5) * sizeof(StateAmplitude));
}

TEST_CASE("multi-stage blocked run re-materializes written-back blocks", "[runtime][raw]") {
  // b=1, g=2:两个 mixing 高位 {1} 与 {2} 超容量 → 分段(写回→再物化);
  // t(1) 为对角门,不参与分段。
  const Circuit circuit = CircuitBuilder(3).cnot(0, 1).cnot(0, 2).t(1).build();
  const Options options = compqsim::test::runtime_options(1, 2);

  const ExecutionPlan p = plan(circuit, options, 1);
  // mixing 高位 {1} 与 {2} 不能同段(b=1,g=2 ⇒ |inner|≤1)→ 必然分段
  //(写回→再物化);t(1) 为对角门不参与分段。不钉确切段数(分裂形状)。
  REQUIRE(p.stages.size() >= 2);
  auto context = compqsim::create_execution_context(options, p, {}, compqsim::compression::RuntimeSwitches{});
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
  cfg.message_bound = comm::message_upper_bound(options.aggregate_bytes, compqsim::compression::representation_for_options_codec(options.codec),
                                                p.layout.block_qubits);
  compqsim::runtime::MemoryPayloadPort payload_port;
  comm::MpiBlockExchange exchange(cfg, payload_port);
  { const compqsim::WindowScheduler scheduler(state.shard_size()); compqsim::execute_distributed(p, state, options, *context, exchange, scheduler,
                                  compqsim::compression::RuntimeSwitches{}); }
  compqsim::test::require_fp32_amplitudes_close(state_to_vector(state), run_reference(circuit));
}

TEST_CASE("blocked raw execution is deterministic", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(4).h(0).cnot(0, 2).t(3).swap(1, 2).build();
  const Options options = compqsim::test::runtime_options(2, 3);

  BlockedRun a = run_blocked(circuit, options);
  BlockedRun b = run_blocked(circuit, options);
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
  const Options options = compqsim::test::runtime_options(2, 3);
  const ExecutionPlan p = plan(circuit, options, 1);
  auto context = compqsim::create_execution_context(options, p, {}, compqsim::compression::RuntimeSwitches{});
  compqsim::CompressedState state(p.layout, 0, 1);
  initialize_state(state, options, *context);

  REQUIRE(!p.stages.empty());
  const compqsim::Stage& stage = p.stages.front();
  compqsim::BlockGroupIterator it(p.layout, stage.inner);
  REQUIRE(it.group_count() >= 2);
  const compqsim::PreparedGateGroup prep(stage, p.layout.block_qubits);
  const auto run_group = [&](std::uint64_t g) {
    return compqsim::test::run_group_to_completion(prep, it, g, options,
                                                   *context, state);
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
  Options unbudgeted = compqsim::test::runtime_options(2, 4);
  Options budgeted = unbudgeted;
  budgeted.window_host_budget_mb = 64;  // 足额:不缩窗,仅启用准入路径

  BlockedRun a = run_blocked(circuit, unbudgeted);
  BlockedRun b = run_blocked(circuit, budgeted);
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
  // 不覆盖;①输出独立性回归,raw 腿)。电路与比较循环与 hipSZ 腿共享
  //(support/window_budget_case.hpp)。
  const Circuit circuit = compqsim::test::window_budget_circuit();
  Options wide = compqsim::test::runtime_options(8, 10);  // 16 块,4 组
  Options narrow = wide;
  narrow.window_host_budget_mb = 1;  // 启用准入路径(足印 ≪ 预算,不缩窗)

  BlockedRun a = run_blocked(circuit, wide);
  BlockedRun b = run_blocked(circuit, narrow);
  compqsim::test::require_budget_equivalence(a, b);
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
    BlockedRun run = run_blocked(circuit, compqsim::test::runtime_options(b, g));
    compqsim::test::require_fp32_amplitudes_close(state_to_vector(run.state), want);
  }
}

TEST_CASE("capacity error at planning precedes context creation", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(2).cnot(0, 1).build();
  const Options options = compqsim::test::runtime_options(1, 1);
  REQUIRE_THROWS_AS(plan(circuit, options, 1), std::invalid_argument);
  // 规划失败时不创建上下文(无设备分配)——异常即先行返回。
}

TEST_CASE("failing execution leaves committed state intact", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(3).cnot(0, 1).cnot(0, 2).build();
  const Options options = compqsim::test::runtime_options(1, 2);

  // 基准:完整计划执行。
  BlockedRun baseline_run = run_blocked(circuit, options);
  auto& baseline = baseline_run.state;

  // 另一状态:先执行,再用“结构非法的计划”(第二段效果位号越界)执行
  // ——执行前验证在任何交换/提交之前抛出,状态保持已提交内容。
  BlockedRun run = run_blocked(circuit, options);
  auto& state = const_cast<compqsim::CompressedState&>(run.state);
  ExecutionPlan full = plan(circuit, options, 1);
  ExecutionPlan sabotaged;
  sabotaged.layout = full.layout;
  sabotaged.stages = full.stages;
  auto effect = sabotaged.stages[1].ops[0].effects[0];
  effect.gate.qubits = {0, 9};  // 局部位号越出工作集宽度
  sabotaged.stages[1].ops[0].effects[0] = effect;

  comm::ExchangeConfig cfg;
  cfg.message_bound = comm::message_upper_bound(options.aggregate_bytes, compqsim::compression::representation_for_options_codec(options.codec),
                                                full.layout.block_qubits);
  compqsim::runtime::MemoryPayloadPort payload_port;
  comm::MpiBlockExchange exchange(cfg, payload_port);
  auto context = compqsim::create_execution_context(options, full, {}, compqsim::compression::RuntimeSwitches{});
  REQUIRE_THROWS_AS(
      [&] {
        const compqsim::WindowScheduler scheduler(state.shard_size());
        compqsim::execute_distributed(sabotaged, state, options, *context, exchange,
                                      scheduler, compqsim::compression::RuntimeSwitches{});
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
  // 全部块 → 部分降级)、Host 预算 1 MiB:初始化逐块检查预算并拒绝
  // 后续增长；已发布的前缀仍是精确初态，尚未执行任何门。
  const Circuit circuit = CircuitBuilder(21).h(0).cnot(0, 9).build();
  Options options = compqsim::test::runtime_options(13, 15);
  options.host_memory_budget_mb = 1;
  options.device_memory_budget_mb = 8;

  const ExecutionPlan p = plan(circuit, options, 1);
  auto context = compqsim::create_execution_context(options, p, {}, compqsim::compression::RuntimeSwitches{});
  compqsim::CompressedState state(p.layout, 0, 1);
  const auto spills_before = compqsim::memory::MemoryManager::instance().device_spill_count();
  REQUIRE_THROWS_AS(initialize_state(state, options, *context), std::invalid_argument);
  CHECK(compqsim::memory::MemoryManager::instance().device_spill_count() > spills_before);
  REQUIRE(state.held_count() > 0);
  CHECK(state.held_count() < state.initial_block_count());
  std::vector<StateAmplitude> after(p.layout.block_amplitudes());
  state.for_each_held([&](compqsim::BlockId id, const auto& block) {
    CAPTURE(id);
    REQUIRE(block.meta.representation == compqsim::compression::Representation::kRaw);
    std::memcpy(after.data(), state.host_materialize(id), p.layout.block_bytes());
    CHECK(after[0] == (id == 0 ? StateAmplitude(1.0f, 0.0f)
                               : StateAmplitude(0.0f, 0.0f)));
    CHECK(std::all_of(after.begin() + 1, after.end(), [](StateAmplitude amplitude) {
      return amplitude == StateAmplitude(0.0f, 0.0f);
    }));
  });
}
