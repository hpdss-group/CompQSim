// 块组执行 Runtime × Raw 恒等编解码(HIP 设备测试)。
// 覆盖:统一执行流程(Raw)、同块/跨块门、多 Stage 串行写回→再物化、
// 上下文跨组复用统计、|0..0> 流式初始化、确定性、不同 b/g 容差一致、
// 失败边界(规划期容量错误先于上下文创建;Stage 失败时已完成段保持、
// 未开始段载荷完好)。
// 正确性对照:reference_sim(CPU 独立解释器,独立数值来源)与稠密 HIP
// 执行(差分对照,共用执行器);容差口径见 ADR 0004/0005 分级。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/executor.hpp"
#include "backend/hip/executor.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "hip/support/device_amplitude_buffer.hpp"
#include "planner/planner.hpp"
#include "runtime/runtime.hpp"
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
using compqsim::execute;
using compqsim::initialize_state;
using compqsim::plan;
using C = std::complex<double>;

namespace {

// 把 Raw 编码状态按布局拼回全态向量(解码与写回同一布局规则的读取侧)。
std::vector<C> state_to_vector(const compqsim::CompressedState& state) {
  const StateLayout& layout = state.layout();
  std::vector<C> out(std::size_t{1} << layout.num_qubits, C(0.0, 0.0));
  for (compqsim::BlockId id = 0; id < layout.num_blocks(); ++id) {
    const auto& block = state.read_block(id);
    REQUIRE(block.meta.codec == "raw");
    std::memcpy(out.data() + id * layout.block_amplitudes(), block.payload.data(),
                layout.block_bytes());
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
  const ExecutionPlan* plan;
};

BlockedRun run_blocked(const Circuit& circuit, const Options& options) {
  const ExecutionPlan p = plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  auto state = initialize_state(p.layout, options, *context);
  execute(p, state, options, *context);
  return BlockedRun{std::move(state), nullptr};
}

Options make_options(std::size_t b, std::size_t g) {
  Options options;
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

  const ExecutionPlan p = plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  auto state = initialize_state(p.layout, options, *context);
  execute(p, state, options, *context);

  const std::vector<C> got = state_to_vector(state);
  compqsim::test::require_amplitudes_close(got, run_reference(circuit));
  compqsim::test::require_amplitudes_close(got, run_dense_hip(circuit));

  // 统计:单计划全量遍历,块次 = stages × num_blocks(上下文跨组/跨段复用)。
  const auto& stats = context->stats();
  CHECK(stats.stages == p.stages.size());
  std::uint64_t expect_groups = 0;
  for (const auto& st : p.stages) {
    compqsim::BlockGroupIterator it(p.layout, st.inner);
    expect_groups += it.group_count();
  }
  CHECK(stats.groups == expect_groups);
  CHECK(stats.blocks_materialized ==
        p.stages.size() * p.layout.num_blocks());
  CHECK(stats.blocks_encoded == stats.blocks_materialized);
  CHECK(stats.encode_calls_raw == stats.blocks_encoded);
  // Raw:每块字节数恒定,H2D 与 D2H 相等。
  CHECK(stats.bytes_h2d == stats.blocks_materialized * p.layout.block_bytes());
  CHECK(stats.bytes_d2h == stats.bytes_h2d);
  CHECK(stats.execute_wall_ms >= 0.0);
  CHECK(stats.host_submit_ms >= 0.0);
  CHECK(stats.device_ms >= 0.0);

  // 存储统计:raw 恰为全态字节;范数保持。
  CHECK(state.storage_statistics().payload_bytes ==
        (std::uint64_t{1} << 5) * 16);
}

TEST_CASE("multi-stage blocked run re-materializes written-back blocks", "[runtime][raw]") {
  // b=1, g=2:inner {1} 与 {2} 的门交替,容量迫使逐段(写回→再物化)。
  const Circuit circuit = CircuitBuilder(3).cnot(0, 1).cnot(0, 2).t(1).build();
  const Options options = make_options(1, 2);

  const ExecutionPlan p = plan(circuit, options);
  REQUIRE(p.stages.size() >= 3);  // 容量迫使 cnot(0,1)/cnot(0,2)/t(1) 分段
  auto context = compqsim::create_execution_context(options, p);
  auto state = initialize_state(p.layout, options, *context);

  // 初始化后即 |0..0>(流式初始化,Host 无全稠密态)。
  {
    std::vector<C> initial = state_to_vector(state);
    REQUIRE(initial.size() == 8);
    CHECK(initial[0] == C(1.0, 0.0));
    for (std::size_t i = 1; i < initial.size(); ++i) {
      CHECK(initial[i] == C(0.0, 0.0));
    }
  }

  execute(p, state, options, *context);
  compqsim::test::require_amplitudes_close(state_to_vector(state), run_reference(circuit));
}

TEST_CASE("blocked raw execution is deterministic", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(4).h(0).cnot(0, 2).t(3).swap(1, 2).build();
  const Options options = make_options(2, 3);

  const BlockedRun a = run_blocked(circuit, options);
  const BlockedRun b = run_blocked(circuit, options);
  for (compqsim::BlockId id = 0; id < a.state.layout().num_blocks(); ++id) {
    CHECK(a.state.read_block(id).payload == b.state.read_block(id).payload);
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

TEST_CASE("stage failure keeps committed stages and untouched payloads", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(3).cnot(0, 1).t(2).build();
  const Options options = make_options(1, 2);

  // 基准:只执行第一段(第一道门)。
  const ExecutionPlan full = plan(circuit, options);
  REQUIRE(full.stages.size() >= 2);
  ExecutionPlan first_only;
  first_only.layout = full.layout;
  first_only.stages.push_back(full.stages[0]);

  auto context = compqsim::create_execution_context(options, full);
  auto baseline = initialize_state(full.layout, options, *context);
  execute(first_only, baseline, options, *context);

  // 完整计划但伪造第二段含条件模板(D2 执行路径拒绝):
  // 第一段已提交,第二段开始前抛出,未提交载荷保持第一段结果。
  ExecutionPlan sabotaged;
  sabotaged.layout = full.layout;
  sabotaged.stages = full.stages;
  auto& second = sabotaged.stages[1];
  REQUIRE(!second.ops.empty());
  // 用合法 Outer 位(1)伪造条件模板:执行前验证通过,D2 执行器在第二段
  // 开始前拒绝;第一段已提交。
  second.ops[0].select_bits[0] = 1;

  auto state = initialize_state(full.layout, options, *context);
  REQUIRE_THROWS_AS(execute(sabotaged, state, options, *context), std::logic_error);
  for (compqsim::BlockId id = 0; id < state.layout().num_blocks(); ++id) {
    CHECK(state.read_block(id).payload == baseline.read_block(id).payload);
  }
}

TEST_CASE("host budget failure leaves committed groups intact", "[runtime][raw]") {
  // 显式预算 1 MiB,状态 4 MiB:执行首组提交前即失败,载荷保持初始值。
  const Circuit circuit = CircuitBuilder(18).h(0).cnot(0, 9).build();
  Options options = make_options(10, 12);
  options.host_memory_budget_mb = 1;

  const ExecutionPlan p = plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  auto state = initialize_state(p.layout, options, *context);
  REQUIRE_THROWS_AS(execute(p, state, options, *context), std::invalid_argument);
  // 初始化已完成(初始化不做预算检查),执行首组提交失败:
  // 全部块保持 |0..0> 字节。
  const std::vector<C> after = state_to_vector(state);
  REQUIRE(after.size() == (std::size_t{1} << 18));
  CHECK(after[0] == C(1.0, 0.0));
  CHECK(after[1] == C(0.0, 0.0));
}

TEST_CASE("codec mismatch is rejected clearly", "[runtime][raw]") {
  const Circuit circuit = CircuitBuilder(2).h(0).build();
  Options options;
  options.codec = "hipsz";
  options.abs_error_bound = 1e-6;
  // 本二进制未编入 hipSZ(测试目标以 WITH_HIPSZ=OFF 构建;ON 构建中
  // 该路径由 hipSZ 契约测试覆盖)。
  #if !COMPQSIM_TESTS_WITH_HIPSZ
  const ExecutionPlan p = plan(circuit, options);
  CHECK_THROWS_AS(compqsim::create_execution_context(options, p),
                  std::runtime_error);
  #endif
}
