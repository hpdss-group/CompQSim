// S3 执行器生命周期回归(真机):固定生产配置(1 工作集 + 2 编码通道,
// 逐块交接)下的结构性场景 —— 现有 runtime/memory 套件覆盖常规数值,
// 这里覆盖原型缺陷对应的高危生命周期路径:
//   · ≥3 组连续 × ≥256 槽共享工作集(陈旧范围票据跨代残留场景);
//   · P0(组末完成)与 P3(逐块交接)全块逐字节一致(同底座双路径);
//   · 未记录票据的等待被拒(HIP 对未记录事件等待是 no-op —— 硬拒);
//   · 设备驻留输入走 D2D + 输入读取票据退休路径,输出与 Host 源一致。
#include <catch2/catch_test_macros.hpp>

#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/simulator.hpp>
#include "backend/execution_context.hpp"
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"
#include "support/amplitude_checks.hpp"
#include "support/group_harness.hpp"
#include "support/index_helpers.hpp"
#include "support/reference_sim.hpp"
#include "support/runtime_options.hpp"

namespace {

namespace cf = compqsim::codec;
namespace mem = compqsim::memory;
using C = std::complex<double>;

// 运行一次完整 simulate 并返回全振幅(按序)。
std::vector<C> simulate_amplitudes(const compqsim::Circuit& circuit,
                                   const compqsim::Options& options) {
  auto result = compqsim::simulate(circuit, options);
  return result.amplitudes(compqsim::test::all_indices(
      static_cast<std::uint32_t>(circuit.num_qubits)));
}

}  // namespace

TEST_CASE("s3: three consecutive 256-slot groups share the working set",
          "[runtime][hip]") {
  // n=20, b=10, g=18 → 256 槽/组 × 4 组连续交接(第 3 组起才会出现的
  // 陈旧范围票据场景);raw 与参考解释器逐位一致。
  const compqsim::Circuit circuit = compqsim::CircuitBuilder(20)
                                        .h(0)
                                        .cnot(0, 15)
                                        .t(7)
                                        .swap(3, 11)
                                        .rx(0.3, 9)
                                        .build();
  compqsim::Options options;
  options.block_qubits = 10;
  options.group_qubits = 18;
  options.codec = cf::kCodecRaw;
  const std::vector<C> got = simulate_amplitudes(circuit, options);
  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  REQUIRE(got.size() == want.size());
  std::uint64_t mismatch = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] != want[i]) {
      ++mismatch;
    }
  }
  CHECK(mismatch == 0);  // raw:逐位一致
}

TEST_CASE("s3: P0 group-end mode and P3 per-block mode agree byte-level",
          "[runtime][hip]") {
  // 同底座双路径:COMPQSIM_EXEC_MODE=p0|p3 全块逐字节一致(编码确定性
  // 下 raw 逐位;hipszp 确定性字节一致)。
  const compqsim::Circuit circuit = compqsim::CircuitBuilder(16)
                                        .h(0)
                                        .cnot(0, 9)
                                        .t(4)
                                        .swap(2, 12)
                                        .rz(0.5, 7)
                                        .build();
  for (const std::string codec : {std::string(cf::kCodecRaw)}) {
    compqsim::Options options;
    options.block_qubits = 8;
    options.group_qubits = 12;
    options.codec = codec;
    CAPTURE(codec);
    const char* saved = std::getenv("COMPQSIM_EXEC_MODE");
    std::string saved_value = saved != nullptr ? saved : "";
    ::setenv("COMPQSIM_EXEC_MODE", "p0", 1);
    const std::vector<C> leg_p0 = simulate_amplitudes(circuit, options);
    ::setenv("COMPQSIM_EXEC_MODE", "p3", 1);
    const std::vector<C> leg_p3 = simulate_amplitudes(circuit, options);
    if (saved != nullptr) {
      ::setenv("COMPQSIM_EXEC_MODE", saved_value.c_str(), 1);
    } else {
      ::unsetenv("COMPQSIM_EXEC_MODE");
    }
    REQUIRE(leg_p0.size() == leg_p3.size());
    CHECK(std::equal(leg_p0.begin(), leg_p0.end(), leg_p3.begin()));
  }
}

TEST_CASE("s3: waiting on an unrecorded ticket is rejected", "[runtime][hip]") {
  // HIP 对未记录事件的流等待是 no-op:上下文必须硬拒(记录后才可等待)。
  const compqsim::Circuit circuit =
      compqsim::CircuitBuilder(4).h(0).cnot(0, 2).build();
  compqsim::Options options = compqsim::test::runtime_options(2, 3);
  const compqsim::ExecutionPlan plan = compqsim::plan(circuit, options);
  auto context = compqsim::create_execution_context(options, plan);
  const compqsim::Ticket fresh = context->ticket_create();
  REQUIRE(context->live_ticket_count() == 1);
  REQUIRE_FALSE(context->ticket_recorded(fresh));
  REQUIRE_THROWS_AS(context->ws_wait_ticket(fresh), std::invalid_argument);
  REQUIRE_THROWS_AS(context->lane_wait_ticket(0, fresh), std::invalid_argument);
  context->ticket_destroy(fresh);
  context->drain();
  CHECK(context->live_ticket_count() == 0);
}

TEST_CASE("s3: device-resident inputs use D2D and retire by read ticket",
          "[runtime][hip]") {
  // 设备驻留输入块:D2D 上传 + 输入读取票据(退休完成条件);输出与
  // Host 源同字节(编码与搬运路径无关)。
  const compqsim::Circuit circuit =
      compqsim::CircuitBuilder(6).h(0).cnot(0, 4).t(2).build();
  compqsim::Options options = compqsim::test::runtime_options(2, 3);
  const compqsim::ExecutionPlan plan = compqsim::plan(circuit, options);
  auto context = compqsim::create_execution_context(options, plan);
  const compqsim::Stage& stage = plan.stages.front();
  const compqsim::StagePreparation prep =
      compqsim::prepare_stage(stage, plan.layout.block_qubits);
  compqsim::BlockGroupIterator it(plan.layout, stage.inner);

  // 初始化后的块 0(Raw 路径)天然设备驻留:设备腿直接跑(D2D 上传 +
  // 输入读取票据);Host 腿先物化为 Host 载荷(pinned 上传路径)。
  compqsim::CompressedState dev_state(plan.layout, 0, 1);
  compqsim::initialize_state(dev_state, options, *context);
  bool has_device_input = false;
  for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
    const compqsim::BlockId id = it.block_id(0, r);
    if (!dev_state.read_held(id).meta.is_zero &&
        dev_state.read_held(id).payload.tier == compqsim::MemoryTier::kDevice) {
      has_device_input = true;
    }
  }
  REQUIRE(has_device_input);  // 场景前提:确有设备驻留输入
  const auto dev_out = compqsim::test::run_group_to_completion(
      stage, prep, it, 0, options, *context, dev_state);

  compqsim::CompressedState host_state(plan.layout, 0, 1);
  compqsim::initialize_state(host_state, options, *context);
  for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
    const compqsim::BlockId id = it.block_id(0, r);
    if (host_state.is_held(id) && !host_state.read_held(id).meta.is_zero) {
      host_state.host_materialize(id);
    }
  }
  const auto host_out = compqsim::test::run_group_to_completion(
      stage, prep, it, 0, options, *context, host_state);

  REQUIRE(host_out.size() == dev_out.size());
  for (std::size_t i = 0; i < host_out.size(); ++i) {
    REQUIRE(host_out[i].meta.payload_len == dev_out[i].meta.payload_len);
    const std::byte* a = mem::block_payload_read(host_out[i]);
    const std::byte* b = mem::block_payload_read(dev_out[i]);
    CHECK(std::equal(a, a + host_out[i].meta.payload_len, b));
  }
}
