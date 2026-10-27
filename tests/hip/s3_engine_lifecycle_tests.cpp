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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <set>
#include <vector>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/qasm.hpp>
#include <compqsim/simulator.hpp>
#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "runtime/window_driver.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"
#include "runtime/result_factory.hpp"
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
namespace comm = compqsim::communication;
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
  // 真实语料电路(qft_24q, b=10, g=18):计划含 3 个 256 槽 Stage ×
  // 64 组(planner 实际输出,非参数推导)。断言(从计划与运行时轨迹):
  //   · 存在 bpg ≥ 256 的 Stage;
  //   · 该 Stage 非零执行组(EXEC − ZSKIP)≥ 3(多代共享工作集);
  //   · raw 范数精确为 1(数值正确性由冻结基线/MQT 金值腿独立承担)。
  const std::string qasm = [] {
    // 优先环境/编译定义;以本源文件路径锚定仓库根(任意工作目录可用)。
    const char* dir = std::getenv("COMPQSIM_TESTS_DATA_DIR");
    if (dir != nullptr) {
      return std::string(dir) + "/qasm/corpus/mqt24/qft_24q.qasm";
    }
    std::string here = __FILE__;
    const std::size_t cut = here.rfind("tests/hip/");
    return here.substr(0, cut) + "tests/data/qasm/corpus/mqt24/qft_24q.qasm";
  }();
  compqsim::Options options;
  options.block_qubits = 10;
  options.group_qubits = 18;
  options.codec = cf::kCodecRaw;

  // 计划结构硬断言(CPU 侧,planner 实际输出)。
  const compqsim::Circuit circuit = compqsim::load_qasm2(qasm);
  const compqsim::ExecutionPlan plan = compqsim::plan(circuit, options);
  std::size_t wide_stage = plan.stages.size();
  std::uint64_t max_bpg = 0;
  std::map<std::size_t, std::uint64_t> stage_bpg;
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const compqsim::BlockGroupIterator it(plan.layout, plan.stages[si].inner);
    stage_bpg[si] = it.blocks_per_group();
    if (it.blocks_per_group() >= max_bpg) {
      max_bpg = it.blocks_per_group();
      wide_stage = si;  // 并列时取最末宽段:入口态已充分扩散
    }
  }
  REQUIRE(max_bpg >= 256);
  REQUIRE(wide_stage > 0);  // 宽段非首段:入口态已扩散,多组非零

  // 轨迹断言:宽段非零执行组数(真实交接代数)。
  const char* trace_path = "/tmp/s3_m1_trace_256slot.txt";
  ::unlink(trace_path);
  ::setenv("COMPQSIM_RUNTIME_TRACE", trace_path, 1);
  auto result = compqsim::simulate(circuit, options);
  ::unsetenv("COMPQSIM_RUNTIME_TRACE");
  std::FILE* trace = std::fopen(trace_path, "r");
  REQUIRE(trace != nullptr);
  std::uint64_t exec_n = 0;
  std::uint64_t zskip_n = 0;
  char line[128];
  while (std::fgets(line, sizeof line, trace) != nullptr) {
    unsigned long long stage = 0;
    if (std::sscanf(line, "EXEC stage=%llu", &stage) == 1 && stage == wide_stage) {
      ++exec_n;
    } else if (std::sscanf(line, "ZSKIP stage=%llu", &stage) == 1 &&
               stage == wide_stage) {
      ++zskip_n;
    }
  }
  std::fclose(trace);
  ::unlink(trace_path);
  CAPTURE(wide_stage, exec_n, zskip_n);
  REQUIRE(exec_n >= 3);            // 该段执行组数
  REQUIRE(exec_n - zskip_n >= 3);  // 非零组(多代逐块交接真实发生)
  CHECK(std::abs(result.norm() - 1.0) < 1e-12);  // raw:精确范数
}

// 读取块载荷字节(Device 驻留经分配器 D2H,不改块表)。
std::vector<std::byte> block_bytes(const cf::CompressedBlock& block, int device_id) {
  if (block.meta.is_zero) {
    return {};
  }
  std::vector<std::byte> bytes(block.meta.payload_len);
  if (block.payload.tier == compqsim::MemoryTier::kDevice) {
    mem::DeviceAllocator* allocator =
        mem::MemoryManager::instance().device_allocator(device_id);
    allocator->copy_d2h(mem::MemoryManager::instance().device_read(block.payload),
                        bytes.data(), block.meta.payload_len);
  } else {
    std::memcpy(bytes.data(), mem::block_payload_read(block), block.meta.payload_len);
  }
  return bytes;
}

void require_block_tables_identical(compqsim::CompressedState& a,
                                    compqsim::CompressedState& b, int device_id) {
  REQUIRE(a.held_count() == b.held_count());
  a.for_each_held([&](compqsim::BlockId id, const cf::CompressedBlock& ba) {
    REQUIRE(b.is_held(id));
    const cf::CompressedBlock& bb = b.read_held(id);
    CHECK(ba.meta.codec == bb.meta.codec);
    CHECK(ba.meta.format_version == bb.meta.format_version);
    CHECK(ba.meta.amplitude_count == bb.meta.amplitude_count);
    CHECK(ba.meta.payload_len == bb.meta.payload_len);
    CHECK(ba.meta.is_zero == bb.meta.is_zero);
    const auto* pa = std::get_if<cf::HipSZpParams>(&ba.meta.params);
    const auto* pb = std::get_if<cf::HipSZpParams>(&bb.meta.params);
    if (pa != nullptr && pb != nullptr) {
      CHECK(pa->bound_mode == pb->bound_mode);
      CHECK(pa->error_bound == pb->error_bound);
      CHECK(pa->rel_error_bound == pb->rel_error_bound);
    } else {
      CHECK((pa == nullptr) == (pb == nullptr));  // 参数变体一致
    }
    CHECK(block_bytes(ba, device_id) == block_bytes(bb, device_id));  // 全载荷字节
  });
}

TEST_CASE("s3: P0 and P3 produce identical encoded block tables", "[runtime][hip]") {
  // 同底座双路径的完整差分:同一内部生产管线(execute_distributed)在
  // P0/P3 下各跑一遍,全部块表逐块比对(元数据 + 载荷字节;hipSZp 确
  // 定性下逐字节一致)。多代共享:8 个 mixing 高位 ⇒ 末段 256 槽 ×
  // 4 个非零组连续交接。hipSZp 腿另对独立参考在误差预算内验证。
  const compqsim::Circuit circuit = [] {
    compqsim::CircuitBuilder builder(20);
    builder.h(0);
    for (unsigned hi = 10; hi <= 17; ++hi) {
      builder.cnot(0, hi);
    }
    builder.t(3);
    builder.rx(0.42, 7);
    return builder.build();
  }();

  auto run_mode = [&](const std::string& mode, const compqsim::Options& options) {
    ::setenv("COMPQSIM_EXEC_MODE", mode.c_str(), 1);
    const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
    auto context = compqsim::create_execution_context(options, p);
    compqsim::CompressedState state(p.layout, 0, 1);
    compqsim::initialize_state(state, options, *context);
    comm::ExchangeConfig cfg;
    cfg.message_bound = comm::message_upper_bound(
        options.aggregate_bytes, options.codec, p.layout.block_qubits);
    comm::MpiBlockExchange exchange(cfg);
    const compqsim::WindowScheduler scheduler(state.shard_size());
    compqsim::execute_distributed(p, state, options, *context, exchange, scheduler);
    context->drain();
    ::unsetenv("COMPQSIM_EXEC_MODE");
    return state;
  };

  for (const std::string codec : {std::string(cf::kCodecRaw),
                                  std::string(cf::kCodecHipSZp)}) {
    compqsim::Options options;
    options.device_id = 0;
    options.block_qubits = 10;
    options.group_qubits = 18;
    options.codec = codec;
    if (codec == cf::kCodecHipSZp) {
      options.rel_error_bound = 1e-6;
    }
    CAPTURE(codec);
    // 数值锚先跑(公共 simulate;独立参考,raw 逐位、hipSZp 误差预算),
    // 避免与直跑管线的自动存储集合身份交叉。
    const std::vector<C> want = compqsim::test::reference_statevector(circuit);
    const std::vector<C> got = simulate_amplitudes(circuit, options);
    REQUIRE(got.size() == want.size());
    if (codec == cf::kCodecRaw) {
      std::uint64_t mismatch = 0;
      for (std::size_t i = 0; i < want.size(); ++i) {
        mismatch += got[i] != want[i] ? 1 : 0;
      }
      CHECK(mismatch == 0);
    } else {
      auto result = compqsim::simulate(circuit, options);
      const double bound = compqsim::test::encode_error_l2_bound(
          result.stats().encode_round_error_bounds, std::uint64_t{1} << 20);
      CHECK(compqsim::test::l2_error(got, want) <= bound + compqsim::test::kBoundFp);
      CHECK(std::abs(result.norm() - 1.0) <= bound + compqsim::test::kBoundFp);
    }

    // 双路径直跑(内部生产管线)并逐块比对全块表。
    compqsim::CompressedState leg_p0 = run_mode("p0", options);
    compqsim::CompressedState leg_p3 = run_mode("p3", options);
    require_block_tables_identical(leg_p0, leg_p3, options.device_id);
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
