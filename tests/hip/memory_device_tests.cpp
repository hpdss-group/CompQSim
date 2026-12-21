// 阶段②设备层契约测试(HIP;单卡 singleton):设备池分配/复用/延迟
// 释放、预算公式(增量判定/空闲不重复计)、产出即驻留(自发捷径)与
// 受控降级、多 Result 共存与占用、失败运行清理。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "build_config.hpp"
#include "backend/execution_context.hpp"
#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "hip/support/group_harness.hpp"
#include "support/block_fixture.hpp"
#include "hip/support/runtime_options.hpp"
#include "support/index_helpers.hpp"
#include "memory/memory_manager.hpp"
#include "backend/hip/session/context_planning.hpp"
#include "planner/planner.hpp"
#include "core/errors.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

namespace {

using C = std::complex<double>;
namespace mem = compqsim::memory;
using compqsim::BufferHandle;
using compqsim::MemoryTier;

compqsim::Circuit mixed_circuit(std::size_t n) {
  return compqsim::CircuitBuilder(n)
      .h(0)
      .cnot(0, static_cast<std::uint32_t>(n) - 1)
      .t(2)
      .rz(0.4, 1)
      .build();
}

}  // namespace

TEST_CASE("device tier: allocate, read handle, deferred release, reuse", "[memory][hip]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));

  const BufferHandle h = mgr.allocate_payload(4096, MemoryTier::kDevice, 0);
  CHECK(!h.null());
  CHECK(h.tier == MemoryTier::kDevice);
  CHECK(h.capacity == 4096);
  CHECK(mgr.device_read(h) != nullptr);
  CHECK(mgr.device_occupied_bytes(0) >= 4096);
  // Host 访问接口拒绝设备槽。
  CHECK_THROWS_AS(mgr.host_read(h, 16), std::invalid_argument);
  CHECK_THROWS_AS((mgr.host_write(h, 16)), std::invalid_argument);

  mgr.release_payload(h);
  // 延迟释放:空闲保留仍计占用;同容量复用命中同槽。
  const mem::Accounting after_release = mgr.global_accounting(MemoryTier::kDevice);
  CHECK(after_release.reserved_in_use == 0);
  CHECK(after_release.reserved_idle_retained >= 4096);
  const BufferHandle again = mgr.allocate_payload(4096, MemoryTier::kDevice, 0);
  CHECK(after_release.reserved_in_use + after_release.reserved_idle_retained ==
        mgr.global_accounting(MemoryTier::kDevice).reserved_in_use +
            mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained);
  mgr.release_payload(again);
  CHECK(mgr.reclaim_idle(true) >= 4096);
  CHECK(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained == 0);
}

TEST_CASE("repeated context creation reclaims only idle workspace shortfall", "[memory][hip]") {
  constexpr std::uint64_t mib = 1u << 20;
  auto& mgr = mem::MemoryManager::instance();
  mgr.reclaim_idle(true);
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  compqsim::compression::CompressedBlock live;
  live.payload = mgr.allocate_payload(mib, MemoryTier::kDevice, 0);
  const auto* ptr = mgr.device_read(live.payload);
  {
    std::vector<compqsim::compression::CompressedBlock> previous(3);
    for (auto& block : previous)
      block.payload = mgr.allocate_payload(mib, MemoryTier::kDevice, 0);
  }
  REQUIRE(mgr.device_occupied_bytes(0) == 4 * mib);
  auto options = compqsim::test::runtime_options(16, 18);
  options.device_memory_budget_mb = 5;
  const auto circuit = compqsim::CircuitBuilder(18).h(16).h(17).build();
  const auto plan = compqsim::plan(circuit, options, 1);
  for (int run = 0; run < 2; ++run) {
    auto context = compqsim::create_execution_context(options, plan, {}, {});
    CHECK(context->workspace_amplitudes() == (1u << 18));
    CHECK(mgr.device_occupied_bytes(0) == 5 * mib);
    CHECK(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained == 2 * mib);
    CHECK(mgr.device_read(live.payload) == ptr);
  }
  options.device_memory_budget_mb = 2;
  CHECK_THROWS_AS(compqsim::create_execution_context(options, plan, {}, {}), std::invalid_argument);
  CHECK(mgr.device_read(live.payload) == ptr);
  live.reset();
  mgr.reclaim_idle(true);
}

TEST_CASE("native batch cap agrees across preflight and context construction",
          "[memory][hip][batch-width]") {
  auto options = compqsim::test::runtime_options(16, 20);
  options.codec = "native";
  const auto circuit = compqsim::CircuitBuilder(20).h(16).h(17).h(18).h(19).build();
  auto plan = compqsim::plan(circuit, options, 1);
  REQUIRE(compqsim::workspace_shape(plan).qubits == 20);
  plan.config.workspace = compqsim::WorkspaceMode::kSingle;
  plan.config.codec_batch_cap = 8;

  const auto profile = compqsim::context_planning::estimate_context_profile(
      options, plan, 8, false);
  const auto estimate = compqsim::estimate_context_memory(options, plan, {});
  CHECK(estimate.device_bytes == profile.device_bytes(false));
  CHECK(estimate.host_bytes == profile.host_bytes());
  auto context = compqsim::create_execution_context(options, plan, {}, {});
  CHECK(context->stats().native_batch_capacity_blocks == 8);
  CHECK_FALSE(context->stage_pipeline_enabled());
}

TEST_CASE("device budget: idle satisfies demand without new physical bytes",
          "[memory][hip]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));

  const BufferHandle warm = mgr.allocate_payload(4096, MemoryTier::kDevice, 0);
  mgr.release_payload(warm);  // 空闲保留 4096

  // 增量判定:需求 ≤ 空闲 → 不新增物理;占用 + 0 ≤ 上界(自动口径)。
  CHECK(mgr.device_admits(0, 0, 4096));
  // 显式小预算:占用(4096 空闲)+ 需新增(0)≈ 4096 ≤ 1 MiB → 容纳。
  CHECK(mgr.device_admits(0, 1, 4096));
  // 需新增物理(≈2 MiB − 空闲)使占用 + 增量 ≈ 2 MiB > 1 MiB 预算 → 拒绝。
  CHECK_FALSE(mgr.device_admits(0, 1, 2 << 20));

  CHECK(mgr.reclaim_idle(true) >= 4096);
}

TEST_CASE("device tier: incompatible idle under tight user budget reclaims within quota",
          "[memory][hip]") {
  // R1 真机边界(best-fit 口径):3 MiB 空闲槽对 1 MiB 请求不可借用
  //(> 2× 上界)。2 MiB 用户预算。缺陷形态(空闲总量抵扣)会保留 3M
  // 空闲并新分配 1M,物理占用 4M 突破配额;正确契约:准入拒绝 → 回收
  // 空闲 → 新物理 1M。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  REQUIRE(mgr.reclaim_idle(true) >= 0);
  const std::uint64_t occupied_before = mgr.device_occupied_bytes(0);

  const BufferHandle warm = mgr.allocate_payload(3 << 20, MemoryTier::kDevice, 0);
  REQUIRE(!warm.null());
  mgr.release_payload(warm);
  REQUIRE(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained >= 3 << 20);

  const BufferHandle h = mgr.try_allocate_device(1 << 20, 0, 2);  // 2 MiB 预算
  REQUIRE(!h.null());
  CHECK(h.tier == MemoryTier::kDevice);
  CHECK(mgr.device_occupied_bytes(0) - occupied_before == 1 << 20);  // ≤ 预算
  CHECK(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained == 0);
  mgr.release_payload(h);
  CHECK(mgr.reclaim_idle(true) >= 1 << 20);  // 清基线(借用腿从零空闲开始)

  // 借用腿:空闲 3 MiB 槽 + 2 MiB 请求(≤ 2× 上界)→ 直接借用,零新物理,
  // 占用不增(真机不锁定 free 字节;零底层申请以计量计数验证)。
  const BufferHandle warm2 = mgr.allocate_payload(3 << 20, MemoryTier::kDevice, 0);
  REQUIRE(!warm2.null());
  mgr.release_payload(warm2);
  const mem::DeviceMeters before = mgr.device_meters(0);
  const BufferHandle borrowed = mgr.try_allocate_device(2 << 20, 0, 16);
  REQUIRE(!borrowed.null());
  CHECK(borrowed.capacity == 3 << 20);  // 实际槽容量
  const mem::DeviceMeters after = mgr.device_meters(0);
  CHECK(after.device_pool_allocs == before.device_pool_allocs);
  CHECK(after.device_reuse_hits == before.device_reuse_hits + 1);
  CHECK(mgr.device_occupied_bytes(0) - occupied_before == 3 << 20);
  mgr.release_payload(borrowed);
  CHECK(mgr.reclaim_idle(true) >= 3 << 20);
}

TEST_CASE("best-fit borrow across block sizes: b18 slots serve b17 outputs; old-result coexistence",
          "[memory][hip]") {
  // 窗口定向审计:窗口模型按 capacity_bound 预测持久增长;best-fit 借用
  // 更大槽时物理占用不变(idle→in_use),准入硬闸门按实际占用判定。
  // 双向断言:不超卖(设备占用恒 ≤ 用户预算)、不错误拒绝(模拟完成、
  // 数值正确、旧 Result 仍可查询)。b18 raw 块 = 2 MiB,b17 = 1 MiB:
  // 恰为"2 MiB 槽借 1 MiB 请求"的边界构造(2 MiB = 2×1 MiB)。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  mgr.reclaim_idle(true);

  const compqsim::Circuit circuit = mixed_circuit(19);
  const std::uint64_t budget = 256u << 20;

  // 腿 1:b18 产物释放 → 空闲 2 MiB 槽 → b17 输出借用。
  {
    compqsim::Options big = compqsim::test::runtime_options(18, 19);
    {
      auto donor = compqsim::simulate(circuit, big);
      CHECK(std::abs(donor.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
    }  // 析构 → 2 MiB 槽进空闲保留
    REQUIRE(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained >= 2 << 20);

    compqsim::Options small = compqsim::test::runtime_options(17, 19);
    small.device_memory_budget_mb = budget >> 20;
    const mem::DeviceMeters before = mgr.device_meters(0);
    auto result = compqsim::simulate(circuit, small);
    CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
    CHECK(mgr.device_occupied_bytes(0) <= budget);  // 不超卖
    CHECK(mgr.device_meters(0).device_reuse_hits > before.device_reuse_hits);  // 借用发生
    const auto& want = compqsim::test::reference_statevector(circuit);
  const auto indices = compqsim::test::all_indices(circuit.num_qubits);
    compqsim::test::require_fp32_amplitudes_close(result.amplitudes(indices), want);
  }

  // 腿 2:旧 Result 共存(b18 驻留在租)下运行 b17:仍完成且互不串线。
  {
    compqsim::Options big = compqsim::test::runtime_options(18, 19);
    compqsim::Options small = compqsim::test::runtime_options(17, 19);
    small.device_memory_budget_mb = budget >> 20;
    auto old_result = compqsim::simulate(circuit, big);
    CHECK(mgr.device_occupied_bytes(0) > 0);  // 旧 Result 持久占用入账
    auto result = compqsim::simulate(circuit, small);
    CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
    CHECK(std::abs(old_result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
    CHECK(old_result.amplitude(0).real() == result.amplitude(0).real());
    CHECK(mgr.device_occupied_bytes(0) <= budget);
  }
}

TEST_CASE("device tier: external registration growth counts and invalidates free cache",
          "[memory][hip]") {
  // 外部登记增长:占用口径精确 +512 MiB(确定性);自动预算随之收缩
  //(近似量,真机 free 读数可能受其他使用者影响,不锁绝对值,容差 64 MiB)。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  mgr.reclaim_idle(true);
  const std::uint64_t budget_before = mgr.device_budget_bytes(0, 0);
  const std::uint64_t occupied_before = mgr.device_occupied_bytes(0);

  mgr.note_external_device_usage(0, "test:external-growth", 512 << 20);
  CHECK(mgr.device_occupied_bytes(0) - occupied_before == 512u << 20);
  const mem::DeviceUsage usage = mgr.device_usage(0, 0);
  CHECK(usage.occupied_bytes == mgr.device_occupied_bytes(0));
  CHECK(usage.budget_bytes == mgr.device_budget_bytes(0, 0));
  CHECK(usage.room_bytes() == (usage.budget_bytes > usage.occupied_bytes
                                   ? usage.budget_bytes - usage.occupied_bytes
                                   : 0));
  const std::int64_t budget_delta =
      static_cast<std::int64_t>(mgr.device_budget_bytes(0, 0)) -
      static_cast<std::int64_t>(budget_before);
  const std::int64_t expected = static_cast<std::int64_t>(512u << 20);
  CHECK(budget_delta > expected - (64 << 20));
  CHECK(budget_delta < expected + (64 << 20));
  mgr.note_external_device_usage(0, "test:external-growth", 0);
}

TEST_CASE("try_allocate_device falls back to null under tight budget", "[memory][hip]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  const std::uint64_t spills_before = mgr.device_spill_count();

  // 1 MiB 预算容不下 4 MiB 需求 → 空句柄(降级由调用方落 Host)。
  const BufferHandle h = mgr.try_allocate_device(4 << 20, 0, 1);
  CHECK(h.null());
  CHECK(mgr.device_spill_count() == spills_before + 1);

  // 自动预算(空闲推导)可容纳 → 成功。
  const BufferHandle ok = mgr.try_allocate_device(64 << 10, 0, 0);
  CHECK(!ok.null());
  mgr.release_payload(ok);
  CHECK(mgr.reclaim_idle(true) >= 64 << 10);
}

TEST_CASE("residency and demotion: publish, materialize, accounting", "[memory][hip]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  const std::uint64_t set = mgr.create_auto_set();

  const auto meta = compqsim::test::raw_meta(32, 256);

  // 设备驻留发布 → 宿主取回语义(降级 D2H)。
  compqsim::compression::CompressedBlock block;
  block.id = 1;
  block.meta = meta;
  block.payload = mgr.allocate_payload(256, MemoryTier::kDevice, 0);
  std::byte* dev = static_cast<std::byte*>(mgr.device_write(block.payload, 256));
  // 填充设备缓冲:经 Host staging 不便,此处用零块(256B 设备分配默认
  // 未清零 —— 断言只关心降级后 Host 可读且内容一致,取回前后一致即可)。
  mgr.install_block(set, std::move(block));
  CHECK(mgr.find_block(set, 1)->payload.tier == MemoryTier::kDevice);

  const std::size_t len = 256;
  std::vector<std::byte> before_host;
  {
    // 降级 → Host 句柄;二次降级 no-op。
    mgr.demote_block(set, 1);
    const auto* rec = mgr.find_block(set, 1);
    CHECK(rec->payload.tier == MemoryTier::kHost);
    const std::byte* p = mgr.host_read(rec->payload, len);
    before_host.assign(p, p + len);
    mgr.demote_block(set, 1);  // no-op 路径
    const std::byte* q = mgr.host_read(mgr.find_block(set, 1)->payload, len);
    CHECK(std::equal(before_host.begin(), before_host.end(), q));
  }

  mgr.destroy_set(set);
  mgr.reclaim_idle(true);
}

TEST_CASE("forced device spill: end-to-end correctness and queries", "[memory][hip]") {
  // 回归:紧设备预算强制溢出(产出驻留装不下 → 降级 Host)。此前门禁
  // 全部运行在自动预算(从不溢出),该路径的正确性未被覆盖 —— 曾暴露
  // staging 上传/下载槽混用覆写(norm≈0.01)。全流程 simulate + 查询
  // 必须:数值正确、确有降级。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));

  const compqsim::Circuit circuit = mixed_circuit(20);
  compqsim::Options options = compqsim::test::runtime_options(9, 11);  // FP32 块 4KiB，完整态 8MiB
  options.device_memory_budget_mb = 5;
  // 状态自身 8MiB > 5MiB 设备预算，保证溢出而不依赖上下文内部常量；
  // b/g 保持小工作区，Host 不限额，因此应可完成并正确查询。
  auto result = compqsim::simulate(circuit, options);
  CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);

  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  const auto indices = compqsim::test::all_indices(circuit.num_qubits);
  compqsim::test::require_fp32_amplitudes_close(result.amplitudes(indices), want);
  CHECK(mgr.device_spill_count() > 0);
}

TEST_CASE("simulate under old-result occupancy completes and queries", "[memory][hip]") {
  // 多 Result 共存:旧 Result 的设备/Host 占用登记在账,新模拟在其
  // 占用下仍正确完成(设备层增量判定;结果互不串线)。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));

  const compqsim::Circuit circuit = mixed_circuit(8);
  compqsim::Options options = compqsim::test::runtime_options(3, 5);
  auto first = compqsim::simulate(circuit, options);
  CHECK(mgr.device_occupied_bytes(0) > 0);  // 旧 Result 的持久占用入账

  auto second = compqsim::simulate(circuit, options);
  CHECK(std::abs(second.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
  CHECK(std::abs(first.norm() - 1.0) <= compqsim::test::kFp32Short.l2);  // 旧 Result 仍可查询
  CHECK(first.amplitude(0).real() == second.amplitude(0).real());
}

TEST_CASE("failed run cleans up; old result survives; next run works", "[memory][hip]") {
  // 协调拒绝(窗口准入 w==0,UniformConfigError):失败运行不泄漏集合/
  // 租约/交换状态;旧 Result 仍可查询;后续合法模拟正常运行。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));

  const compqsim::Circuit circuit = mixed_circuit(8);
  compqsim::Options options = compqsim::test::runtime_options(3, 5);
  auto survivor = compqsim::simulate(circuit, options);

  compqsim::Options doomed = options;
  doomed.window_host_budget_mb = 1;  // 单组足印 > 1 MiB → w==0 协调拒绝
  // RCCL 计价(去打包帧):单组足印 ≈ 2×(块容量+信封);b=22 单块 32MiB,
  // 单组输出暂存即远超 1MiB 窗口预算(与旧打包口径同结论)。
  doomed.block_qubits = 22;
  doomed.group_qubits = 23;
  const compqsim::Circuit wide = mixed_circuit(24);
  REQUIRE_THROWS_AS(compqsim::simulate(wide, doomed), std::invalid_argument);

  // 旧 Result 完好,账本无残留集合(失败运行的 state 已析构)。
  CHECK(std::abs(survivor.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
  auto third = compqsim::simulate(circuit, options);
  CHECK(std::abs(third.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
}

TEST_CASE("GroupOperation misuse: taking outputs before completion throws",
          "[memory][hip]") {
  // 交接约定:输出只能在推进完成后取走;在途取走 = 编程误用(普通抛出,
  // 两构建一致)。在途析构的硬契约(契约构建中止诊断)由代码承担 ——
  // GPU 上下文不过 fork,不在测试中演示进程级中止。
  const compqsim::Circuit circuit = mixed_circuit(8);
  compqsim::Options options = compqsim::test::runtime_options(3, 5);
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options, 1);
  auto context = compqsim::create_execution_context(options, p, {}, compqsim::compression::RuntimeSwitches{});
  compqsim::CompressedState state(p.layout, 0, 1);
  compqsim::initialize_state(state, options, *context);
  const compqsim::Stage& stage = p.stages.front();
  const compqsim::PreparedGateGroup prep(stage, p.layout.block_qubits);
  compqsim::BlockGroupIterator it(p.layout, stage.inner);
  compqsim::GroupOperation op(prep, it, 0, options, *context,
                              compqsim::test::group_inputs(state, it, 0), false);
  REQUIRE_THROWS_AS(op.take_outputs(), std::invalid_argument);
  // 正常推进到完成后取走(析构路径随之合法)。
  while (!op.advance()) {
  }
  op.end_group();
  CHECK(op.take_outputs().size() == it.blocks_per_group());
}

TEST_CASE("async pipeline outputs match byte-level across repeated advances",
          "[memory][hip]") {
  // 延迟完成下的输出独立性:推进式编码(poll 循环)与冻结基线同字节。
  // 连续两个 GroupOperation 交替推进,先完成者的已发布输出不受后者
  // 编码/持久化影响(临时编码缓冲按槽位串行复用,流序保证)。
  const compqsim::Circuit circuit = mixed_circuit(10);
  compqsim::Options options = compqsim::test::runtime_options(4, 6);
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options, 1);
  auto context = compqsim::create_execution_context(options, p, {}, compqsim::compression::RuntimeSwitches{});
  compqsim::CompressedState state(p.layout, 0, 1);
  compqsim::initialize_state(state, options, *context);
  const compqsim::Stage& stage = p.stages.front();
  const compqsim::PreparedGateGroup prep(stage, p.layout.block_qubits);
  compqsim::BlockGroupIterator it(p.layout, stage.inner);
  REQUIRE(it.group_count() >= 2);

  const std::vector<compqsim::compression::CompressedBlock> out0 =
      compqsim::test::run_group_to_completion(prep, it, 0, options,
                                              *context, state);
  std::vector<std::vector<std::byte>> snapshot;
  for (const auto& block : out0) {
    if (block.meta.payload_len == 0) {
      REQUIRE(block.meta.representation == compqsim::compression::Representation::kZero);
      snapshot.emplace_back();
      continue;
    }
    const std::byte* data = mem::block_payload_read(block);
    snapshot.emplace_back(data, data + block.meta.payload_len);
  }
  static_cast<void>(
      compqsim::test::run_group_to_completion(prep, it, 1, options,
                                              *context, state));
  for (std::size_t i = 0; i < out0.size(); ++i) {
    if (out0[i].meta.payload_len == 0) {
      CHECK(snapshot[i].empty());
      continue;
    }
    const std::byte* data = mem::block_payload_read(out0[i]);
    CHECK(std::equal(data, data + out0[i].meta.payload_len, snapshot[i].begin()));
  }
}

TEST_CASE("device budget admission is monotonic on the 20/30/40 MiB ladder",
          "[memory][hip][budget]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  const compqsim::Circuit circuit = mixed_circuit(20);
  // Below the minimum context demand the startup admission must reject
  // uniformly (UniformConfigError), which circuit_bench turns into a single
  // config_error record with exit code 2 instead of a process abort.
  {
    compqsim::Options options;
    options.codec = "native";
    options.block_qubits = 16;
    options.group_qubits = 18;
    options.device_memory_budget_mb = 1;
    CHECK_THROWS_AS(compqsim::simulate(circuit, options), compqsim::UniformConfigError);
  }
  const std::size_t budgets[] = {20, 30, 40};
  bool success[3] = {false, false, false};
  for (std::size_t i = 0; i < 3; ++i) {
    mgr.reclaim_idle(true);
    compqsim::Options options;
    options.codec = "native";
    options.block_qubits = 16;
    options.group_qubits = 18;
    options.device_memory_budget_mb = budgets[i];
    try {
      auto result = compqsim::simulate(circuit, options);
      success[i] = true;
      CHECK(std::abs(result.norm() - 1.0) <= compqsim::test::kFp32Short.l2);
    } catch (const compqsim::UniformConfigError&) {
      success[i] = false;
    } catch (const std::exception& error) {
      FAIL("non-uniform memory rejection at " << budgets[i] << " MiB: " << error.what());
    }
  }
  if (success[0]) CHECK(success[1]);
  if (success[1]) CHECK(success[2]);
}

#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
TEST_CASE("host transient peak excludes device-tier payloads", "[memory][hip]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  mgr.reset_host_transient_peak();
  const std::uint64_t at_reset = mgr.host_transient_peak();

  const BufferHandle dev = mgr.allocate_payload(65536, MemoryTier::kDevice, 0);
  REQUIRE(!dev.null());
  CHECK(mgr.host_transient_peak() == at_reset);  // 纯 Device 驻留不进 Host 账本峰值
  mgr.release_payload(dev);
  CHECK(mgr.host_transient_peak() == at_reset);

  const BufferHandle host = mgr.allocate_payload(4096);
  CHECK(mgr.host_transient_peak() > at_reset);
  mgr.release_payload(host);
  mgr.reclaim_idle(true);
  mgr.reclaim_idle(false);
}
#endif

TEST_CASE("alias snapshot device bytes scale with group width (g18/g20)", "[memory][hip][alias]") {
  // b=16:完整组快照 = bpg × 2^16 × 8B(g18:4×512KiB=2MiB,g20:16×512KiB=8MiB),
  // 必须经 estimate_context_profile 进入设备总估算(与构造期实际分配对齐)。
  for (const auto [group_qubits, expected_mib] : {std::pair{18u, 2u}, {20u, 8u}}) {
    CAPTURE(group_qubits);
    compqsim::CircuitBuilder builder(24);
    for (std::uint32_t q = 0; q < 24; ++q) builder.h(q);
    const auto circuit = builder.build();
    compqsim::Options options;
    options.codec = "native";
    options.block_qubits = 16;
    options.group_qubits = group_qubits;
    const auto plan = compqsim::plan(circuit, options, 4);
    const auto profile = compqsim::context_planning::estimate_context_profile(
        options, plan, /*batch_width=*/2, /*norm_audit=*/false,
        /*rank_count=*/4);
    const std::uint64_t snapshot_bytes =
        static_cast<std::uint64_t>(profile.alias_blocks) * (std::uint64_t{1} << 16) *
        sizeof(float2);
    CHECK(snapshot_bytes == std::uint64_t{expected_mib} << 20);
    CHECK(profile.alias_device_bytes >= snapshot_bytes);
    CHECK(profile.alias_owner_snapshot);
    // 总估算必须包含 Alias 项:删除 device_bytes() 中的 alias_device_bytes
    // 将使总量与分量和不一致。
    const std::uint64_t sum_others = profile.workspace_bytes + profile.io_bytes +
                                     profile.codec_device_bytes +
                                     profile.structure_device_bytes +
                                     profile.diagnostic_device_bytes +
                                     profile.alias_reload_bytes;
    CHECK(profile.device_bytes(false) == sum_others + profile.alias_device_bytes);
  }
}

TEST_CASE("HipDeviceAllocator meta_scratch_peak reports zero at 16 MiB ring wrap-around",
          "[memory][hip]") {
  auto alloc = mem::create_device_allocator(0);
  // Grow meta ring to its 16 MiB cap via one gather_d2d call with 16 MiB / 24B items,
  // or directly probe meta_scratch_peak at the 16 MiB boundary:
  // Regression (C6): requesting an additional slice <= 16 MiB that wraps the ring
  // after meta_cap_bytes_ == 16 MiB must report {0, 0} (not {32 MiB, 32 MiB}).
  constexpr std::size_t kCap = std::size_t{16} << 20;
  constexpr std::size_t kItemCount = kCap / sizeof(compqsim::GatherItem);
  void* dst = alloc->allocate(64);
  void* src = alloc->allocate(64);
  std::vector<compqsim::GatherItem> items(kItemCount, compqsim::GatherItem{src, 0, 0});
  alloc->gather_d2d(dst, items.data(), items.size());
  // Trigger growth up to the exact 16 MiB kMaxMetaCapBytes ceiling (kItemCount*24
  // is 16 bytes shy of 16 MiB), leaving meta_used_bytes_ = 1024 * 24 > 0.
  alloc->gather_d2d(dst, items.data(), 1024);
  // Ring is now at kMaxMetaCapBytes with meta_used_bytes_ > 0; querying a slice
  // that exceeds remaining tail (meta_used + aligned > 16 MiB) while fitting in
  // 16 MiB (aligned <= 16 MiB) wraps around after sync with zero new allocation.
  const mem::ScratchPeak wrap_peak = alloc->meta_scratch_peak(kItemCount * sizeof(compqsim::GatherItem));
  CHECK(wrap_peak.device == 0);
  CHECK(wrap_peak.host_pinned == 0);
  alloc->sync_copy_stream();
  alloc->deallocate(src);
  alloc->deallocate(dst);
}

// Regression: with a sub-16MiB meta ring and meta_used_bytes_ > 0, a slice
// that fits an empty ring must rewind (sync + reuse) instead of computing
// the growth target from the pre-rewind occupancy, doubling the ring and
// tripping the scratch budget. This is the tight-budget remote scatter_d2d
// sliced-fallback path that previously aborted via DeviceOOMError.
TEST_CASE("HipDeviceAllocator meta ring rewinds before growing under tight budget",
          "[memory][hip]") {
  auto alloc = mem::create_device_allocator(0);
  void* dst = alloc->allocate(64);
  void* src = alloc->allocate(64);
  // Grow the ring to its first 16 KiB capacity and leave meta_used > 0
  // (gather_d2d is asynchronous; no sync here).
  std::vector<compqsim::GatherItem> seed(100, compqsim::GatherItem{src, 0, 0});
  alloc->gather_d2d(dst, seed.data(), seed.size());
  // Reject every scratch growth from now on.
  alloc->install_scratch_hooks([](auto, auto, const auto&) { return false; }, nullptr);
  // 600 items * 24 B = 14400 B <= 16 KiB ring, but seed usage (2400 B) makes
  // used + aligned exceed the ring: must sync + rewind + reuse, not grow.
  std::vector<compqsim::GatherItem> slice(600, compqsim::GatherItem{src, 0, 0});
  REQUIRE_NOTHROW(alloc->gather_d2d(dst, slice.data(), slice.size()));
  alloc->sync_copy_stream();
  alloc->deallocate(src);
  alloc->deallocate(dst);
}

TEST_CASE("HipDeviceAllocator separates scratch budget rejection from physical OOM",
          "[memory][hip][scratch]") {
  static_assert(!std::is_base_of_v<mem::DeviceOOMError, mem::ScratchBudgetError>);
  static_assert(!std::is_base_of_v<mem::DeviceOOMError, mem::HostOOMError>);
  auto alloc = mem::create_device_allocator(0);
  void* dst = alloc->allocate(64);
  void* src = alloc->allocate(64);
  alloc->install_scratch_hooks(
      [](std::uint64_t, std::uint64_t, const compqsim::ScratchBudget&) { return false; },
      nullptr);
  // Small local scatter takes the direct-copy shortcut before scratch growth.
  std::vector<compqsim::ScatterItem> small(4, compqsim::ScatterItem{dst, 0, 8});
  CHECK_NOTHROW(alloc->scatter_d2d(src, small.data(), small.size(), false));
  alloc->sync_copy_stream();
  // Larger metadata growth is a budget rejection, never a device OOM.
  std::vector<compqsim::GatherItem> large(1024, compqsim::GatherItem{src, 0, 0});
  bool budget_seen = false, device_oom_seen = false;
  try {
    alloc->gather_d2d(dst, large.data(), large.size());
  } catch (const mem::ScratchBudgetError&) {
    budget_seen = true;
  } catch (const mem::DeviceOOMError&) {
    device_oom_seen = true;
  }
  CHECK(budget_seen);
  CHECK_FALSE(device_oom_seen);
  alloc->sync_copy_stream();
  alloc->deallocate(src);
  alloc->deallocate(dst);
}
