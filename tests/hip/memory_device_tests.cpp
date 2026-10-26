// 阶段②设备层契约测试(HIP;单卡 singleton):设备池分配/复用/延迟
// 释放、预算公式(增量判定/空闲不重复计)、产出即驻留(自发捷径)与
// 受控降级、多 Result 共存与占用、失败运行清理。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "compqsim/simulator.hpp"
#include "hip/support/group_harness.hpp"
#include "hip/support/runtime_options.hpp"
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"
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

compqsim::Options raw_options(std::size_t b, std::size_t g) {
  return compqsim::test::runtime_options(b, g);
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

TEST_CASE("best-fit borrow across block sizes: b17 slots serve b16 outputs; old-result coexistence",
          "[memory][hip]") {
  // 窗口定向审计:窗口模型按 capacity_bound 预测持久增长;best-fit 借用
  // 更大槽时物理占用不变(idle→in_use),准入硬闸门按实际占用判定。
  // 双向断言:不超卖(设备占用恒 ≤ 用户预算)、不错误拒绝(模拟完成、
  // 数值正确、旧 Result 仍可查询)。b17 raw 块 = 2 MiB,b16 = 1 MiB:
  // 恰为"2 MiB 槽借 1 MiB 请求"的边界构造(2 MiB = 2×1 MiB)。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));
  mgr.reclaim_idle(true);

  const compqsim::Circuit circuit = mixed_circuit(18);
  const std::uint64_t budget = 256u << 20;

  // 腿 1:b17 产物释放 → 空闲 2 MiB 槽 → b16 输出借用。
  {
    compqsim::Options big = raw_options(17, 18);
    {
      auto donor = compqsim::simulate(circuit, big);
      CHECK(std::abs(donor.norm() - 1.0) < 1e-9);
    }  // 析构 → 2 MiB 槽进空闲保留
    REQUIRE(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained >= 2 << 20);

    compqsim::Options small = raw_options(16, 18);
    small.device_memory_budget_mb = budget >> 20;
    const mem::DeviceMeters before = mgr.device_meters(0);
    auto result = compqsim::simulate(circuit, small);
    CHECK(std::abs(result.norm() - 1.0) < 1e-9);
    CHECK(mgr.device_occupied_bytes(0) <= budget);  // 不超卖
    CHECK(mgr.device_meters(0).device_reuse_hits > before.device_reuse_hits);  // 借用发生
    const auto& want = compqsim::test::reference_statevector(circuit);
    std::vector<std::uint64_t> indices(want.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
      indices[i] = i;
    }
    compqsim::test::require_amplitudes_close(result.amplitudes(indices), want);
  }

  // 腿 2:旧 Result 共存(b17 驻留在租)下运行 b16:仍完成且互不串线。
  {
    compqsim::Options big = raw_options(17, 18);
    compqsim::Options small = raw_options(16, 18);
    small.device_memory_budget_mb = budget >> 20;
    auto old_result = compqsim::simulate(circuit, big);
    CHECK(mgr.device_occupied_bytes(0) > 0);  // 旧 Result 持久占用入账
    auto result = compqsim::simulate(circuit, small);
    CHECK(std::abs(result.norm() - 1.0) < 1e-9);
    CHECK(std::abs(old_result.norm() - 1.0) < 1e-9);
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

  compqsim::codec::BlockMeta meta;
  meta.codec = compqsim::codec::kCodecRaw;
  meta.amplitude_count = 16;
  meta.payload_len = 256;

  // 设备驻留发布 → 宿主取回语义(降级 D2H)。
  compqsim::codec::CompressedBlock block;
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
    CHECK(mgr.demote_block(set, 1));
    const auto* rec = mgr.find_block(set, 1);
    CHECK(rec->payload.tier == MemoryTier::kHost);
    const std::byte* p = mgr.host_read(rec->payload, len);
    before_host.assign(p, p + len);
    CHECK(mgr.demote_block(set, 1));  // no-op 路径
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

  const compqsim::Circuit circuit = mixed_circuit(12);
  compqsim::Options options = raw_options(8, 10);  // 块 32KiB × 16 块 = 512KiB 态
  options.device_memory_budget_mb = 5;
  // 必然溢出的前提:设备池 = 预算 − 上下文常驻(流/分级暂存/工作区,
  // 未单列常量)≈ 0.8 MiB,小于态 512 KiB + 执行期驻留 → 产出装不下。
  // 溢出是否真的发生由下方 device_spill_count() 断言自证:若上下文常驻
  // 变化使 5 MiB 不再溢出,该断言显式失败 —— 届时按新常驻上调预算,
  // 不改断言语义。
  auto result = compqsim::simulate(circuit, options);
  CHECK(std::abs(result.norm() - 1.0) < 1e-9);

  const std::vector<C> want = compqsim::test::reference_statevector(circuit);
  std::vector<std::uint64_t> indices(want.size());
  for (std::size_t i = 0; i < indices.size(); ++i) {
    indices[i] = i;
  }
  compqsim::test::require_amplitudes_close(result.amplitudes(indices), want);
  CHECK(mgr.device_spill_count() > 0);
}

TEST_CASE("simulate under old-result occupancy completes and queries", "[memory][hip]") {
  // 多 Result 共存:旧 Result 的设备/Host 占用登记在账,新模拟在其
  // 占用下仍正确完成(设备层增量判定;结果互不串线)。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));

  const compqsim::Circuit circuit = mixed_circuit(8);
  compqsim::Options options = raw_options(3, 5);
  auto first = compqsim::simulate(circuit, options);
  CHECK(mgr.device_occupied_bytes(0) > 0);  // 旧 Result 的持久占用入账

  auto second = compqsim::simulate(circuit, options);
  CHECK(std::abs(second.norm() - 1.0) < 1e-9);
  CHECK(std::abs(first.norm() - 1.0) < 1e-9);  // 旧 Result 仍可查询
  CHECK(first.amplitude(0).real() == second.amplitude(0).real());
}

TEST_CASE("failed run cleans up; old result survives; next run works", "[memory][hip]") {
  // 协调拒绝(窗口准入 w==0,UniformConfigError):失败运行不泄漏集合/
  // 租约/交换状态;旧 Result 仍可查询;后续合法模拟正常运行。
  auto& mgr = mem::MemoryManager::instance();
  mgr.attach_device_allocator(0, mem::create_device_allocator(0));

  const compqsim::Circuit circuit = mixed_circuit(8);
  compqsim::Options options = raw_options(3, 5);
  auto survivor = compqsim::simulate(circuit, options);

  compqsim::Options doomed = options;
  doomed.window_host_budget_mb = 1;  // 单组足印 > 1 MiB → w==0 协调拒绝
  // 零证书使发送侧足印如实归零(零块无载荷字节);拒绝阈值改由
  // executor 侧上界项主导:b=15 单块 512KiB,单组(bpg=2)接收+输出
  // 上界 ≈ 2 MiB > 1 MiB —— 与零结构无关地触发 w==0。
  doomed.block_qubits = 15;
  doomed.group_qubits = 16;
  const compqsim::Circuit wide = mixed_circuit(18);
  REQUIRE_THROWS_AS(compqsim::simulate(wide, doomed), std::invalid_argument);

  // 旧 Result 完好,账本无残留集合(失败运行的 state 已析构)。
  CHECK(std::abs(survivor.norm() - 1.0) < 1e-9);
  auto third = compqsim::simulate(circuit, options);
  CHECK(std::abs(third.norm() - 1.0) < 1e-9);
}

TEST_CASE("GroupOperation misuse: taking outputs before ready throws",
          "[memory][hip]") {
  // 交接约定:输出只能在 PayloadReady 后逐块取走;未就绪取走 = 编程误用
  //(普通抛出,两构建一致)。在途析构的硬契约(契约构建中止诊断)由代码
  // 承担 —— GPU 上下文不过 fork,不在测试中演示进程级中止。
  const compqsim::Circuit circuit = mixed_circuit(8);
  compqsim::Options options = raw_options(3, 5);
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  compqsim::initialize_state(state, options, *context);
  const compqsim::Stage& stage = p.stages.front();
  const compqsim::StagePreparation prep =
      compqsim::prepare_stage(stage, p.layout.block_qubits);
  compqsim::BlockGroupIterator it(p.layout, stage.inner);
  compqsim::RangeTracker tracker;
  tracker.reset(it.blocks_per_group());
  compqsim::GroupOperation op(stage, prep, it, 0, 1, options, *context, tracker,
                              state.storage_set(),
                              compqsim::test::group_inputs(state, it, 0),
                              std::vector<bool>(static_cast<std::size_t>(
                                                    it.blocks_per_group()),
                                                true));
  REQUIRE_THROWS_AS(op.take_output(0), std::invalid_argument);
  // 裸驱动同 GroupStream::try_admit 口径预约(每槽保守容量);取走时
  // 在用例侧冲销。
  auto& mem_mgr = compqsim::memory::MemoryManager::instance();
  const std::uint64_t capacity_bound =
      std::max(compqsim::codec::max_encoded_bytes(
                   options.codec, p.layout.block_qubits),
               p.layout.block_bytes());
  mem_mgr.reserve_pending(state.storage_set(),
                          it.blocks_per_group() * capacity_bound);
  // 单通道逐槽推进到完成(裸状态机直驱:输入→门→逐块编码→逐块取走)。
  while (!op.inputs_complete()) {
    op.submit_next_inputs();
  }
  op.submit_gates_once();
  std::size_t taken = 0;
  int busy_lane = -1;
  std::size_t busy_slot = 0;
  std::uint64_t guard_iterations = 0;
  while (taken < it.blocks_per_group()) {
    REQUIRE(++guard_iterations < 100000);  // 死循环保护(裸驱动正确性)
    context->poll_persists();
    if (busy_lane < 0) {
      const std::size_t r = op.next_encode_slot();
      if (r != compqsim::GroupOperation::kNoSlot) {
        op.start_encode(r, 0);
        busy_lane = 0;
        busy_slot = r;
        continue;
      }
      // 释放通道上的 raw 待提交块:借通道提交 persist。
      for (std::size_t r2 = 0; r2 < it.blocks_per_group(); ++r2) {
        if (op.slot_phase(r2) ==
                compqsim::GroupOperation::SlotPhase::kWaitPersistTask &&
            !op.slot_persist_owns_lane(r2)) {
          op.try_submit_raw_persist(r2, 0);
          busy_lane = 0;
          busy_slot = r2;
          break;
        }
      }
      if (busy_lane < 0) {
        continue;
      }
    }
    const auto phase = op.slot_phase(busy_slot);
    if (phase == compqsim::GroupOperation::SlotPhase::kGuardPending ||
        phase == compqsim::GroupOperation::SlotPhase::kCompressPending ||
        phase == compqsim::GroupOperation::SlotPhase::kWaitPersistTask) {
      const auto outcome = op.poll_encode(busy_slot, busy_lane, true);
      if (outcome == compqsim::GroupOperation::PollOutcome::kZeroDone) {
        op.take_output(busy_slot);  // 零证书:产出即可发布
        mem_mgr.release_pending(state.storage_set(), capacity_bound);
        ++taken;
        busy_lane = -1;
        continue;
      }
      if (outcome == compqsim::GroupOperation::PollOutcome::kTaskWaitRaw) {
        busy_lane = -1;  // raw 回退释放通道(persist 稍后借通道)
        continue;
      }
    }
    if (op.slot_phase(busy_slot) ==
            compqsim::GroupOperation::SlotPhase::kPersistSubmitted &&
        op.persist_ready(busy_slot)) {
      op.take_output(busy_slot);
      mem_mgr.release_pending(state.storage_set(), capacity_bound);
      ++taken;
      busy_lane = -1;
    }
  }
  CHECK(taken == it.blocks_per_group());
  // 票据收尾:输入来源读取票据(裸驱动无退休路径)+ 范围票据。
  for (std::size_t r = 0; r < it.blocks_per_group(); ++r) {
    const compqsim::Ticket lease = op.input_lease(r);
    if (lease.valid()) {
      while (!context->ticket_done(lease)) {
        context->poll_persists();
      }
      context->ticket_destroy(lease);
    }
  }
  tracker.destroy_all(*context);
  context->drain();
}

TEST_CASE("async pipeline outputs match byte-level across repeated advances",
          "[memory][hip]") {
  // 延迟完成下的输出独立性:推进式编码(poll 循环)与冻结基线同字节。
  // 连续两个 GroupOperation 交替推进,先完成者的已发布输出不受后者
  // 编码/持久化影响(临时编码缓冲按槽位串行复用,流序保证)。
  const compqsim::Circuit circuit = mixed_circuit(10);
  compqsim::Options options = raw_options(4, 6);
  options.codec = "hipszp";
  options.abs_error_bound = 1e-6;
  const compqsim::ExecutionPlan p = compqsim::plan(circuit, options);
  auto context = compqsim::create_execution_context(options, p);
  compqsim::CompressedState state(p.layout, 0, 1);
  compqsim::initialize_state(state, options, *context);
  const compqsim::Stage& stage = p.stages.front();
  const compqsim::StagePreparation prep =
      compqsim::prepare_stage(stage, p.layout.block_qubits);
  compqsim::BlockGroupIterator it(p.layout, stage.inner);
  REQUIRE(it.group_count() >= 2);

  const std::vector<compqsim::codec::CompressedBlock> out0 =
      compqsim::test::run_group_to_completion(stage, prep, it, 0, options,
                                              *context, state);
  std::vector<std::vector<std::byte>> snapshot;
  for (const auto& block : out0) {
    const std::byte* data = mem::block_payload_read(block);
    snapshot.emplace_back(data, data + block.meta.payload_len);
  }
  static_cast<void>(
      compqsim::test::run_group_to_completion(stage, prep, it, 1, options,
                                              *context, state));
  for (std::size_t i = 0; i < out0.size(); ++i) {
    const std::byte* data = mem::block_payload_read(out0[i]);
    CHECK(std::equal(data, data + out0[i].meta.payload_len, snapshot[i].begin()));
  }
}
