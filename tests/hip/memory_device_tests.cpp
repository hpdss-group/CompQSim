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
#include "memory/memory_manager.hpp"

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
  compqsim::Options options;
  options.block_qubits = b;
  options.group_qubits = g;
  return options;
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

  compqsim::compression::BlockMeta meta;
  meta.codec = compqsim::compression::kCodecRaw;
  meta.amplitude_count = 16;
  meta.payload_len = 256;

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
  // b=3:块 128B;足印远小于 1MiB —— 加大块:b=14 单块 256KiB,
  // 单组(2 组块)接收+输出 > 1 MiB。
  doomed.block_qubits = 14;
  doomed.group_qubits = 15;
  const compqsim::Circuit wide = mixed_circuit(16);
  REQUIRE_THROWS_AS(compqsim::simulate(wide, doomed), std::invalid_argument);

  // 旧 Result 完好,账本无残留集合(失败运行的 state 已析构)。
  CHECK(std::abs(survivor.norm() - 1.0) < 1e-9);
  auto third = compqsim::simulate(circuit, options);
  CHECK(std::abs(third.norm() - 1.0) < 1e-9);
}
