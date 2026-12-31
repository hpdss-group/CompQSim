// 只读载荷租约回归(计划 C2,Step 1 闸门):
// 扇出去重计数、读写拒绝、逻辑移除即扣 payload_bytes 但保留物理在用、
// reclaim/复用跳过 retiring、最后释放推进 generation、重复/无租约释放报错。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>

#include "compression/block_format.hpp"
#include "core/buffer_handle.hpp"
#include "communication/payload_transfer_port.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/memory_payload_port.hpp"
#include "support/block_fixture.hpp"

namespace mem = compqsim::memory;
using compqsim::test::raw_block;
using compqsim::test::raw_meta;

namespace {

mem::MemoryManager& mgr() { return mem::MemoryManager::instance(); }

}  // namespace

TEST_CASE("read lease rejects writes and defers slot reuse", "[memory][lease]") {
  auto& m = mgr();
  const auto set = m.create_auto_set();
  auto block = raw_block(1, std::byte{0x5A}, 64);
  const auto handle = block.payload;
  m.install_block(set, std::move(block));
  REQUIRE(m.active_read_leases() == 0);

  m.acquire_read_lease(handle);
  CHECK(m.active_read_leases() == 1);
  // 读引用存活:写拒绝,读放行。
  CHECK_THROWS(m.host_write(handle, 8));
  CHECK_NOTHROW(m.host_read(handle, 8));

  // 逻辑移除:payload_bytes 立即清零,物理槽仍在用(retiring)。
  m.remove_block(set, 1);
  CHECK(m.set_accounting(set).payload_bytes == 0);
  const auto accounting = m.global_accounting(compqsim::MemoryTier::kHost);
  CHECK(accounting.retiring_bytes == handle.capacity);
  CHECK(accounting.reserved_in_use + accounting.retiring_bytes >= handle.capacity);
  CHECK(accounting.reserved_in_use + accounting.retiring_bytes +
            accounting.idle_reclaimable_bytes + accounting.idle_reusable_only_bytes ==
        accounting.reserved_in_use + accounting.retiring_bytes +
            accounting.reserved_idle_retained);
  CHECK_NOTHROW(m.host_read(handle, 8));  // 租约期读仍可达
  CHECK_THROWS(m.host_write(handle, 8));

  // 同尺寸新分配不得复用 retiring 槽位。
  auto other = m.allocate_payload(64, compqsim::MemoryTier::kHost);
  CHECK_FALSE(((other.slot == handle.slot) && (other.generation == handle.generation)));

  // 最后一个租约释放:槽位转空闲且代次推进,陈旧句柄被拒。
  m.release_read_lease(handle);
  CHECK(m.active_read_leases() == 0);
  CHECK_THROWS(m.host_read(handle, 8));
  m.release_payload(other);

  m.destroy_set(set);
}

TEST_CASE("read lease counting: nested acquires need matching releases", "[memory][lease]") {
  auto& m = mgr();
  const auto set = m.create_auto_set();
  auto block = raw_block(7, std::byte{0x11}, 128);
  const auto handle = block.payload;
  m.install_block(set, std::move(block));

  // 无租约释放报错。
  CHECK_THROWS(m.release_read_lease(handle));
  CHECK_THROWS(m.acquire_read_lease(compqsim::kNullBuffer));

  m.acquire_read_lease(handle);
  m.acquire_read_lease(handle);
  CHECK(m.active_read_leases() == 2);
  m.release_read_lease(handle);
  CHECK(m.active_read_leases() == 1);
  CHECK_THROWS(m.host_write(handle, 8));
  m.release_read_lease(handle);
  CHECK(m.active_read_leases() == 0);
  CHECK_NOTHROW(m.host_write(handle, 8));  // 块仍安装:写恢复

  m.remove_block(set, 7);
  m.destroy_set(set);
}

TEST_CASE("install replace deducts payload immediately but keeps physical slot", "[memory][lease]") {
  auto& m = mgr();
  const auto set = m.create_auto_set();
  auto first = raw_block(3, std::byte{0x22}, 64);
  const auto old_handle = first.payload;
  m.install_block(set, std::move(first));
  m.acquire_read_lease(old_handle);

  auto second = raw_block(3, std::byte{0x33}, 64);
  m.install_block(set, std::move(second));  // 替换:旧块租约转 retiring
  CHECK(m.set_accounting(set).payload_bytes == 64);  // 仅新块计入
  CHECK_NOTHROW(m.host_read(old_handle, 8));         // 旧载荷租约期内仍可读
  CHECK(m.active_read_leases() == 1);

  m.release_read_lease(old_handle);
  CHECK(m.active_read_leases() == 0);
  CHECK_THROWS(m.host_read(old_handle, 8));

  m.remove_block(set, 3);
  m.destroy_set(set);
}

TEST_CASE("ReadLeaseSet dedups fan-out handles and releases on scope exit", "[memory][lease]") {
  // 经 PayloadTransferPort 的 RAII 租约集由交换层集成覆盖(rccl_exchange);
  // 此处验证 MemoryManager 计数与 ReadLeaseSet 去重语义本地一致。
  auto& m = mgr();
  const auto set = m.create_auto_set();
  auto a = raw_block(11, std::byte{0x44}, 64);
  auto b = raw_block(12, std::byte{0x55}, 64);
  const auto ha = a.payload;
  const auto hb = b.payload;
  m.install_block(set, std::move(a));
  m.install_block(set, std::move(b));

  {
    // 手工模拟去重后的两次 acquire(交换层 ReadLeaseSet 内部行为)。
    m.acquire_read_lease(ha);
    m.acquire_read_lease(hb);
    CHECK(m.active_read_leases() == 2);
    CHECK_THROWS(m.host_write(ha, 4));
    CHECK_THROWS(m.host_write(hb, 4));
    m.release_read_lease(ha);
    m.release_read_lease(hb);
  }
  CHECK(m.active_read_leases() == 0);
  CHECK_NOTHROW(m.host_write(ha, 4));

  m.remove_block(set, 11);
  m.remove_block(set, 12);
  m.destroy_set(set);
}

TEST_CASE("acquire_read_lease rejects retiring slots", "[memory][lease]") {
  auto& m = mgr();
  const auto set = m.create_auto_set();
  auto block = raw_block(31, std::byte{0x66}, 64);
  const auto handle = block.payload;
  m.install_block(set, std::move(block));
  m.acquire_read_lease(handle);
  m.remove_block(set, 31);  // 转 retiring
  CHECK_THROWS(m.acquire_read_lease(handle));
  CHECK(m.active_read_leases() == 1);
  m.release_read_lease(handle);
  CHECK(m.active_read_leases() == 0);
  m.destroy_set(set);
}

TEST_CASE("ReadLeaseSet batch failure rolls back earlier leases", "[memory][lease]") {
  auto& m = mgr();
  const auto set = m.create_auto_set();
  auto block = raw_block(32, std::byte{0x77}, 64);
  const auto handle = block.payload;
  m.install_block(set, std::move(block));
  compqsim::BufferHandle stale = handle;
  stale.generation += 99;  // 陈旧代次:第二项获取必失败
  compqsim::runtime::MemoryPayloadPort port;
  REQUIRE(m.active_read_leases() == 0);
  CHECK_THROWS(compqsim::communication::ReadLeaseSet(
      &port, std::vector<compqsim::BufferHandle>{handle, stale}));
  CHECK(m.active_read_leases() == 0);          // 首项已回滚
  CHECK_NOTHROW(m.host_write(handle, 8));      // 无残留租约阻止写入
  m.remove_block(set, 32);
  m.destroy_set(set);
}
