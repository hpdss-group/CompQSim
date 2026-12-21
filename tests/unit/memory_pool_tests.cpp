// MemoryManager 契约测试(HIP-free):缓冲租约与 generation 身份、唯一
// 块表(存储集合)、已发布记录与操作输入分离、四口径核算恒等式、空闲
// 回收、块构造/移动语义。进程级单例跨测试用例共享——每个用例自清理
//(集合销毁/租约归还),manager 析构断言(契约构建)兜底。
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <utility>


#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "core/buffer_handle.hpp"
#include "memory/host_lease.hpp"
#include "communication/ipc_slab_manager.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"

namespace mem = compqsim::memory;
namespace cf = compqsim::compression;
using compqsim::BlockId;
using compqsim::BufferHandle;
using compqsim::MemoryTier;

namespace {

using compqsim::test::raw_meta;

}  // namespace

TEST_CASE("payload lease allocates by actual length with bounded rounding", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const std::uint64_t len = 1000;
  const BufferHandle h = mgr.allocate_payload(len);
  CHECK(!h.null());
  CHECK(h.tier == MemoryTier::kHost);
  CHECK(h.capacity >= len);
  // 有界取整:浪费上界 = min(cap-1, 4095)。
  CHECK(h.capacity - len <= mem::MemoryManager::round_capacity(len) - len);
  CHECK(h.capacity == mem::MemoryManager::round_capacity(len));
  // 写读往返。
  std::byte* w = mgr.host_write(h, len);
  std::fill(w, w + len, std::byte{0x5A});
  const std::byte* r = mgr.host_read(h, len);
  CHECK(r[0] == std::byte{0x5A});
  CHECK(r[len - 1] == std::byte{0x5A});
  // 越界访问拒绝。
  CHECK_THROWS_AS(mgr.host_read(h, h.capacity + 1), std::invalid_argument);
  CHECK_THROWS_AS(mgr.host_write(h, h.capacity + 1), std::invalid_argument);
  mgr.release_payload(h);
  CHECK(mgr.global_accounting(MemoryTier::kHost).reserved_in_use == 0);
  mgr.reclaim_idle();
}

TEST_CASE("stale handle after slot reuse is rejected", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const BufferHandle a = mgr.allocate_payload(64);
  std::byte* w = mgr.host_write(a, 64);
  std::fill(w, w + 64, std::byte{0x11});
  mgr.release_payload(a);

  // 同容量复用:大概率同槽位(空闲表精确容量命中),旧句柄必须被拒。
  const BufferHandle b = mgr.allocate_payload(64);
  std::byte* bw = mgr.host_write(b, 64);
  std::fill(bw, bw + 64, std::byte{0x22});

  CHECK_THROWS_AS(mgr.host_read(a, 64), std::invalid_argument);   // 陈旧句柄读
  CHECK_THROWS_AS(mgr.host_write(a, 64), std::invalid_argument);  // 陈旧句柄写
  CHECK_THROWS_AS(mgr.release_payload(a), std::invalid_argument); // 陈旧句柄释放
  CHECK_THROWS_AS(mgr.release_payload(BufferHandle{}), std::invalid_argument);  // 空句柄
  // 新句柄仍可正常访问(复用后的缓冲是 B 的数据)。
  CHECK(mgr.host_read(b, 64)[0] == std::byte{0x22});
  mgr.release_payload(b);                                          // 正常释放
  CHECK_THROWS_AS(mgr.release_payload(b), std::invalid_argument);  // 重复释放
  mgr.reclaim_idle();
}

TEST_CASE("generation advance stops at exhaustion", "[memory]") {
  // 纯函数边界:递增规则三入口共用(租出/归还递增,重建发行保存值);
  // 回绕到 0(空句柄值)必须返回空,由调用方停用该索引。
  CHECK(compqsim::detail::next_generation(0) == std::optional<std::uint64_t>{1});
  CHECK(compqsim::detail::next_generation(41) == std::optional<std::uint64_t>{42});
  CHECK(!compqsim::detail::next_generation(
             std::numeric_limits<std::uint64_t>::max())
             .has_value());
}

TEST_CASE("stale handle after physical reclaim is rejected", "[memory]") {
  // P0 回归:物理回收销毁槽对象后,同索引重建的新租约不得与旧句柄同名。
  auto& mgr = mem::MemoryManager::instance();
  const BufferHandle a = mgr.allocate_payload(64);
  std::fill(mgr.host_write(a, 64), mgr.host_write(a, 64) + 64, std::byte{0x11});
  mgr.release_payload(a);
  mgr.reclaim_idle();  // 物理回收:槽对象销毁,索引进入回收表

  const BufferHandle b = mgr.allocate_payload(64);  // 同容量重租(大概率同索引)
  std::fill(mgr.host_write(b, 64), mgr.host_write(b, 64) + 64, std::byte{0x22});

  CHECK_THROWS_AS(mgr.host_read(a, 64), std::invalid_argument);   // 旧读拒绝
  CHECK_THROWS_AS(mgr.host_write(a, 64), std::invalid_argument);  // 旧写拒绝
  CHECK_THROWS_AS(mgr.release_payload(a), std::invalid_argument); // 旧释放拒绝
  CHECK(mgr.host_read(b, 64)[0] == std::byte{0x22});  // 新内容不受旧句柄误操作影响
  mgr.release_payload(b);                            // 新租约仅释放一次
  CHECK_THROWS_AS(mgr.release_payload(b), std::invalid_argument);
  mgr.reclaim_idle();
}

TEST_CASE("stale handle after reclaim with different capacity is rejected", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const BufferHandle a = mgr.allocate_payload(64);
  mgr.release_payload(a);
  mgr.reclaim_idle();

  const BufferHandle b = mgr.allocate_payload(128);  // 异容量重建走回收索引
  CHECK_THROWS_AS(mgr.host_read(a, 64), std::invalid_argument);
  CHECK_THROWS_AS(mgr.release_payload(a), std::invalid_argument);
  std::fill(mgr.host_write(b, 128), mgr.host_write(b, 128) + 128, std::byte{0x33});
  CHECK(mgr.host_read(b, 128)[0] == std::byte{0x33});
  mgr.release_payload(b);
  mgr.reclaim_idle();
}

TEST_CASE("stale handles stay rejected across repeated reclaim cycles", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  BufferHandle first;
  for (int cycle = 0; cycle < 4; ++cycle) {
    const BufferHandle h = mgr.allocate_payload(64);
    if (cycle == 0) first = h;
    std::fill(mgr.host_write(h, 64), mgr.host_write(h, 64) + 64,
              static_cast<std::byte>(0x40 + cycle));
    if (cycle > 0) {
      CHECK_THROWS_AS(mgr.host_read(first, 64), std::invalid_argument);
      CHECK_THROWS_AS(mgr.release_payload(first), std::invalid_argument);
    }
    mgr.release_payload(h);
    mgr.reclaim_idle();
  }
  const BufferHandle last = mgr.allocate_payload(64);
  CHECK_THROWS_AS(mgr.host_read(first, 64), std::invalid_argument);
  mgr.release_payload(last);
  mgr.reclaim_idle();
}

TEST_CASE("generation exhaustion at release retires the slot and reclaim frees it",
          "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  const BufferHandle a = mgr.allocate_payload(64);
  mgr.debug_force_generation(a, kMax);
  BufferHandle forged = a;
  forged.generation = kMax;
  mgr.release_payload(forged);  // 归还递增耗尽 → 槽退役进回收表(generation=0)
  CHECK_THROWS_AS(mgr.release_payload(forged), std::invalid_argument);
  CHECK_THROWS_AS(mgr.host_read(forged, 64), std::invalid_argument);

  const BufferHandle b = mgr.allocate_payload(64);  // 退役槽不再发行
  CHECK(b.slot != a.slot);
  CHECK(!b.null());
  const std::uint64_t idle_before = mgr.global_accounting(MemoryTier::kHost).reserved_idle_retained;
  CHECK(idle_before >= a.capacity);
  mgr.reclaim_idle();  // 退役缓冲经统一回收路径释放(不在空闲表中也不遗漏)
  CHECK(mgr.global_accounting(MemoryTier::kHost).reserved_idle_retained ==
        idle_before - a.capacity);
  mgr.release_payload(b);
  mgr.reclaim_idle();
}

TEST_CASE("generation exhaustion at lease retires the slot and reclaim frees it",
          "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  constexpr std::uint64_t kMax = std::numeric_limits<std::uint64_t>::max();
  const BufferHandle a = mgr.allocate_payload(64);
  mgr.debug_force_generation(a, kMax - 1);
  BufferHandle forged = a;
  forged.generation = kMax - 1;
  mgr.release_payload(forged);  // 递增至 MAX 成功入空闲表

  const BufferHandle b = mgr.allocate_payload(64);  // 租出递增耗尽 → 退役 + 新槽
  CHECK(b.slot != a.slot);
  CHECK_THROWS_AS(mgr.host_read(forged, 64), std::invalid_argument);
  CHECK_THROWS_AS(mgr.release_payload(forged), std::invalid_argument);
  CHECK(!b.null());
  mgr.release_payload(b);
  mgr.reclaim_idle();  // 退役槽与空闲槽一并回收,空闲容量归零
  CHECK(mgr.global_accounting(MemoryTier::kHost).reserved_idle_retained == 0);
  CHECK(mgr.global_accounting(MemoryTier::kHost).reserved_in_use == 0);
}

TEST_CASE("concurrent payloads stay isolated and survive release of peers",
          "[memory]") {
  // 内容隔离(不钉内部槽位编号):两个同时存活的载荷互不串写;释放
  // 其一后,另一载荷内容不变、仍可正常回收。
  auto& mgr = mem::MemoryManager::instance();
  const BufferHandle small = mgr.allocate_payload(64);
  const BufferHandle big = mgr.allocate_payload(8192);
  std::byte* w_small = mgr.host_write(small, 4);
  std::byte* w_big = mgr.host_write(big, 4);
  const std::byte a = std::byte{0x5A};
  const std::byte b = std::byte{0xA5};
  w_small[0] = a;
  w_big[0] = b;
  CHECK(mgr.host_read(small, 1)[0] == a);
  CHECK(mgr.host_read(big, 1)[0] == b);
  mgr.release_payload(small);
  CHECK(mgr.host_read(big, 1)[0] == b);  // 释放同伴不影响存活的载荷
  mgr.release_payload(big);
  mgr.reclaim_idle();
}

TEST_CASE("storage sets are isolated by identity", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const std::uint64_t s1 = mgr.create_auto_set();
  const std::uint64_t s2 = mgr.create_auto_set();
  CHECK(s1 != s2);

  mgr.install_block(s1, mem::make_block(7, raw_meta(4, 32), std::byte{0x1}, 32));
  mgr.install_block(s2, mem::make_block(7, raw_meta(4, 32), std::byte{0x2}, 32));

  // 同一 BlockId 在不同集合中互不可见、内容互不干扰。
  REQUIRE(mgr.find_block(s1, 7) != nullptr);
  REQUIRE(mgr.find_block(s2, 7) != nullptr);
  CHECK(mgr.find_block(s1, 7)->meta.payload_len == 32);
  CHECK(mgr.find_block(s2, 8) == nullptr);
  CHECK(mem::block_payload_read(*mgr.find_block(s1, 7))[0] == std::byte{0x1});
  CHECK(mem::block_payload_read(*mgr.find_block(s2, 7))[0] == std::byte{0x2});
  CHECK(mgr.block_count(s1) == 1);
  CHECK(mgr.block_count(s2) == 1);

  // 显式身份:重复创建拒绝;不存在集合的销毁拒绝。
  CHECK_THROWS_AS(mgr.create_set(s1), std::invalid_argument);
  CHECK_THROWS_AS(mgr.destroy_set(s1 + 9999), std::invalid_argument);

  mgr.destroy_set(s1);
  CHECK(mgr.find_block(s1, 7) == nullptr);
  CHECK(mgr.block_count(s1) == 0);
  CHECK(mgr.find_block(s2, 7) != nullptr);  // s2 不受影响
  mgr.destroy_set(s2);
  mgr.reclaim_idle();
}

TEST_CASE("published record is not overwritten by operation input", "[memory]") {
  // 传输接收块 = 操作输入:持有自己的租约,不因同一身份立即安装为当前
  // 块记录 —— 已发布记录保持不变,直至显式发布。
  auto& mgr = mem::MemoryManager::instance();
  const std::uint64_t set = mgr.create_auto_set();
  mgr.install_block(set, mem::make_block(3, raw_meta(8, 64), std::byte{0xA}, 64));

  cf::CompressedBlock received = mem::make_block(3, raw_meta(8, 64), std::byte{0xB}, 64);
  CHECK(mem::block_payload_read(*mgr.find_block(set, 3))[0] == std::byte{0xA});
  CHECK(mem::block_payload_read(received)[0] == std::byte{0xB});

  // 显式发布才替换;随后操作输入块析构(释放其自有租约)。
  mgr.install_block(set, std::move(received));
  CHECK(mem::block_payload_read(*mgr.find_block(set, 3))[0] == std::byte{0xB});
  CHECK(mgr.block_count(set) == 1);

  mgr.destroy_set(set);
  mgr.reclaim_idle();
}

TEST_CASE("accounting identity counts each physical allocation once", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const std::uint64_t set = mgr.create_auto_set();
  mgr.install_block(set, mem::make_block(1, raw_meta(16, 128), std::byte{0}, 128));
  mgr.install_block(set, mem::make_block(2, raw_meta(8, 64), std::byte{0}, 64));
  const BufferHandle op_held = mgr.allocate_payload(256);  // 操作持有(非块表)

  const mem::Accounting set_acc = mgr.set_accounting(set);
  CHECK(set_acc.payload_bytes == 128 + 64);            // 有效载荷 = Σ payload_len
  CHECK(set_acc.reserved_in_use == 128 + 64);          // 集合在用 = 已发布容量

  const mem::Accounting global = mgr.global_accounting(MemoryTier::kHost);
  // 在用(含操作持有)+ 空闲保留 = 物理分配总量(每份恰一次)。
  CHECK(global.reserved_in_use >= 128 + 64 + 256);
  const mem::HostUsage usage = mgr.host_usage();
  CHECK(usage.reserved_in_use == global.reserved_in_use);
  CHECK(usage.reserved_idle_retained == global.reserved_idle_retained);
  CHECK(usage.external_bytes == mgr.external_host_bytes());
  CHECK(usage.metadata_bytes == mgr.metadata_bytes());
  CHECK(usage.occupied_bytes() == usage.reserved_in_use + usage.reserved_idle_retained +
                                      usage.external_bytes + usage.metadata_bytes);

  // 替换:旧载荷(128B 容量类)释放入空闲,新载荷(32→64B 容量类)另配
  // —— 在用/空闲各自精确核对,每份物理分配只计一次。
  mgr.install_block(set, mem::make_block(1, raw_meta(4, 32), std::byte{0}, 32));
  const mem::Accounting after = mgr.global_accounting(MemoryTier::kHost);
  CHECK(after.reserved_in_use == 64 + 64 + 256);    // 新 b1 + b2 + 操作持有
  CHECK(after.reserved_idle_retained == 128);       // 旧 b1 载荷空闲保留

  mgr.release_payload(op_held);
  mgr.destroy_set(set);
  mgr.reclaim_idle();
  const mem::Accounting drained = mgr.global_accounting(MemoryTier::kHost);
  CHECK(drained.reserved_in_use == 0);
  CHECK(drained.reserved_idle_retained == 0);
}

TEST_CASE("reclaim idle releases only unleased buffers", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const BufferHandle a = mgr.allocate_payload(128);
  mgr.release_payload(a);
  const BufferHandle live = mgr.allocate_payload(128);  // 复用空闲 → 仍保留 1 份物理
  const mem::Accounting before = mgr.global_accounting(MemoryTier::kHost);
  CHECK(before.reserved_idle_retained == 0);
  CHECK(before.reserved_in_use == 128);

  const BufferHandle extra = mgr.allocate_payload(4096);
  mgr.release_payload(extra);  // 新容量 → 空闲保留 4096

  const std::uint64_t reclaimed = mgr.reclaim_idle();
  CHECK(reclaimed == 4096);
  const mem::Accounting after = mgr.global_accounting(MemoryTier::kHost);
  CHECK(after.reserved_idle_retained == 0);
  CHECK(after.reserved_in_use == 128);  // 在租缓冲不受影响
  CHECK(mgr.host_read(live, 128) != nullptr);

  mgr.release_payload(live);
  mgr.reclaim_idle();
}

// P1 regression: window admission credits idle slots at Raw block capacity
// while encode allocates by compressed payload length. Host best-fit must
// reuse the already-counted large idle slot for the smaller payload;
// exact-match allocation stacked a new slot on top of the retained idle
// capacity and the execution peak exceeded the admitted Host budget.
TEST_CASE("host allocation reuses larger idle slot for smaller payload", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.reclaim_idle();
  constexpr std::uint64_t kMiB = 1024 * 1024;
  const BufferHandle warm = mgr.allocate_payload(kMiB, MemoryTier::kHost);
  mgr.release_payload(warm);  // 1 MiB idle retained (already counted, non-fresh)

  const BufferHandle h = mgr.allocate_payload(128 * 1024, MemoryTier::kHost);
  CHECK(h.capacity == kMiB);  // large slot reused — no new physical slot
  const mem::Accounting during = mgr.global_accounting(MemoryTier::kHost);
  CHECK(during.reserved_in_use == kMiB);
  CHECK(during.reserved_idle_retained == 0);

  mgr.release_payload(h);
  mgr.reclaim_idle();
  CHECK(mgr.global_accounting(MemoryTier::kHost).reserved_idle_retained == 0);
}

TEST_CASE("compressed block is a move-only lease holder", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const mem::Accounting before = mgr.global_accounting(MemoryTier::kHost);

  cf::CompressedBlock block = mem::make_block(9, raw_meta(8, 64), std::byte{0xE}, 64);
  CHECK(mgr.global_accounting(MemoryTier::kHost).reserved_in_use ==
        before.reserved_in_use + 64);

  // 移动:租约转移,源置空。
  cf::CompressedBlock moved = std::move(block);
  CHECK(block.payload.null());
  CHECK(!moved.payload.null());
  CHECK(mem::block_payload_read(moved)[0] == std::byte{0xE});

  // moved-from 源析构不释放(租约已转移)。
  { cf::CompressedBlock sink = std::move(moved); }
  CHECK(mgr.global_accounting(MemoryTier::kHost).reserved_in_use ==
        before.reserved_in_use);

  mgr.reclaim_idle();
}

#if COMPQSIM_CONTRACT_CHECKS || COMPQSIM_PROFILING
TEST_CASE("host ledger transient peak retains maxima across sizes and phases", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  mgr.reset_host_transient_peak();
  const std::uint64_t at_reset = mgr.host_transient_peak();

  // First-segment maximum: a later smaller lease must not lower the peak.
  const BufferHandle big = mgr.allocate_payload(8192);
  const std::uint64_t big_peak = mgr.host_transient_peak();
  CHECK(big_peak >= at_reset + 8192);
  mgr.release_payload(big);
  const BufferHandle small = mgr.allocate_payload(64);
  CHECK(mgr.host_transient_peak() == big_peak);
  mgr.release_payload(small);

  // Last-segment maximum: a still larger later lease raises the peak.
  const BufferHandle bigger = mgr.allocate_payload(16384);
  const std::uint64_t bigger_peak = mgr.host_transient_peak();
  CHECK(bigger_peak > big_peak);
  CHECK(bigger_peak >= at_reset + 16384);

  // External host registrations are part of the ledger and sampled too.
  mgr.note_external_host_usage("test:transient-peak", 4096);
  CHECK(mgr.host_transient_peak() >= bigger_peak + 4096);
  mgr.note_external_host_usage("test:transient-peak", 0);
  mgr.release_payload(bigger);

  // Reset snapshots only the ledger total (in-use + external + metadata):
  // idle-retained pool capacity from the releases above is excluded.
  mgr.reset_host_transient_peak();
  const mem::HostUsage usage = mgr.host_usage();
  CHECK(mgr.host_transient_peak() ==
        usage.reserved_in_use + usage.external_bytes + usage.metadata_bytes);
  CHECK(usage.reserved_idle_retained >= 16384);
  mgr.reclaim_idle();
}
#endif

TEST_CASE("round capacity stays bounded and monotone", "[memory]") {
  CHECK(mem::MemoryManager::round_capacity(1) >= 1);
  CHECK(mem::MemoryManager::round_capacity(1) <= 64);           // 小分配粒度 64
  CHECK(mem::MemoryManager::round_capacity(64) == 64);
  CHECK(mem::MemoryManager::round_capacity(65) <= 128);
  CHECK(mem::MemoryManager::round_capacity(4096) == 4096);
  CHECK(mem::MemoryManager::round_capacity(4097) <= 8192);      // 大分配粒度 4096
  CHECK(mem::MemoryManager::round_capacity(100000) % 4096 == 0);
  CHECK_THROWS_AS(mem::MemoryManager::round_capacity(0), std::invalid_argument);
}

TEST_CASE("host and device ledger leases move without double registration", "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  const std::uint64_t host_base = mgr.external_host_bytes();
  {
    mem::HostLease lease("test:lease", 8192);
    CHECK(mgr.external_host_bytes() == host_base + 8192);
    mem::HostLease moved(std::move(lease));
    CHECK(mgr.external_host_bytes() == host_base + 8192);  // 移动不重复登记
    mem::HostLease assigned("test:lease-other", 0);
    assigned = std::move(moved);
    CHECK(mgr.external_host_bytes() == host_base + 8192);
  }
  CHECK(mgr.external_host_bytes() == host_base);  // 析构恰好清零一次

  // Nonzero target lease: move assignment releases the original registration
  // before taking over the source key, leaving exactly the source bytes.
  {
    mem::HostLease first("test:lease-first", 4096);
    mem::HostLease second("test:lease-second", 8192);
    CHECK(mgr.external_host_bytes() == host_base + 4096 + 8192);
    first = std::move(second);
    CHECK(mgr.external_host_bytes() == host_base + 8192);
  }
  CHECK(mgr.external_host_bytes() == host_base);
}

TEST_CASE("external device ledger handles multiple keys and repeated clears without underflow",
          "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  constexpr int kDev = 424242;  // isolated device id (no allocator required)
  const std::uint64_t base = mgr.device_occupied_bytes(kDev);
  mgr.note_external_device_usage(kDev, "key:a", 4096);
  mgr.note_external_device_usage(kDev, "key:b", 8192);
  CHECK(mgr.device_occupied_bytes(kDev) == base + 4096 + 8192);
  mgr.note_external_device_usage(kDev, "key:a", 6144);
  CHECK(mgr.device_occupied_bytes(kDev) == base + 6144 + 8192);
  mgr.note_external_device_usage(kDev, "key:a", 0);
  CHECK(mgr.device_occupied_bytes(kDev) == base + 8192);
  mgr.note_external_device_usage(kDev, "key:a", 0);  // idempotent clear
  CHECK(mgr.device_occupied_bytes(kDev) == base + 8192);
  mgr.note_external_device_usage(kDev, "key:b", 0);
  CHECK(mgr.device_occupied_bytes(kDev) == base);
  mgr.note_external_device_usage(kDev, "key:b", 0);
  CHECK(mgr.device_occupied_bytes(kDev) == base);
}

TEST_CASE("external device ledger allocation failures leave summary and detail consistent",
          "[memory]") {
  auto& mgr = mem::MemoryManager::instance();
  constexpr int kSummaryDev = 424243;  // isolated device ids (no allocator required)
  constexpr int kDetailDev = 424244;
  CHECK(mgr.device_occupied_bytes(kSummaryDev) == 0);
  CHECK(mgr.device_occupied_bytes(kDetailDev) == 0);

  // Fail the summary-map allocation on a fresh device.
  mgr.debug_fail_external_device_ledger_allocation_for_test(0);
  CHECK_THROWS_AS(mgr.note_external_device_usage(kSummaryDev, "key:sum", 4096),
                  std::bad_alloc);
  mgr.debug_fail_external_device_ledger_allocation_for_test(-1);
  CHECK(mgr.device_occupied_bytes(kSummaryDev) == 0);
  mgr.note_external_device_usage(kSummaryDev, "key:sum", 4096);
  CHECK(mgr.device_occupied_bytes(kSummaryDev) == 4096);
  mgr.note_external_device_usage(kSummaryDev, "key:sum", 0);
  CHECK(mgr.device_occupied_bytes(kSummaryDev) == 0);

  // Fail the detail-map allocation after the summary entry was created.
  mgr.debug_fail_external_device_ledger_allocation_for_test(1);
  CHECK_THROWS_AS(mgr.note_external_device_usage(kDetailDev, "key:detail", 4096),
                  std::bad_alloc);
  mgr.debug_fail_external_device_ledger_allocation_for_test(-1);
  CHECK(mgr.device_occupied_bytes(kDetailDev) == 0);
  mgr.note_external_device_usage(kDetailDev, "key:detail", 8192);
  CHECK(mgr.device_occupied_bytes(kDetailDev) == 8192);
  mgr.note_external_device_usage(kDetailDev, "key:detail", 0);
  CHECK(mgr.device_occupied_bytes(kDetailDev) == 0);
}

#if COMPQSIM_TESTS_HAS_MPI
namespace {
class SlabTeardownFaultPort final : public compqsim::communication::PayloadTransferPort {
 public:
  int close_calls = 0;
  int release_calls = 0;
  int alloc_calls = 0;
  bool fail_close = true;
  bool fail_release = true;

  const std::byte* block_payload_read(const compqsim::compression::CompressedBlock&) const override {
    return nullptr;
  }
  const std::byte* host_read(const compqsim::BufferHandle&, std::uint64_t) const override {
    return nullptr;
  }
  std::byte* host_write(const compqsim::BufferHandle&, std::uint64_t) override { return nullptr; }
  const void* device_read(const compqsim::BufferHandle&) const override { return nullptr; }
  void* device_write(const compqsim::BufferHandle&, std::uint64_t) override { return nullptr; }
  int device_id_of(const compqsim::BufferHandle&) const override { return -1; }
  void acquire_read_leases(const compqsim::BufferHandle*, std::size_t) override {}
  void release_read_leases(const compqsim::BufferHandle*, std::size_t) override {}
  std::uint64_t active_read_leases() const override { return 0; }
  compqsim::BufferHandle allocate_host_payload(std::uint64_t) override { return {}; }
  void release_payload_handle(const compqsim::BufferHandle&) override {}
  std::uint64_t host_occupied_bytes() const override { return 0; }
  compqsim::BufferHandle try_allocate_device_payload(std::uint64_t, int,
                                                     std::uint64_t) override {
    return {};
  }
  bool device_attached(int) const override { return true; }
  bool device_supports_ipc(int) const override { return true; }
  std::uint32_t device_physical_id_hash(int) const override { return 1; }
  bool device_can_access_peer_pci(int, std::uint32_t) const override { return true; }
  void sync_copy_stream(int) override {}
  void gather_d2h_batch(int, void*, const compqsim::GatherItem*, std::size_t,
                        const compqsim::ScratchBudget&) override {}
  void scatter_h2d_batch(int, const void*, const compqsim::ScatterItem*, std::size_t,
                         const compqsim::ScratchBudget&) override {}
  void scatter_d2d(int, const void*, const compqsim::ScatterItem*, std::size_t, bool,
                   const compqsim::ScratchBudget&) override {}
  bool try_gather_d2d(int, void*, const compqsim::GatherItem*, std::size_t,
                      const compqsim::ScratchBudget&) override {
    return true;
  }
  bool admit_ipc_scratch(int, const compqsim::ScratchBudget&, std::size_t) const override {
    return true;
  }
  void* try_allocate_ipc_slab(int, const compqsim::ScratchBudget&, const std::string&,
                              std::uint64_t needed, std::uint64_t, std::size_t,
                              std::uint64_t& cap_out,
                              compqsim::IpcMemHandle& handle_out) override {
    ++alloc_calls;
    cap_out = needed;
    handle_out.bytes[0] = static_cast<std::byte>(alloc_calls);
    return reinterpret_cast<void*>(std::uintptr_t{0x1000} * alloc_calls);
  }
  void release_ipc_slab(int, const std::string&, std::uint64_t, void*) override {
    ++release_calls;
    if (fail_release) throw std::runtime_error("injected slab release failure");
  }
  void* open_ipc_buffer(int, const compqsim::IpcMemHandle&) override {
    return reinterpret_cast<void*>(std::uintptr_t{0x2000} + close_calls);
  }
  void close_ipc_buffer(int, void*) override {
    ++close_calls;
    if (fail_close) throw std::runtime_error("injected close failure");
  }
  void note_external_host_usage(const std::string&, std::uint64_t) override {}
};
}  // namespace

TEST_CASE("IpcSlabManager teardown isolates per-map failures and is repeatable",
          "[memory][slab]") {
  SlabTeardownFaultPort port;
  compqsim::communication::IpcSlabManager slabs(port, 0);
  compqsim::IpcMemHandle handle{};
  (void)slabs.open_remote(1, handle, 1);
  (void)slabs.open_remote(2, handle, 1);
  compqsim::communication::IpcSlabManager::SlabView view;
  bool grew = false;
  REQUIRE(slabs.prepare_slab(1, 64, 0, {}, view, grew));
  REQUIRE(slabs.prepare_slab(1, 128, 0, {}, view, grew));  // grows: old slab retired
  slabs.teardown();
  // One close/release failure must not block later maps/slabs.
  CHECK(port.close_calls == 2);
  CHECK(port.release_calls == 2);
  // Repeated teardown is a no-op after containers were reset.
  slabs.teardown();
  CHECK(port.close_calls == 2);
  CHECK(port.release_calls == 2);
}
#endif  // COMPQSIM_TESTS_HAS_MPI
