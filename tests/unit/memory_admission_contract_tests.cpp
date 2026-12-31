// 设备层准入/缓存/OOM 恢复契约测试(CPU;FakeAllocator 注入,不触碰
// 真实设备)。反例输入沿自 2026-10-19 探索轮(R1 空间/R2 时间/R3 失败
// 语义),但断言的是修复后的唯一契约,不再做 F00/修复腿对照:
//   R1 空间:不兼容空闲不得当作可用容量;配额(用户预算/自动推导)恒不被
//           物理占用突破;兼容空闲复用零新物理。
//   R2 时间:free 缓存窗口内以池自身物理净增校正;外部登记变化整条失效
//           重采样;陈旧读数不得再放行超额申请。
//   R3 失败:物理 OOM 走恢复(刷新→回收→重判→最多一次重试);普通错误
//           原样上抛;计数恒等式仅约束正常返回路径。
// 隔离方式:单例 + 每用例挂载自持状态的 FakeAllocator(挂载即失效该设备
// free/total 缓存与保留水位);句柄 RAII 归还,REQUIRE 提前退出也不污染
// 后续用例;无全局状态 reset。
#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <deque>
#include <vector>

#include "compression/block_format.hpp"
#include "core/buffer_handle.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "memory_manager_test_access.hpp"
#include "runtime/memory_payload_port.hpp"

TEST_CASE("Pending payload and block records cannot wrap host usage", "[memory][contract]") {
  compqsim::memory::HostUsage usage;
  usage.reserved_in_use = 1;
  constexpr auto max = std::numeric_limits<std::uint64_t>::max();
  CHECK(usage.occupied_bytes(10, 20) == 31);
  CHECK(usage.occupied_bytes(max, 0) == max);
  CHECK(usage.occupied_bytes(10, max - 10) == max);
}

namespace mem = compqsim::memory;
using compqsim::BufferHandle;
using compqsim::MemoryTier;

namespace {

constexpr int kDev = 0;
constexpr std::uint64_t KIB = 1024;
constexpr std::uint64_t MIB = 1024 * 1024;
// 自动预算余量 = max(64MiB, total/20);total = 1280MiB 时恰为 64MiB,
// 使预算断言可用整 MiB 表达。
constexpr std::uint64_t kAutoTotal = 1280 * MIB;

// 可控分配器:自持全部状态(挂载进单例后由管理器持有,测试侧仅持观测
// 指针)。容量模型确定性演进;可注入第 N 次物理申请 OOM(DeviceOOMError)
// 或普通错误(runtime_error);维护活跃账本与采样计数供恒等式/缓存断言。
class FakeAllocator final : public mem::DeviceAllocator {
 public:
  std::uint64_t total_b = 0;
  std::uint64_t free_b = 0;
  std::uint64_t alloc_calls = 0;
  std::uint64_t dealloc_calls = 0;
  mutable std::uint64_t free_samples = 0;  // free_bytes() 被真实读取的次数
  long long oom_at = -1;           // 1-based;命中即抛 OOM(一次性)
  long long hard_fail_at = -1;     // 1-based;命中抛普通 runtime_error
  std::map<void*, std::uint64_t> live;  // 活跃物理账本

  void* allocate(std::uint64_t bytes) override {
    ++alloc_calls;
    if (hard_fail_at == static_cast<long long>(alloc_calls)) {
      throw std::runtime_error("fake: injected hard device error");
    }
    if (oom_at == static_cast<long long>(alloc_calls) || bytes > free_b) {
      throw mem::DeviceOOMError("fake: device OOM at call " +
                                std::to_string(alloc_calls));
    }
    free_b -= bytes;
    void* p = const_cast<void*>(reinterpret_cast<const void*>(
        0x10000000ull + alloc_calls * 0x1000000ull));
    live[p] = bytes;
    return p;
  }

  bool fail_dealloc = false;
  void* fail_ptr = nullptr;
  std::uint64_t failed_dealloc_calls = 0;
  bool deallocate(void* p) override {
    if (p == nullptr) {
      return true;
    }
    if (fail_dealloc || p == fail_ptr) {
      ++failed_dealloc_calls;
      return false;
    }
    ++dealloc_calls;
    const auto it = live.find(p);
    if (it != live.end()) {
      free_b += it->second;
      live.erase(it);
    }
    return true;
  }

  std::uint64_t free_bytes() const override {
    ++free_samples;
    return free_b;
  }
  std::uint64_t total_bytes() const override { return total_b; }
  std::uint64_t scratch_b = 0;  // 会话级工作区容量(测试可控注入)
  std::uint64_t scratch_bytes() const override { return scratch_b; }
  std::uint64_t pinned_b = 0;  // 工作区 pinned 宿主镜像容量(测试可控注入)
  std::uint64_t pinned_host_bytes() const override { return pinned_b; }
  mem::ScratchPeak meta_peak_b{};  // 测试可控注入的 meta 扩容峰值
  mem::ScratchPeak meta_scratch_peak(std::size_t) const override { return meta_peak_b; }
  bool fail_d2h = false;  // demote 拷贝故障注入
  void copy_d2h(const void*, void*, std::uint64_t) override {
    if (fail_d2h) throw std::runtime_error("fake: injected d2h failure");
  }
  void copy_h2d(const void*, void*, std::uint64_t) override {}

  std::uint64_t live_bytes() const {
    std::uint64_t sum = 0;
    for (const auto& [p, b] : live) {
      static_cast<void>(p);
      sum += b;
    }
    return sum;
  }

  FakeAllocator() = default;
  FakeAllocator(const FakeAllocator&) = delete;
  FakeAllocator& operator=(const FakeAllocator&) = delete;
};

// 句柄 RAII 守卫:作用域结束(含 REQUIRE 抛出提前退出)自动归还租约。
struct HandleGuard {
  mem::MemoryManager& mgr;
  BufferHandle handle;

  explicit HandleGuard(mem::MemoryManager& m) : mgr(m), handle() {}
  HandleGuard(mem::MemoryManager& m, BufferHandle h) : mgr(m), handle(h) {}
  ~HandleGuard() {
    if (!handle.null()) {
      mgr.release_payload(handle);
    }
  }
  HandleGuard(const HandleGuard&) = delete;
  HandleGuard& operator=(const HandleGuard&) = delete;
  void reset(BufferHandle h) {
    if (!handle.null()) {
      mgr.release_payload(handle);
    }
    handle = h;
  }
};

struct Fixture {
  mem::MemoryManager& mgr = mem::MemoryManager::instance();
  FakeAllocator* fake = nullptr;  // 观测指针;所有权在管理器(挂载后)

  explicit Fixture(std::uint64_t total = 8 * MIB) {
    // 前置:上一用例必须已清理设备层(无在租/无空闲保留)。
    REQUIRE(mgr.global_accounting(MemoryTier::kDevice).reserved_in_use == 0);
    REQUIRE(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained == 0);
    auto owned = std::make_unique<FakeAllocator>();
    owned->total_b = total;
    owned->free_b = total;
    fake = owned.get();
    mgr.attach_device_allocator(kDev, std::move(owned));  // 挂载即失效缓存/水位
  }

  ~Fixture() {
    mgr.reclaim_idle(true);
    check_identity();
    REQUIRE(mgr.global_accounting(MemoryTier::kDevice).reserved_idle_retained == 0);
    REQUIRE(fake->live_bytes() == 0);
  }

  // 资源恒等式:管理器占用口径(含外部登记) == 分配器活跃账本。
  void check_identity(std::uint64_t external_bytes = 0) {
    REQUIRE(mgr.device_occupied_bytes(kDev) == fake->live_bytes() + external_bytes);
  }
};

std::uint64_t device_idle_now() {
  return mem::MemoryManager::instance()
      .global_accounting(MemoryTier::kDevice)
      .reserved_idle_retained;
}

}  // namespace

// ---- R1:空间可满足性与配额 ----

TEST_CASE("R1a incompatible idle must not count as quota; reclaim first, stay within budget",
          "[memory][contract]") {
  Fixture fx;  // 8 MiB fake
  // 建立不兼容空闲:3 MiB 槽空闲,随后 1 MiB 请求(best-fit 上界 2 MiB,
  // 3 MiB 槽不可借用)。2 MiB 用户预算。缺陷形态(空闲总量抵扣)会原样
  // 放行:占用 3M + 新物理 1M = 4M > 2M,物理突破配额。
  HandleGuard warm(fx.mgr, fx.mgr.allocate_payload(3 * MIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});  // 归还 → 空闲保留 3 MiB
  REQUIRE(device_idle_now() == 3 * MIB);

  const BufferHandle h = fx.mgr.try_allocate_device(1 * MIB, kDev, 2);  // 2 MiB
  REQUIRE(!h.null());
  REQUIRE(h.tier == MemoryTier::kDevice);
  HandleGuard payload(fx.mgr, h);
  // 准入失败 → 回收 3M 空闲 → 重判通过 → 新物理 1M:配额恒被尊重。
  CHECK(fx.fake->live_bytes() == 1 * MIB);
  CHECK(fx.fake->dealloc_calls == 1);
  CHECK(device_idle_now() == 0);
  CHECK(fx.mgr.device_occupied_bytes(kDev) <= 2 * MIB);
}

TEST_CASE("R1b compatible idle serves demand without new physical bytes",
          "[memory][contract]") {
  Fixture fx;
  HandleGuard warm(fx.mgr, fx.mgr.allocate_payload(512 * KIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});
  const std::uint64_t allocs_before = fx.fake->alloc_calls;
  const std::uint64_t reuse_before = fx.mgr.device_meters(kDev).device_reuse_hits;

  const BufferHandle h = fx.mgr.try_allocate_device(512 * KIB, kDev, 1);
  REQUIRE(!h.null());
  HandleGuard payload(fx.mgr, h);
  CHECK(fx.fake->alloc_calls == allocs_before);  // 零新物理
  CHECK(fx.mgr.device_meters(kDev).device_reuse_hits == reuse_before + 1);
  CHECK(h.capacity == 512 * KIB);
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 512 * KIB);
}

TEST_CASE("R1c slot selection is device-isolated", "[memory][contract]") {
  mem::MemoryManager& mgr = mem::MemoryManager::instance();
  auto second = std::make_unique<FakeAllocator>();
  second->total_b = 8 * MIB;
  second->free_b = 8 * MIB;
  FakeAllocator* fake1 = second.get();
  mgr.attach_device_allocator(1, std::move(second));
  Fixture fx;  // 设备 0 换新 fake(在设备 1 之后挂载,互不影响)

  HandleGuard on_dev1(mgr, mgr.allocate_payload(512 * KIB, MemoryTier::kDevice, 1));
  on_dev1.reset(BufferHandle{});  // 设备 1 空闲 512K
  // 设备 0 的请求:不得借用设备 1 的空闲槽,也不得把设备 1 的空闲当
  // 本设备可用容量。
  const mem::DeviceMeters m0 = mgr.device_meters(0);
  const BufferHandle h = mgr.try_allocate_device(512 * KIB, 0, 1);
  REQUIRE(!h.null());
  HandleGuard payload(mgr, h);
  CHECK(h.capacity == 512 * KIB);
  CHECK(mgr.device_meters(0).device_pool_allocs == m0.device_pool_allocs + 1);
  CHECK(mgr.device_meters(0).device_reuse_hits == m0.device_reuse_hits);
  CHECK(mgr.device_occupied_bytes(0) == 512 * KIB);
  // 清理设备 1 的空闲(reclaim_idle 覆盖全部设备)。
  mgr.reclaim_idle(true);
  CHECK(fake1->live_bytes() == 0);
}

TEST_CASE("workspace reclamation preserves live, reusable and peer-device slots",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);
  auto other = std::make_unique<FakeAllocator>();
  other->total_b = other->free_b = 8 * MIB;
  fx.mgr.attach_device_allocator(1, std::move(other));
  HandleGuard live(fx.mgr,fx.mgr.allocate_payload(MIB,MemoryTier::kDevice,kDev));
  const auto* ptr = fx.mgr.device_read(live.handle);
  {
    HandleGuard peer(fx.mgr,fx.mgr.allocate_payload(4*MIB,MemoryTier::kDevice,1));
    HandleGuard large(fx.mgr,fx.mgr.allocate_payload(2*MIB,MemoryTier::kDevice,kDev));
    HandleGuard small(fx.mgr,fx.mgr.allocate_payload(MIB,MemoryTier::kDevice,kDev));
  }
  (void)fx.mgr.device_budget_bytes(kDev,0);
  const auto samples = fx.fake->free_samples;
  CHECK(fx.mgr.reclaim_device_idle(kDev,0) == 0);
  CHECK(fx.mgr.reclaim_device_idle(kDev,MIB+1) == 2*MIB);
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 2*MIB);
  CHECK(fx.mgr.device_occupied_bytes(1) == 4*MIB);
  CHECK(fx.mgr.device_read(live.handle) == ptr);
  (void)fx.mgr.device_budget_bytes(kDev,0);
  CHECK(fx.fake->free_samples == samples);
  CHECK(fx.mgr.reclaim_device_idle(kDev,3*MIB) == MIB);
  CHECK(fx.mgr.device_occupied_bytes(kDev) == MIB);
  fx.check_identity();
}

TEST_CASE("stage watermark reclaims only above the high watermark", "[memory][contract]") {
  Fixture fx(kAutoTotal);
  HandleGuard live(fx.mgr, fx.mgr.allocate_payload(64 * MIB, MemoryTier::kDevice, kDev));
  const auto* live_ptr = fx.mgr.device_read(live.handle);
  {
    HandleGuard idle80(fx.mgr, fx.mgr.allocate_payload(80 * MIB, MemoryTier::kDevice, kDev));
    HandleGuard idle16(fx.mgr, fx.mgr.allocate_payload(16 * MIB, MemoryTier::kDevice, kDev));
  }
  const auto before = fx.mgr.global_accounting(MemoryTier::kDevice);
  CHECK(before.idle_reclaimable_bytes == 96 * MIB);
  CHECK(before.idle_reusable_only_bytes == 0);
  const std::uint64_t returned_before = fx.mgr.returned_bytes(MemoryTier::kDevice);
  CHECK(fx.mgr.reclaim_device_after_stage(kDev) == 80 * MIB);
  const auto after = fx.mgr.global_accounting(MemoryTier::kDevice);
  CHECK(after.idle_reclaimable_bytes == 16 * MIB);
  CHECK(after.reserved_in_use == 64 * MIB);
  CHECK(fx.mgr.returned_bytes(MemoryTier::kDevice) == returned_before + 80 * MIB);
  CHECK(fx.mgr.device_read(live.handle) == live_ptr);
  CHECK(fx.mgr.reclaim_device_after_stage(kDev) == 0);
  fx.check_identity();
}

TEST_CASE("failed device free is not counted as returned capacity", "[memory][contract]") {
  Fixture fx;
  {
    HandleGuard payload(fx.mgr, fx.mgr.allocate_payload(MIB, MemoryTier::kDevice, kDev));
  }
  const std::uint64_t returned_before = fx.mgr.returned_bytes(MemoryTier::kDevice);
  fx.fake->fail_dealloc = true;
  CHECK(fx.mgr.reclaim_device_idle(kDev, MIB) == 0);
  CHECK(fx.mgr.returned_bytes(MemoryTier::kDevice) == returned_before);
  CHECK(device_idle_now() == MIB);
  CHECK(fx.mgr.reclaimable_bytes(kDev) == 0);
  CHECK(fx.mgr.global_accounting(MemoryTier::kDevice).idle_free_failed_bytes == MIB);
  CHECK(fx.mgr.device_admissible_blocks(kDev, 2, 2 * MIB, 1) == 0);
  CHECK(fx.fake->live_bytes() == MIB);
  fx.fake->fail_dealloc = false;
  CHECK(fx.mgr.reclaim_device_idle(kDev, MIB) == MIB);
  CHECK(fx.mgr.returned_bytes(MemoryTier::kDevice) == returned_before + MIB);
  CHECK(device_idle_now() == 0);
  fx.check_identity();
}

TEST_CASE("failed page free is quarantined from reuse and accounting", "[memory][contract]") {
  Fixture fx(kAutoTotal);
  {
    HandleGuard page(fx.mgr, fx.mgr.try_allocate_device(512 * KIB, kDev, 256, 4));
    REQUIRE_FALSE(page.handle.null());
    CHECK(page.handle.capacity == 512 * KIB);
  }
  fx.fake->fail_dealloc = true;
  CHECK(fx.mgr.reclaim_device_idle(kDev) == 0);
  fx.fake->fail_dealloc = false;
  const auto failed = fx.mgr.global_accounting(MemoryTier::kDevice);
  CHECK(failed.idle_free_failed_bytes == 2 * MIB);
  CHECK(failed.idle_reclaimable_bytes == 0);
  CHECK(fx.mgr.reclaimable_bytes(kDev) == 0);

  // Re-requesting the same size must not borrow the failed page (which
  // would make its siblings both pinned and free-failed); a fresh physical
  // allocation is used instead and every classification stays disjoint.
  HandleGuard again(fx.mgr, fx.mgr.try_allocate_device(512 * KIB, kDev, 256, 4));
  REQUIRE_FALSE(again.handle.null());
  const auto after = fx.mgr.global_accounting(MemoryTier::kDevice);
  CHECK(after.reserved_in_use == 512 * KIB);
  CHECK(after.idle_free_failed_bytes == 2 * MIB);
  CHECK(after.idle_reusable_only_bytes == 1536 * KIB);
  CHECK(after.idle_reclaimable_bytes == 0);
  CHECK(after.reserved_in_use + after.retiring_bytes + after.idle_reclaimable_bytes +
            after.idle_reusable_only_bytes + after.idle_free_failed_bytes ==
        fx.mgr.device_occupied_bytes(kDev));
  fx.check_identity();
}

TEST_CASE("mixed failed and normal slots reclaim the normal slot first",
          "[memory][contract]") {
  Fixture fx;
  void* failing_ptr = nullptr;
  {
    HandleGuard large(fx.mgr, fx.mgr.allocate_payload(2 * MIB, MemoryTier::kDevice, kDev));
    failing_ptr = const_cast<void*>(fx.mgr.device_read(large.handle));
    HandleGuard small(fx.mgr, fx.mgr.allocate_payload(MIB, MemoryTier::kDevice, kDev));
  }
  fx.fake->fail_ptr = failing_ptr;
  // Largest-first execution tries the 2 MiB slot once, fails and quarantines
  // it (without immediately retrying in the same call), then continues to
  // the 1 MiB slot instead of stopping at the target.
  CHECK(fx.mgr.reclaim_device_idle(kDev, 2 * MIB) == MIB);
  CHECK(fx.fake->failed_dealloc_calls == 1);
  CHECK(fx.mgr.reclaimable_bytes(kDev) == 0);
  CHECK(fx.mgr.global_accounting(MemoryTier::kDevice).idle_free_failed_bytes == 2 * MIB);
  CHECK(fx.mgr.device_admissible_blocks(kDev, 6, 4 * MIB, 1) == 1);
  HandleGuard got(fx.mgr, fx.mgr.try_allocate_device(4 * MIB, kDev, 6));
  REQUIRE_FALSE(got.handle.null());
  CHECK(fx.mgr.reclaimable_bytes(kDev) == 0);
  fx.fake->fail_ptr = nullptr;
  fx.check_identity();
}

TEST_CASE("Packet admission releases just the missing capacity", "[memory][contract]") {
  // Both budgets leave 4 MiB usable, including two cached 1 MiB slots.
  for (unsigned budget : {0u, 4u}) {
    Fixture fx(68 * MIB);
    {
      HandleGuard first(fx.mgr, fx.mgr.allocate_payload(MIB, MemoryTier::kDevice, kDev));
      HandleGuard second(fx.mgr, fx.mgr.allocate_payload(MIB, MemoryTier::kDevice, kDev));
    }
    REQUIRE(device_idle_now() == 2 * MIB);
    HandleGuard large(fx.mgr, fx.mgr.try_allocate_device(3 * MIB, kDev, budget));
    REQUIRE_FALSE(large.handle.null());
    CHECK(fx.fake->dealloc_calls == 1);
    CHECK(device_idle_now() == MIB);
    if (budget) {
      CHECK(fx.mgr.try_allocate_device(2 * MIB, kDev, budget).null());
      CHECK(device_idle_now() == MIB);
    }
    HandleGuard reuse(fx.mgr, fx.mgr.try_allocate_device(MIB, kDev, budget));
    REQUIRE_FALSE(reuse.handle.null());
    CHECK(fx.fake->alloc_calls == 3);
    fx.check_identity();
  }
}

TEST_CASE("R1d external registration counts toward quota", "[memory][contract]") {
  Fixture fx;
  fx.mgr.note_external_device_usage(kDev, "ext", 512 * KIB);
  // 占用 512K(外部) + 需新 768K = 1280K > 1 MiB 预算,且无空闲可回收 →
  // 拒绝:空句柄降级 Host,设备零物理。
  const BufferHandle h = fx.mgr.try_allocate_device(768 * KIB, kDev, 1);
  REQUIRE(h.null());
  CHECK(fx.fake->alloc_calls == 0);
  CHECK(fx.fake->live_bytes() == 0);
  // Host 后备无条件可用。
  const BufferHandle host = fx.mgr.allocate_payload(768 * KIB);
  HandleGuard host_guard(fx.mgr, host);
  CHECK(!host.null());
  fx.check_identity(512 * KIB);
  fx.mgr.note_external_device_usage(kDev, "ext", 0);  // 清登记,恢复恒等式
}

TEST_CASE("R1e admission prices demand at rounded capacity", "[memory][contract]") {
  // device_admits 是公共判定,外部可传未取整长度:需求 4097B 按池口径
  // 取整到 8 KiB。按原始长度计价会放行(占用+4097 ≤ 预算),随后物理
  // 申请 8 KiB 突破配额;取整计价则恰好拒绝。4000B → 4032B 对照放行。
  Fixture fx;
  const std::uint64_t budget = 1 * MIB;
  const std::uint64_t occupied = budget - 5000;  // 外部登记构成全部占用
  fx.mgr.note_external_device_usage(kDev, "ext", occupied);
  CHECK(fx.mgr.device_admits(kDev, 1, 4097) == false);
  CHECK(fx.mgr.device_admits(kDev, 1, 4000) == true);
  fx.mgr.note_external_device_usage(kDev, "ext", 0);  // 清登记,恢复恒等式
}

// ---- R2:free 缓存的时间口径 ----

TEST_CASE("R2a within-window pool growth corrects cached free (delta)", "[memory][contract]") {
  Fixture fx(kAutoTotal);  // 余量恒 64 MiB,预算可用整 MiB 表达
  (void)fx.mgr.device_budget_bytes(kDev, 0);  // 采样 #1:1280 MiB
  REQUIRE(fx.fake->free_samples == 1);

  HandleGuard held(fx.mgr, fx.mgr.allocate_payload(256 * MIB, MemoryTier::kDevice, kDev));
  CHECK(fx.fake->free_b == 1024 * MIB);  // 真实 free 已下降;缓存读数陈旧

  // 窗口内不重采样,校正后:预算 = 256M(占用) + (1280M − 256M − 64M) = 1216M。
  // 1 GiB 需求(无兼容空闲):256M + 1024M = 1280M > 1216M → 拒绝。
  // (缺陷形态:无校正时预算 1472M,会放行并物理突破安全余量。)
  CHECK_FALSE(fx.mgr.device_admits(kDev, 0, 1024 * MIB));
  CHECK(fx.fake->free_samples == 1);  // 校正来自 delta,非重采样
  // 900 MiB 需求仍在校正后额度内:256M + 900M = 1156M ≤ 1216M。
  CHECK(fx.mgr.device_admits(kDev, 0, 900 * MIB));
}

TEST_CASE("R2b stale free must not admit: end-to-end spill to host", "[memory][contract]") {
  Fixture fx(kAutoTotal);
  HandleGuard held(fx.mgr, fx.mgr.allocate_payload(256 * MIB, MemoryTier::kDevice, kDev));
  const mem::DeviceMeters before = fx.mgr.device_meters(kDev);

  const BufferHandle h = fx.mgr.try_allocate_device(1024 * MIB, kDev, 0);
  REQUIRE(h.null());  // 自动预算(采样+校正后 1216M)拒绝 1280M 总需求
  const mem::DeviceMeters after = fx.mgr.device_meters(kDev);
  CHECK(after.device_spills == before.device_spills + 1);
  CHECK(fx.fake->live_bytes() == 256 * MIB);  // 未发生任何超额物理申请
  CHECK(fx.fake->alloc_calls == 1);
}

TEST_CASE("R2c external growth within window invalidates cache and re-admits by fresh headroom",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);
  fx.fake->free_samples = 0;
  (void)fx.mgr.device_budget_bytes(kDev, 0);  // 采样 #1
  REQUIRE(fx.fake->free_samples == 1);

  // 外部资源真实增长 512M(先占物理,再登记):登记值变化 → 缓存整条失效。
  fx.fake->free_b -= 512 * MIB;
  fx.mgr.note_external_device_usage(kDev, "probe", 512 * MIB);
  // 刷新后可新增额度 = 可用空闲(768M − 余量 64M)= 704M:容纳 iff 需求 ≤ 704M。
  CHECK(fx.mgr.device_admits(kDev, 0, 700 * MIB));
  CHECK_FALSE(fx.mgr.device_admits(kDev, 0, 900 * MIB));
  CHECK_FALSE(fx.mgr.device_admits(kDev, 0, 1228 * MIB));
  CHECK(fx.fake->free_samples == 2);  // 失效 → 强制重采样

  // 登记清零(资源析构)同样失效重采样;恒等式恢复无外部口径。
  fx.fake->free_b += 512 * MIB;
  fx.mgr.note_external_device_usage(kDev, "probe", 0);
  (void)fx.mgr.device_budget_bytes(kDev, 0);
  CHECK(fx.fake->free_samples == 3);
}

TEST_CASE("R2d unchanged external registration does not disturb the cache", "[memory][contract]") {
  Fixture fx(kAutoTotal);
  fx.mgr.note_external_device_usage(kDev, "ext", 256 * MIB);
  fx.fake->free_samples = 0;
  (void)fx.mgr.device_budget_bytes(kDev, 0);
  REQUIRE(fx.fake->free_samples == 1);
  fx.mgr.note_external_device_usage(kDev, "ext", 256 * MIB);  // 同值覆盖
  (void)fx.mgr.device_budget_bytes(kDev, 0);
  CHECK(fx.fake->free_samples == 1);  // 窗口内复用,未失效
  fx.mgr.note_external_device_usage(kDev, "ext", 0);
}

TEST_CASE("R2e free cache expires after the 1s window and resamples", "[memory][contract]") {
  Fixture fx(kAutoTotal);
  // 注入可控时钟:TTL 到期由假时钟推进触发,不再真实 sleep。
  std::chrono::steady_clock::time_point fake_now = std::chrono::steady_clock::now();
  struct ClockRestoreGuard {
    mem::MemoryManager& manager;
    ~ClockRestoreGuard() {
      compqsim::memory::MemoryManagerTestAccess::install_clock(manager, [] { return std::chrono::steady_clock::now(); });
    }
  } clock_guard{fx.mgr};
  compqsim::memory::MemoryManagerTestAccess::install_clock(fx.mgr, [&fake_now] { return fake_now; });
  (void)fx.mgr.device_budget_bytes(kDev, 0);
  const std::uint64_t samples = fx.fake->free_samples;
  REQUIRE(samples == 1);
  fake_now += std::chrono::milliseconds(1100);
  (void)fx.mgr.device_budget_bytes(kDev, 0);
  CHECK(fx.fake->free_samples == samples + 1);
  fx.mgr.note_external_device_usage(kDev, "ext", 0);
}

// ---- R3:OOM 恢复的失败语义 ----

TEST_CASE("R3a OOM with reclaimable idle: refresh, reclaim, retry once, succeed",
          "[memory][contract]") {
  Fixture fx;
  HandleGuard warm(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});  // 空闲 1 MiB
  fx.fake->oom_at = 2;         // 第 2 次物理申请(即本次新槽)抛 OOM

  const mem::DeviceMeters before = fx.mgr.device_meters(kDev);
  const BufferHandle h = fx.mgr.try_allocate_device(2 * MIB, kDev, 8);
  REQUIRE(!h.null());
  HandleGuard payload(fx.mgr, h);

  const mem::DeviceMeters after = fx.mgr.device_meters(kDev);
  CHECK(after.oom_events == before.oom_events + 1);
  CHECK(after.oom_recovered == before.oom_recovered + 1);
  CHECK(after.oom_spilled == before.oom_spilled);
  // 恒等式以差值表达(进程累计值可能含此前用例留下的异常逃出"开口")。
  CHECK(after.oom_events - before.oom_events ==
        (after.oom_recovered - before.oom_recovered) +
        (after.oom_spilled - before.oom_spilled));  // 正常返回路径闭合
  CHECK(fx.fake->live_bytes() == 2 * MIB);  // 空闲 1M 已回收,新槽 2M 为唯一物理
  CHECK(device_idle_now() == 0);
  CHECK(fx.fake->dealloc_calls == 1);
}

TEST_CASE("R3b retry still OOM: spill to host, counters closed", "[memory][contract]") {
  Fixture fx;
  HandleGuard warm(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});   // 空闲 1 MiB(未物理释放)
  fx.fake->free_b = 512 * KIB;  // 外部耗尽:回收 1M 后仍 < 2M 需求

  const mem::DeviceMeters before = fx.mgr.device_meters(kDev);
  const BufferHandle h = fx.mgr.try_allocate_device(2 * MIB, kDev, 8);
  REQUIRE(h.null());
  const mem::DeviceMeters after = fx.mgr.device_meters(kDev);
  CHECK(after.oom_events == before.oom_events + 1);
  CHECK(after.oom_recovered == before.oom_recovered);
  CHECK(after.oom_spilled == before.oom_spilled + 1);
  CHECK(after.device_spills == before.device_spills + 1);
  // 恒等式以差值表达(进程累计值可能含此前用例留下的异常逃出"开口")。
  CHECK(after.oom_events - before.oom_events ==
        (after.oom_recovered - before.oom_recovered) +
        (after.oom_spilled - before.oom_spilled));
  CHECK(fx.fake->alloc_calls == 3);  // 1(预热) + 2(OOM 与重试各一次)
  CHECK(fx.fake->live_bytes() == 0);
  CHECK(device_idle_now() == 0);
}

TEST_CASE("R3c ordinary device error propagates, no recovery entered", "[memory][contract]") {
  Fixture fx;
  fx.fake->hard_fail_at = 1;
  const mem::DeviceMeters before = fx.mgr.device_meters(kDev);
  bool oom_seen = false;
  bool runtime_seen = false;
  try {
    (void)fx.mgr.try_allocate_device(1 * MIB, kDev, 8);
  } catch (const mem::DeviceOOMError&) {
    oom_seen = true;
  } catch (const std::runtime_error&) {
    runtime_seen = true;
  }
  CHECK_FALSE(oom_seen);
  CHECK(runtime_seen);
  const mem::DeviceMeters after = fx.mgr.device_meters(kDev);
  CHECK(after.oom_events == before.oom_events);  // 未进入恢复流程
  CHECK(after.device_spills == before.device_spills);
  CHECK(fx.fake->live_bytes() == 0);
}

TEST_CASE("R3d ordinary error during OOM retry propagates; identity intact, counters open",
          "[memory][contract]") {
  Fixture fx;
  HandleGuard warm(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});
  fx.fake->oom_at = 2;        // 首次新槽 OOM
  fx.fake->hard_fail_at = 3;  // 重试时普通错误

  const mem::DeviceMeters before = fx.mgr.device_meters(kDev);
  bool runtime_seen = false;
  try {
    (void)fx.mgr.try_allocate_device(2 * MIB, kDev, 8);
  } catch (const std::runtime_error&) {
    runtime_seen = true;
  }
  CHECK(runtime_seen);
  // 异常逃出路径:只断言传播与资源安全,不要求计数闭合
  //(events=1, recovered=0, spilled=0 为合法状态)。
  const mem::DeviceMeters after = fx.mgr.device_meters(kDev);
  CHECK(after.oom_events == before.oom_events + 1);
  CHECK(after.oom_recovered == before.oom_recovered);
  CHECK(after.oom_spilled == before.oom_spilled);
  CHECK(fx.fake->live_bytes() == 0);  // 空闲已回收,失败槽不留物理
  CHECK(device_idle_now() == 0);
}

TEST_CASE("R3e external growth: refreshed state has no safe headroom, spill without retry",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);
  (void)fx.mgr.device_budget_bytes(kDev, 0);  // 采样 #1:1280 MiB
  REQUIRE(fx.fake->free_samples == 1);
  HandleGuard held(fx.mgr, fx.mgr.allocate_payload(256 * MIB, MemoryTier::kDevice, kDev));
  // 外部消费者真实吃掉 900M,但尚未登记(登记前的窗口即陈旧窗口):
  // 校正后缓存 free = 1280M − 256M(池内增量)= 1024M,而真实仅 124M。
  fx.fake->free_b = kAutoTotal - 256 * MIB - 900 * MIB;

  const mem::DeviceMeters before = fx.mgr.device_meters(kDev);
  const BufferHandle h = fx.mgr.try_allocate_device(512 * MIB, kDev, 0);
  // 准入(陈旧口径 1216M ≥ 768M)放行 → 物理申请因真实 free 124M 而 OOM
  // → 恢复:失效缓存 → 重采样 124M → 重判可用仅 60M,容不下 512M → 降级。
  REQUIRE(h.null());
  const mem::DeviceMeters after = fx.mgr.device_meters(kDev);
  CHECK(after.oom_events == before.oom_events + 1);
  CHECK(after.oom_spilled == before.oom_spilled + 1);
  CHECK(after.oom_recovered == before.oom_recovered);
  // 恒等式以差值表达(进程累计值可能含此前用例留下的异常逃出"开口")。
  CHECK(after.oom_events - before.oom_events ==
        (after.oom_recovered - before.oom_recovered) +
        (after.oom_spilled - before.oom_spilled));
  // 重判失败 → 不重试:物理申请 = 预热 256M + 失败 512M,无第三次。
  CHECK(fx.fake->alloc_calls == 2);
  CHECK(fx.fake->live_bytes() == 256 * MIB);
  CHECK(fx.fake->free_samples == 2);  // 恢复中的重判确实重采样了
}

// ---- 计量 ----

TEST_CASE("M1 meters: pool allocs, reuse hits, retained watermark follow pool lifecycle",
          "[memory][contract]") {
  Fixture fx;
  {
    HandleGuard a(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
    HandleGuard b(fx.mgr, fx.mgr.allocate_payload(512 * KIB, MemoryTier::kDevice, kDev));
    CHECK(fx.mgr.device_meters(kDev).device_retained_now_bytes == 1536 * KIB);
    CHECK(fx.mgr.device_meters(kDev).device_retained_peak_bytes == 1536 * KIB);
  }  // 归还 → 空闲 1.5M(保留不降,峰值水位保持)
  CHECK(fx.mgr.device_meters(kDev).device_retained_now_bytes == 1536 * KIB);
  CHECK(fx.mgr.device_meters(kDev).device_retained_peak_bytes == 1536 * KIB);

  const mem::DeviceMeters before = fx.mgr.device_meters(kDev);
  HandleGuard reuse(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
  // 200K 请求:剩余空闲 512K 槽 > 2×200K 上界,不可借用 → 真新物理。
  HandleGuard fresh(fx.mgr, fx.mgr.allocate_payload(200 * KIB, MemoryTier::kDevice, kDev));
  const mem::DeviceMeters after = fx.mgr.device_meters(kDev);
  CHECK(after.device_pool_allocs == before.device_pool_allocs + 1);  // 仅 200K 新物理
  CHECK(after.device_reuse_hits == before.device_reuse_hits + 1);    // 1M 槽复用
  // Host 层复用不计入设备计量。
  HandleGuard host(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kHost));
  CHECK(fx.mgr.device_meters(kDev).device_reuse_hits == after.device_reuse_hits);
  CHECK(fx.mgr.device_meters(kDev).device_retained_now_bytes ==
        1 * MIB + 512 * KIB + 200 * KIB);
}

TEST_CASE("M2 re-attaching an allocator resets cache and watermark for that device",
          "[memory][contract]") {
  {
    Fixture fx;
    HandleGuard a(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
    REQUIRE(fx.mgr.device_meters(kDev).device_retained_peak_bytes == 1 * MIB);
  }
  Fixture fresh_fx;  // 同设备重新挂载新 fake:水位/缓存归零重来
  CHECK(fresh_fx.mgr.device_meters(kDev).device_retained_peak_bytes == 0);
  CHECK(fresh_fx.fake->free_samples == 0);
}

// ---- B:受限 best-fit(≤2×)选槽契约 ----

TEST_CASE("B1 exact-2x slot is borrowable; accounting by actual slot capacity",
          "[memory][contract][bestfit]") {
  Fixture fx(16 * MIB);
  HandleGuard warm(fx.mgr, fx.mgr.allocate_payload(2 * MIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});  // 空闲 2 MiB 槽
  const std::uint64_t allocs = fx.fake->alloc_calls;
  const std::uint64_t reuse = fx.mgr.device_meters(kDev).device_reuse_hits;

  const BufferHandle h = fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev);
  REQUIRE(!h.null());
  HandleGuard payload(fx.mgr, h);
  CHECK(h.capacity == 2 * MIB);  // 句柄容量 = 实际槽容量(有效载荷 ≤ 容量)
  CHECK(fx.fake->alloc_calls == allocs);                    // 零新物理(借用)
  CHECK(fx.mgr.device_meters(kDev).device_reuse_hits == reuse + 1);
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 2 * MIB);     // 核算按实际槽容量
  payload.reset(BufferHandle{});
  CHECK(device_idle_now() == 2 * MIB);  // 归还按槽容量回到空闲表
}

TEST_CASE("B2 beyond-2x slot is not borrowed; fresh physical instead", "[memory][contract][bestfit]") {
  Fixture fx(16 * MIB);
  HandleGuard warm(fx.mgr,
                   fx.mgr.allocate_payload(2 * MIB + 4 * KIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});  // 空闲 2M+4K 槽 > 2×1M 上界
  const std::uint64_t reuse = fx.mgr.device_meters(kDev).device_reuse_hits;

  const BufferHandle h = fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev);
  REQUIRE(!h.null());
  HandleGuard payload(fx.mgr, h);
  CHECK(h.capacity == 1 * MIB);  // 新槽,非借用
  CHECK(fx.mgr.device_meters(kDev).device_reuse_hits == reuse);
  CHECK(fx.fake->live_bytes() == (2 * MIB + 4 * KIB) + 1 * MIB);  // 大槽原样保留
}

TEST_CASE("B3 exact capacity is preferred over larger compatible slot",
          "[memory][contract][bestfit]") {
  Fixture fx(16 * MIB);
  HandleGuard big(fx.mgr, fx.mgr.allocate_payload(1536 * KIB, MemoryTier::kDevice, kDev));
  HandleGuard exact(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
  big.reset(BufferHandle{});
  exact.reset(BufferHandle{});  // 空闲:{1M, 1536K}

  const BufferHandle h = fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev);
  REQUIRE(!h.null());
  HandleGuard payload(fx.mgr, h);
  CHECK(h.capacity == 1 * MIB);  // lower_bound 天然先取最小满足槽
  CHECK(device_idle_now() == 1536 * KIB);
}

TEST_CASE("B4 borrow never crosses devices", "[memory][contract][bestfit]") {
  mem::MemoryManager& mgr = mem::MemoryManager::instance();
  auto second = std::make_unique<FakeAllocator>();
  second->total_b = 16 * MIB;
  second->free_b = 16 * MIB;
  FakeAllocator* fake1 = second.get();
  mgr.attach_device_allocator(1, std::move(second));
  Fixture fx(16 * MIB);

  HandleGuard on_dev1(mgr, mgr.allocate_payload(2 * MIB, MemoryTier::kDevice, 1));
  on_dev1.reset(BufferHandle{});  // 设备 1 空闲 2M(对 dev0 的 1M 请求名义兼容)

  const mem::DeviceMeters m0 = mgr.device_meters(0);
  const BufferHandle h = mgr.try_allocate_device(1 * MIB, 0, 16);
  REQUIRE(!h.null());
  HandleGuard payload(mgr, h);
  CHECK(mgr.device_meters(0).device_pool_allocs == m0.device_pool_allocs + 1);  // dev0 新物理
  CHECK(mgr.device_meters(0).device_reuse_hits == m0.device_reuse_hits);
  CHECK(fake1->live_bytes() == 2 * MIB);  // dev1 槽原样保留
  mgr.reclaim_idle(true);
  CHECK(fake1->live_bytes() == 0);
}

TEST_CASE("B5 admission agrees with borrow: satisfied idle needs no new physical under exact quota",
          "[memory][contract][bestfit]") {
  Fixture fx(16 * MIB);
  HandleGuard warm(fx.mgr, fx.mgr.allocate_payload(2 * MIB, MemoryTier::kDevice, kDev));
  warm.reset(BufferHandle{});  // 空闲 2M,占用恰 = 2 MiB 用户预算

  const std::uint64_t allocs = fx.fake->alloc_calls;
  const BufferHandle h = fx.mgr.try_allocate_device(1 * MIB, kDev, 2);  // 预算=占用
  REQUIRE(!h.null());  // 借用满足:need_new=0,不触发回收
  HandleGuard payload(fx.mgr, h);
  CHECK(fx.fake->alloc_calls == allocs);
  CHECK(fx.fake->dealloc_calls == 0);
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 2 * MIB);

  // 同槽集合下超过 2× 的需求不可借用:回收也不够 → 拒绝降级。
  payload.reset(BufferHandle{});
  const BufferHandle over = fx.mgr.try_allocate_device(5 * MIB, kDev, 2);
  REQUIRE(over.null());
  // The 5 MiB packet can never fit a 2 MiB limit. Preserve the cached
  // slot and prove that the next packet reuses it without any allocation.
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 2 * MIB);
  CHECK(device_idle_now() == 2 * MIB);
  payload.reset(fx.mgr.try_allocate_device(MIB, kDev, 2));
  REQUIRE_FALSE(payload.handle.null());
  CHECK(fx.fake->alloc_calls == allocs);
  CHECK(fx.fake->dealloc_calls == 0);
}

TEST_CASE("B6 continuous mixed-size lifecycle: quota invariant and identity never drift",
          "[memory][contract][bestfit]") {
  Fixture fx(64 * MIB);
  const std::uint64_t budget_mb = 8;  // 8 MiB 用户预算
  const std::uint64_t sizes[] = {256 * KIB, 1 * MIB, 1536 * KIB, 2 * MIB,
                                 3 * MIB,  900 * KIB, 128 * KIB};
  std::vector<BufferHandle> held;  // 模拟旧 Result 共存(不释放)
  held.push_back(fx.mgr.try_allocate_device(1 * MIB, kDev, budget_mb));
  REQUIRE(!held.back().null());

  for (int round = 0; round < 24; ++round) {
    const std::uint64_t len = sizes[round % (sizeof(sizes) / sizeof(sizes[0]))];
    BufferHandle h = fx.mgr.try_allocate_device(len, kDev, budget_mb);
    if (h.null()) {
      h = fx.mgr.allocate_payload(len);  // Host 后备(降级路径)
      CHECK(h.tier == MemoryTier::kHost);
    } else {
      CHECK(h.tier == MemoryTier::kDevice);
      CHECK(h.capacity >= len);
      // 借用上界:一级 ≤2×取整容量;二级(预算余量不足时复用已入账大槽)
      // 容量可更大,但配额不变量(下方 occupied ≤ 预算)恒成立。
    }
    // 配额不变量:设备物理占用(在用+空闲+外部)恒 ≤ 预算。
    CHECK(fx.mgr.device_occupied_bytes(kDev) <= budget_mb * MIB);
    // 恒等式:占用口径 == fake 活跃账本。
    CHECK(fx.mgr.device_occupied_bytes(kDev) == fx.fake->live_bytes());
    if (round % 3 == 2) {
      fx.mgr.release_payload(h);  // 部分归还进空闲(下轮可借用/可回收)
    } else {
      held.push_back(h);
    }
  }
  for (const BufferHandle& h : held) {
    if (!h.null() && h.tier == MemoryTier::kDevice) {
      fx.mgr.release_payload(h);
    } else if (!h.null()) {
      fx.mgr.release_payload(h);
    }
  }
}

TEST_CASE("allocator scratch counts toward occupied and tightens admission",
          "[memory][contract]") {
  Fixture fx(16 * MIB);
  HandleGuard live(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
  REQUIRE(fx.mgr.device_occupied_bytes(kDev) == 1 * MIB);

  // Session scratch (meta/staging buffers) is physical device capacity:
  // it must enter the occupied ledger so pool admission cannot resell it.
  fx.fake->scratch_b = 2 * MIB;
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 3 * MIB);
  // Occupied (3 MiB) already exceeds a 2 MiB user budget: no new device
  // slot is admitted.
  CHECK(fx.mgr.try_allocate_device(1 * MIB, kDev, 2).null());

  fx.fake->scratch_b = 0;
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 1 * MIB);
}

// P1 回归(准入/分配一致性):窗口按 Raw 容量(512K)计价认可页内空闲槽,
// 编码后实际长度 128K 时该槽 >2×128K 一级不可借;预算已满(room=0)时
// 二级规则必须复用该已入账槽,而非回收失败后溢出 Host(Host 本已满)。
TEST_CASE("tight device budget reuses oversized pinned idle slot instead of spilling",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);  // 自动余量充足,仅用于建页
  HandleGuard keep(fx.mgr, fx.mgr.try_allocate_device(512 * KIB, kDev, 0, 4));
  REQUIRE(!keep.handle.null());
  HandleGuard peer(fx.mgr, fx.mgr.try_allocate_device(512 * KIB, kDev, 0));
  REQUIRE(!peer.handle.null());
  keep.reset(BufferHandle{});  // 512K 空闲,页仍被 peer 租用 → 不可回收
  HandleGuard filler(fx.mgr, fx.mgr.try_allocate_device(126 * MIB, kDev, 0));
  REQUIRE(!filler.handle.null());
  REQUIRE(fx.mgr.device_occupied_bytes(kDev) == 128 * MIB);  // 页 2MiB + 126MiB = 预算

  HandleGuard host(fx.mgr, fx.mgr.allocate_payload(MIB, MemoryTier::kHost));
  const std::uint64_t spills = fx.mgr.device_spill_count();
  // Raw 准入认可空闲槽(与编码前计价一致):
  CHECK(fx.mgr.device_admissible_blocks(kDev, 128, 512 * KIB, 1) == 1);

  const BufferHandle h = fx.mgr.try_allocate_device(128 * KIB, kDev, 128);
  REQUIRE(!h.null());
  HandleGuard payload(fx.mgr, h);
  CHECK(h.tier == MemoryTier::kDevice);
  CHECK(h.capacity == 512 * KIB);  // 页内空闲槽兑现,零新增物理
  CHECK(fx.mgr.device_spill_count() == spills);
  CHECK(fx.mgr.global_accounting(MemoryTier::kHost).reserved_in_use == MIB);
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 128 * MIB);
}

TEST_CASE("device scratch admission is caller-scoped per budget",
          "[memory][contract]") {
  Fixture fx(16 * MIB);
  HandleGuard live(fx.mgr, fx.mgr.allocate_payload(512 * KIB, MemoryTier::kDevice, kDev));
  (void)live;
  // 穿插其他预算的查询不改变本预算的判定结果(无全局/最近绑定状态)。
  (void)fx.mgr.device_usage(kDev, 0);
  CHECK_FALSE(fx.mgr.device_scratch_admits(kDev, MIB, 0, {1, 0}));
  CHECK(fx.mgr.device_scratch_admits(kDev, MIB, 0, {8, 0}));
}

TEST_CASE("A repeated multi-slot packet reuses an idle page with headroom",
          "[memory][contract][packet-reuse]") {
  Fixture fx(kAutoTotal);
  auto& m = fx.mgr;
  const auto before = m.device_meters(kDev).device_pool_allocs;
  for (int pass = 0; pass < 4; ++pass) {
    {
      HandleGuard a(m, m.try_allocate_device(256 * KIB, kDev, 0, 4));
      HandleGuard b(m, m.try_allocate_device(256 * KIB, kDev, 0, 3));
      REQUIRE_FALSE(a.handle.null());
      REQUIRE_FALSE(b.handle.null());
      CHECK(m.device_occupied_bytes(kDev) == MIB);
      CHECK(m.reclaimable_bytes(kDev) == 0);
    }
    CHECK(m.reclaimable_bytes(kDev) == MIB);
    CHECK(m.device_meters(kDev).device_pool_allocs == before + 1);
    fx.check_identity();
  }
  CHECK(m.reclaim_device_idle(kDev) == MIB);
  CHECK(m.device_occupied_bytes(kDev) == 0);
}

// P1 回归(混合长度顺序):准入按 Raw 上界(512K×2)计价整页可回收字节;
// 实际先小后大(256K→512K)不得因小包借用页内段钉住整页而令大包溢出。
// 未发布页段不借用,小包经回收整页后精确分配,大包在余量内续配。
TEST_CASE("mixed encoded sizes honor admission regardless of allocation order",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);
  {
    HandleGuard warm(fx.mgr, fx.mgr.try_allocate_device(256 * KIB, kDev, 0, 4));
    REQUIRE(!warm.handle.null());  // 1MiB 页(4×256K),出生带租约
  }  // 释放后整页未发布:1MiB 可回收,占用=1MiB
  REQUIRE(fx.mgr.device_occupied_bytes(kDev) == MIB);
  HandleGuard host(fx.mgr, fx.mgr.allocate_payload(MIB, MemoryTier::kHost));
  const std::uint64_t spills = fx.mgr.device_spill_count();
  CHECK(fx.mgr.device_admissible_blocks(kDev, 1, 512 * KIB, 2) == 2);

  HandleGuard small(fx.mgr, fx.mgr.try_allocate_device(256 * KIB, kDev, 1));
  REQUIRE(!small.handle.null());
  CHECK(small.handle.tier == MemoryTier::kDevice);
  CHECK(small.handle.capacity == 256 * KIB);  // 回收整页后精确分配,页未被钉住借用
  HandleGuard big(fx.mgr, fx.mgr.try_allocate_device(512 * KIB, kDev, 1));
  REQUIRE(!big.handle.null());
  CHECK(big.handle.tier == MemoryTier::kDevice);
  CHECK(big.handle.capacity == 512 * KIB);
  CHECK(fx.mgr.device_spill_count() == spills);
  CHECK(fx.mgr.global_accounting(MemoryTier::kHost).reserved_in_use == MIB);
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 768 * KIB);
}

// P1 回归(回收后重走选槽):占用超预算时二级借用被门控拒绝,回收达标后
// device_admits 认可的二级槽必须由 borrow_device_slot 兑现,不得经
// allocate_payload 一级旁路重新申请物理显存突破预算。
TEST_CASE("post-reclaim allocation re-runs full slot selection including tier2",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);
  HandleGuard spare(fx.mgr, fx.mgr.allocate_payload(2 * MIB, MemoryTier::kDevice, kDev));
  spare.reset(BufferHandle{});  // 可回收单槽(2MiB 级距,页创建不会借用它)
  HandleGuard keep(fx.mgr, fx.mgr.try_allocate_device(512 * KIB, kDev, 0, 4));
  REQUIRE(!keep.handle.null());  // 2MiB 页,keep 租用一段,余 fresh 钉住
  REQUIRE(fx.mgr.device_occupied_bytes(kDev) == 4 * MIB);  // 页 2MiB + spare 2MiB

  const BufferHandle h = fx.mgr.try_allocate_device(128 * KIB, kDev, 2);
  REQUIRE(!h.null());
  HandleGuard payload(fx.mgr, h);
  CHECK(h.tier == MemoryTier::kDevice);
  CHECK(h.capacity == 512 * KIB);  // 回收 spare 后二级兑现钉住页 fresh 段
  CHECK(fx.mgr.device_occupied_bytes(kDev) == 2 * MIB);  // 零新增物理
  CHECK(fx.fake->live_bytes() == 2 * MIB);
}

TEST_CASE("stale device handle after device reclaim is rejected", "[memory][contract]") {
  Fixture fx;  // 8 MiB fake
  const BufferHandle a = fx.mgr.try_allocate_device(1 * MIB, kDev, 8);
  REQUIRE(!a.null());
  fx.mgr.release_payload(a);
  fx.mgr.reclaim_idle(true);  // 物理回收该设备槽(索引携代次保存)

  const BufferHandle b = fx.mgr.try_allocate_device(1 * MIB, kDev, 8);  // 大概率同索引重建
  REQUIRE(!b.null());
  CHECK_THROWS_AS(fx.mgr.device_read(a), std::invalid_argument);       // 旧句柄读拒绝
  CHECK_THROWS_AS(fx.mgr.release_payload(a), std::invalid_argument);   // 旧句柄释放拒绝
  CHECK(fx.mgr.device_read(b) != nullptr);                             // 新租约不受影响
  fx.mgr.release_payload(b);
  fx.mgr.reclaim_idle(true);
}

TEST_CASE("demote releases the host lease when the device copy fails",
          "[memory][contract][demote]") {
  Fixture fx;  // 8 MiB fake
  const std::uint64_t set = fx.mgr.create_auto_set();
  const BufferHandle dev = fx.mgr.try_allocate_device(1 * MIB, kDev, 8);
  REQUIRE(!dev.null());
  compqsim::compression::CompressedBlock block;
  block.id = 7;
  block.meta.representation = compqsim::compression::Representation::kRaw;
  block.meta.payload_len = 1 * MIB;
  block.meta.params = compqsim::compression::RawParams{};
  block.payload = dev;
  fx.mgr.install_block(set, std::move(block));

  fx.fake->fail_d2h = true;
  CHECK_THROWS_AS(fx.mgr.demote_block(set, 7), std::runtime_error);

  // 失败后块仍驻留设备层,且先分配的 Host 租约已归还(无泄漏槽)。
  const auto* installed = fx.mgr.find_block(set, 7);
  REQUIRE(installed != nullptr);
  CHECK(installed->payload.tier == MemoryTier::kDevice);
  CHECK(fx.mgr.global_accounting(MemoryTier::kHost).reserved_in_use == 0);
  fx.mgr.destroy_set(set);
}

TEST_CASE("Reclaiming one idle page preserves interleaved slots from a live page",
          "[memory][contract]") {
  Fixture f(512 * MIB);
  auto& m = f.mgr;
  constexpr auto bytes = 64 * KIB;
  HandleGuard a(m, m.try_allocate_device(bytes, kDev, 512, 2));
  HandleGuard b(m, m.try_allocate_device(bytes, kDev, 512, 2));
  HandleGuard c(m, m.try_allocate_device(bytes, kDev, 512, 2));
  HandleGuard d(m, m.try_allocate_device(bytes, kDev, 512, 2));
  REQUIRE(f.fake->alloc_calls == 2);
  const auto keep = m.device_read(d.handle);
  const auto stale = c.handle;
  a.reset({});
  c.reset({});
  b.reset({});
  REQUIRE(m.reclaim_device_idle(kDev, 1) == 2 * bytes);
  CHECK(m.reusable_payload_slots(MemoryTier::kDevice, bytes, kDev) == 1);
  CHECK(m.device_read(d.handle) == keep);
  HandleGuard next(m, m.try_allocate_device(bytes, kDev, 512));
  CHECK(next.handle.slot == stale.slot);
  CHECK_THROWS(m.device_read(stale));
  CHECK(f.fake->alloc_calls == 2);
  d.reset({});
  next.reset({});
  CHECK(m.reclaim_idle(true) == 2 * bytes);
  f.check_identity();
}

TEST_CASE("Receive pages count only nonempty remote blocks of the same capacity",
          "[memory][contract][rccl]") {
  Fixture fx(kAutoTotal);
  compqsim::runtime::MemoryPayloadPort port;
  using compqsim::communication::DeviceLandingBatch;
  constexpr auto bytes = 64 * KIB;
  SECTION("Interleaved lengths share a page and keep separate leases") {
    DeviceLandingBatch batch(port, kDev, 0);
    batch.count(bytes - 1);
    batch.count(0);
    batch.count(4 * bytes);
    batch.count(bytes);
    HandleGuard a(fx.mgr, batch.allocate(bytes - 1, false));
    REQUIRE_FALSE(a.handle.null());
    CHECK(fx.fake->live_bytes() == 2 * bytes);
    HandleGuard b(fx.mgr, batch.allocate(4 * bytes, false));
    HandleGuard c(fx.mgr, batch.allocate(bytes, false));
    REQUIRE_FALSE(b.handle.null());
    REQUIRE_FALSE(c.handle.null());
    CHECK(fx.fake->alloc_calls == 2);
    CHECK(a.handle.slot != c.handle.slot);
    a.reset({});
    CHECK(fx.mgr.device_id_of(c.handle) == kDev);
    fx.check_identity();
  }
  SECTION("Explicit budgets and self transfers retain single-slot admission") {
    DeviceLandingBatch limited(port, kDev, 512);
    limited.count(bytes);
    limited.count(bytes);
    HandleGuard first(fx.mgr, limited.allocate(bytes, false));
    REQUIRE_FALSE(first.handle.null());
    CHECK(fx.fake->live_bytes() == bytes);
    DeviceLandingBatch local(port, kDev, 0);
    HandleGuard self(fx.mgr, local.allocate(bytes, true));
    REQUIRE_FALSE(self.handle.null());
    CHECK(fx.fake->live_bytes() == 2 * bytes);
    DeviceLandingBatch tight(port, kDev, 1);
    CHECK(tight.allocate(2 * MIB, false).null());
  }
  SECTION("A failed round leaves no capacity hint on the port") {
    fx.fake->hard_fail_at = 1;
    DeviceLandingBatch failed(port, kDev, 0);
    failed.count(bytes);
    failed.count(bytes);
    REQUIRE_THROWS_AS(failed.allocate(bytes, false), std::runtime_error);
    DeviceLandingBatch next(port, kDev, 0);
    next.count(bytes);
    HandleGuard single(fx.mgr, next.allocate(bytes, false));
    REQUIRE_FALSE(single.handle.null());
    CHECK(fx.fake->live_bytes() == bytes);
  }
}

TEST_CASE("Packet slots share physical pages but release and recycle independently",
          "[memory][contract]") {
  Fixture f(512 * MIB);
  auto& m = f.mgr;
  constexpr auto bytes = 64 * 1024;
  HandleGuard a(m, m.try_allocate_device(bytes, kDev, 512, 8));
  HandleGuard b(m, m.try_allocate_device(bytes, kDev, 512, 8));
  REQUIRE_FALSE(a.handle.null());
  REQUIRE_FALSE(b.handle.null());
  CHECK(m.device_read(a.handle) != m.device_read(b.handle));
  CHECK(f.fake->alloc_calls == 1);
  CHECK(f.fake->live_bytes() == 8 * bytes);
  f.check_identity();
  auto consumed = a.handle;
  a.reset({});
  CHECK_THROWS(m.device_read(consumed));
  CHECK(device_idle_now() == 7 * bytes);
  CHECK(m.reclaimable_bytes(kDev) == 0);
  CHECK(m.reclaim_device_idle(kDev) == 0);
  CHECK(m.reclaim_idle(true) == 0);
  f.check_identity();
  HandleGuard c(m, m.try_allocate_device(bytes, kDev, 512));
  CHECK(f.fake->alloc_calls == 1);
  b.reset({});
  CHECK(m.reclaim_device_idle(kDev, 1) == 0);
  c.reset({});
  CHECK(m.reclaimable_bytes(kDev) == 8 * bytes);
  CHECK(m.reclaim_device_idle(kDev, 1) == 8 * bytes);
  CHECK(f.fake->dealloc_calls == 1);
  f.check_identity();
}
TEST_CASE("Batched packet pages respect size classes, page limits and headroom",
          "[memory][contract]") {
  Fixture f(512 * MIB);
  auto& m = f.mgr;
  for (const auto bytes : {64u, 65536u, 131072u}) {
    HandleGuard first(m, m.try_allocate_device(bytes - 1, kDev, 512, 64));
    HandleGuard second(m, m.try_allocate_device(bytes, kDev, 512, 63));
    REQUIRE_FALSE(first.handle.null());
    REQUIRE_FALSE(second.handle.null());
    const auto expected = bytes <= 65536 ? 32 * bytes : 2 * MIB;
    CHECK(f.fake->live_bytes() == expected);
    CHECK(m.device_read(first.handle) != m.device_read(second.handle));
    first.reset({});
    CHECK(m.reclaim_device_idle(kDev) == 0);
    second.reset({});
    CHECK(m.reclaim_device_idle(kDev) == expected);
  }
  HandleGuard small(m, m.try_allocate_device(17, kDev, 1, 32));
  CHECK(f.fake->live_bytes() == 64);
  f.check_identity();
}

TEST_CASE("Packet page misses retry one slot and respect pressure", "[memory][contract]") {
  Fixture f(512 * MIB);
  auto& m = f.mgr;
  constexpr auto bytes = 64 * 1024;
  f.fake->oom_at = 1;
  HandleGuard a(m, m.try_allocate_device(bytes, kDev, 512, 8));
  REQUIRE_FALSE(a.handle.null());
  CHECK(f.fake->alloc_calls == 2);
  CHECK(f.fake->live_bytes() == bytes);
  HandleGuard b(m, m.try_allocate_device(bytes, kDev, 1, 8));
  CHECK(f.fake->live_bytes() == 2 * bytes);
  f.check_identity();
}

TEST_CASE("Reclaimed physical slots cannot revive old device handles", "[memory][contract]") {
  Fixture f(512 * MIB);
  auto& m = f.mgr;
  constexpr auto bytes = 64 * 1024;
  for (const auto width : {1u, 8u}) {
    HandleGuard a(m, m.try_allocate_device(bytes, kDev, 512, width));
    const auto stale = a.handle;
    a.reset({});
    REQUIRE(m.reclaim_device_idle(kDev) == width * bytes);
    std::vector<BufferHandle> active;
    for (unsigned j = 0; j < width; ++j)
      active.push_back(m.try_allocate_device(bytes, kDev, 512, width - j));
    CHECK_THROWS(m.device_read(stale));
    for (const auto& h : active)
      m.release_payload(h);
    REQUIRE(m.reclaim_device_idle(kDev) == width * bytes);
  }
  f.check_identity();
}

TEST_CASE("A retired segment never releases a live sibling or revives after eviction",
          "[memory][contract]") {
  Fixture f(512 * MIB);
  auto& m = f.mgr;
  constexpr auto bytes = 64 * KIB;
  for (auto generation : {UINT64_MAX, UINT64_MAX - 1}) {
    auto retired = m.try_allocate_device(bytes, kDev, 512, 4);
    HandleGuard sibling(m, m.try_allocate_device(bytes, kDev, 512));
    compqsim::memory::MemoryManagerTestAccess::force_generation(m, retired, generation);
    retired.generation = generation;
    m.release_payload(retired);
    CHECK(m.reclaim_idle(true) == 0);
    CHECK_THROWS(m.device_read(retired));
    sibling.reset({});
    CHECK(m.reclaim_device_idle(kDev, 1) == 4 * bytes);
    HandleGuard renewed(m, m.try_allocate_device(bytes, kDev, 512, 4));
    CHECK(renewed.handle.slot != retired.slot);
    CHECK_THROWS(m.device_read(retired));
    renewed.reset({});
    CHECK(m.reclaim_idle(true) == 4 * bytes);
    f.check_identity();
  }
}

TEST_CASE("Admission counts pinned and never-used segments without double credit",
          "[memory][contract]") {
  Fixture f(512 * MIB);
  auto& m = f.mgr;
  constexpr auto size = 128 * KIB;
  HandleGuard first(m, m.try_allocate_device(size, kDev, 512, 8));
  REQUIRE_FALSE(first.handle.null());
  REQUIRE(f.fake->live_bytes() == MIB);
  CHECK(m.device_admissible_blocks(kDev, 1, size, 16) == 7);
  CHECK(m.reusable_payload_slots(MemoryTier::kDevice, size / 2, kDev) == 0);
  // 页被钉住时 fresh 成员不可回收:半尺寸编码同样按槽计价(每成员一行,
  // 不重复计价),与实际二级借用一致(旧规则在此漏计并溢出 Host)。
  CHECK(m.device_admissible_blocks(kDev, 1, size / 2, 16) == 7);
  first.reset({});
  CHECK(m.device_admissible_blocks(kDev, 1, size, 16) == 8);
  // 整页未发布:任何尺寸的块都经回收整页后精确分配(1MiB/64KiB=16 块),
  // 不借用页内段钉住整页——同一容量只按回收字节计价一次。
  CHECK(m.device_admissible_blocks(kDev, 1, size / 2, 16) == 16);
  CHECK(m.device_admissible_blocks(kDev, 1, size / 4, 64) == 32);
  HandleGuard small(m, m.try_allocate_device(size / 2, kDev, 1));
  REQUIRE_FALSE(small.handle.null());
  CHECK(small.handle.capacity == size / 2);  // 回收整页后精确槽,非借用段
  HandleGuard second(m, m.try_allocate_device(size / 2, kDev, 1));
  REQUIRE_FALSE(second.handle.null());
  CHECK(second.handle.capacity == size / 2);
  f.check_identity();
}

TEST_CASE("Admission over budget with pageless tier-1 idle slots matches try_allocate_device",
          "[memory][contract]") {
  Fixture f(64 * MIB);
  auto& m = f.mgr;
  // Occupied = 512 KiB (live) + 2 x 512 KiB (pageless idle) = 1.5 MiB > 1 MiB budget,
  // while occupied - reclaimable = 512 KiB <= 1 MiB (room after reclaim = 512 KiB).
  HandleGuard live(m, m.try_allocate_device(512 * KIB, kDev, 4));
  HandleGuard idle1(m, m.try_allocate_device(512 * KIB, kDev, 4));
  HandleGuard idle2(m, m.try_allocate_device(512 * KIB, kDev, 4));
  REQUIRE_FALSE(live.handle.null());
  REQUIRE_FALSE(idle1.handle.null());
  REQUIRE_FALSE(idle2.handle.null());
  CHECK(m.device_id_of(live.handle) == kDev);
  idle1.reset({});
  idle2.reset({});
  REQUIRE(m.device_occupied_bytes(kDev) == 3 * 512 * KIB);
  REQUIRE(m.reclaimable_bytes(kDev) == 2 * 512 * KIB);

  // Regression (C4): pageless tier-1 slots must not burn loop iterations and return 0.
  CHECK(m.device_admissible_blocks(kDev, 1, 512 * KIB, 1) == 1);
  CHECK(m.device_admissible_blocks(kDev, 1, 512 * KIB, 4) == 1);
  HandleGuard alloc(m, m.try_allocate_device(512 * KIB, kDev, 1));
  CHECK_FALSE(alloc.handle.null());
  CHECK_THROWS_AS(m.attach_device_allocator(kDev, nullptr), std::invalid_argument);
  alloc.reset({});
  live.reset({});
  f.check_identity();
}

TEST_CASE("Whole page reactivation preserves free-list order after an idle prefix",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);
  auto& m = fx.mgr;
  constexpr auto bytes = 64 * KIB;
  auto take = [&](std::size_t n) { return m.try_allocate_device(bytes, kDev, 0, n); };
  HandleGuard a(m, take(3)), b(m, take(2)), c(m, take(1));
  REQUIRE(fx.fake->alloc_calls == 1);
  auto old_a = a.handle;
  auto old_b = b.handle;
  auto old_c = c.handle;
  a.reset({});
  b.reset({});
  c.reset({});
  CHECK(m.reclaimable_bytes(kDev) == 3 * bytes);
  // A single-slot request must not pin an idle packet page.
  HandleGuard solo(m, take(1));
  REQUIRE(fx.fake->alloc_calls == 2);
  CHECK(m.reclaimable_bytes(kDev) == 3 * bytes);
  c.reset(take(3));
  REQUIRE(c.handle.slot == old_c.slot);
  CHECK(m.reclaimable_bytes(kDev) == 0);
  b.reset(take(2));
  a.reset(take(1));
  CHECK(b.handle.slot == old_b.slot);
  CHECK(a.handle.slot == old_a.slot);
  CHECK_THROWS(m.device_read(old_a));
  CHECK_THROWS(m.device_read(old_b));
  CHECK_THROWS(m.device_read(old_c));
  CHECK(fx.fake->alloc_calls == 2);
  solo.reset({});
  CHECK(m.reclaim_device_idle(kDev) == bytes);
  b.reset({});
  a.reset({});
  c.reset({});
  CHECK(m.reclaim_device_idle(kDev) == 3 * bytes);
  fx.check_identity();
}

TEST_CASE("Fresh siblings appended after an idle prefix remain exact-size only",
          "[memory][contract]") {
  Fixture fx(kAutoTotal);
  auto& m = fx.mgr;
  constexpr auto bytes = 64 * KIB;
  HandleGuard old(m, m.try_allocate_device(bytes, kDev, 0, 2));
  old.reset({});
  // Different slot count prevents reactivation of the old page.
  HandleGuard first(m, m.try_allocate_device(bytes, kDev, 0, 3));
  HandleGuard smaller(m, m.try_allocate_device(bytes / 2, kDev, 0, 1));
  CHECK(smaller.handle.capacity == bytes / 2);
  HandleGuard second(m, m.try_allocate_device(bytes, kDev, 0, 2));
  CHECK(fx.fake->alloc_calls == 3);
  CHECK(m.reclaim_device_idle(kDev) == 2 * bytes);
  HandleGuard third(m, m.try_allocate_device(bytes, kDev, 0, 1));
  CHECK(fx.fake->alloc_calls == 3);
  CHECK(m.reclaimable_bytes(kDev) == 0);
  fx.check_identity();
}

// ---- Task 9: 准入规则统一后的 9 类属性边界、全程持有租约差分与 SQLite 风格步进故障注入 ----

TEST_CASE("Admission property boundaries: cap+-1, 2cap+-1, budget+-1",
          "[memory][contract][admission-unified]") {
  // 1) cap+-1 and 2cap+-1 tier-1 vs tier-2 boundary
  SECTION("cap+-1 and 2cap+-1") {
    Fixture fx(64 * MIB);
    auto& m = fx.mgr;
    constexpr std::uint64_t cap = 64 * KIB;
    REQUIRE(mem::MemoryManager::round_capacity(cap) == cap);
    REQUIRE(mem::MemoryManager::round_capacity(cap - 1) == cap);
    REQUIRE(mem::MemoryManager::round_capacity(cap + 1) > cap);

    // Idle single slot of 2*cap: exact upper bound of tier-1 for cap.
    HandleGuard two_cap(m, m.allocate_payload(2 * cap, MemoryTier::kDevice, kDev));
    two_cap.reset({});
    CHECK(m.reusable_payload_slots(MemoryTier::kDevice, cap, kDev) == 1);
    // Requesting cap - 1 rounds to cap -> still reuses 2*cap slot.
    {
      const auto allocs_before = fx.fake->alloc_calls;
      HandleGuard g(m, m.try_allocate_device(cap - 1, kDev, 1));
      REQUIRE(!g.handle.null());
      CHECK(fx.fake->alloc_calls == allocs_before);
      CHECK(g.handle.capacity == 2 * cap);
    }
    // Now idle slot is 2*cap + 4096 (> 2*cap): outside tier-1 for cap.
    m.reclaim_device_idle(kDev);
    HandleGuard over_2cap(m, m.allocate_payload(2 * cap + 1, MemoryTier::kDevice, kDev));
    const auto over_cap = over_2cap.handle.capacity;
    REQUIRE(over_cap > 2 * cap);
    over_2cap.reset({});
    CHECK(m.reusable_payload_slots(MemoryTier::kDevice, cap, kDev) == 0);
    // Requesting cap with tight budget must reclaim over_2cap instead of tier-1 reuse.
    {
      HandleGuard g(m, m.try_allocate_device(cap, kDev, 1));
      REQUIRE(!g.handle.null());
      CHECK(g.handle.capacity == cap);
    }
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  }

  // 2) budget+-1 (room == cap vs room == cap - 1, occupied == budget vs budget + 1)
  SECTION("budget+-1") {
    Fixture fx(64 * MIB);
    auto& m = fx.mgr;
    constexpr std::uint64_t budget_mb = 2;
    constexpr std::uint64_t budget = budget_mb * MIB;
    constexpr std::uint64_t half = 1 * MIB;

    HandleGuard a(m, m.try_allocate_device(half, kDev, budget_mb));
    REQUIRE(!a.handle.null());
    // Remaining room is exactly 1 MiB.
    CHECK(m.device_admits(kDev, budget_mb, half));
    CHECK_FALSE(m.device_admits(kDev, budget_mb, half + 1));
    CHECK(m.device_admissible_blocks(kDev, budget_mb, half, 4) == 1);

    HandleGuard b(m, m.try_allocate_device(half, kDev, budget_mb));
    REQUIRE(!b.handle.null());
    // Now occupied == budget.
    CHECK(m.device_occupied_bytes(kDev) == budget);
    CHECK(m.device_admits(kDev, budget_mb, 0));
    CHECK_FALSE(m.device_admits(kDev, budget_mb, 1));
    CHECK(m.try_allocate_device(1, kDev, budget_mb).null());

    // Push occupied to budget + 1 via external usage -> even 0-byte demand denied.
    m.note_external_device_usage(kDev, "task9_budget_plus_one", 1);
    CHECK(m.device_occupied_bytes(kDev) == budget + 1);
    CHECK_FALSE(m.device_admits(kDev, budget_mb, 0));
    CHECK(m.device_admissible_blocks(kDev, budget_mb, half, 2) == 0);
    m.note_external_device_usage(kDev, "task9_budget_plus_one", 0);
    b.reset({});
    a.reset({});
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  }
}

TEST_CASE("Admission property boundaries: page 4 states, multi-device, handles, batching",
          "[memory][contract][admission-unified]") {
  // 3) Page 4 states: fully idle / single leased / partially leased / fully leased
  SECTION("page four states and tier-2 7 conditions") {
    Fixture fx(kAutoTotal);
    auto& m = fx.mgr;
    constexpr std::uint64_t slot_sz = 256 * KIB;  // 4-slot page = 1 MiB
    // Create a 4-slot page (fully leased initially).
    HandleGuard s0(m, m.try_allocate_device(slot_sz, kDev, 0, 4));
    HandleGuard s1(m, m.try_allocate_device(slot_sz, kDev, 0, 3));
    HandleGuard s2(m, m.try_allocate_device(slot_sz, kDev, 0, 2));
    HandleGuard s3(m, m.try_allocate_device(slot_sz, kDev, 0, 1));
    REQUIRE(fx.fake->alloc_calls == 1);
    REQUIRE(m.device_occupied_bytes(kDev) == 1 * MIB);
    // State 4: fully leased -> 0 idle, 0 reclaimable, 1 MiB budget denies smaller request.
    CHECK(m.reclaimable_bytes(kDev) == 0);
    CHECK_FALSE(m.device_admits(kDev, 1, 64 * KIB));

    // State 3: partially leased (2 leased, 2 idle) -> non-reclaimable, tier-2 eligible for 64 KiB (< slot_sz/2).
    s2.reset({});
    s3.reset({});
    CHECK(m.reclaimable_bytes(kDev) == 0);
    CHECK(m.device_admits(kDev, 1, 64 * KIB));
    CHECK(m.device_admissible_blocks(kDev, 1, 64 * KIB, 4) == 2);

    // State 2: single leased (1 leased, 3 idle) -> still pinned, 3 tier-2 slots available.
    s1.reset({});
    CHECK(m.reclaimable_bytes(kDev) == 0);
    CHECK(m.device_admissible_blocks(kDev, 1, 64 * KIB, 5) == 3);
    {
      const auto allocs_before = fx.fake->alloc_calls;
      HandleGuard t2(m, m.try_allocate_device(64 * KIB, kDev, 1));
      REQUIRE(!t2.handle.null());
      CHECK(fx.fake->alloc_calls == allocs_before);
      CHECK(t2.handle.capacity == slot_sz);
    }

    // State 1: fully idle (0 leased, 4 idle) -> reclaimable whole page, NOT tier-1/tier-2 reusable.
    s0.reset({});
    CHECK(m.reclaimable_bytes(kDev) == 1 * MIB);
    CHECK(m.reusable_payload_slots(MemoryTier::kDevice, slot_sz, kDev) == 0);
    CHECK_FALSE(m.device_admits(kDev, 1, 64 * KIB));  // room=0, no tier1/tier2 before reclaim
    // Reclaimable bytes feed device_admissible_blocks and try_allocate_device.
    CHECK(m.device_admissible_blocks(kDev, 1, 256 * KIB, 8) == 4);
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  }

  // 4) Single/multi-device isolation
  SECTION("multi-device isolation") {
    Fixture fx(8 * MIB);
    auto& m = fx.mgr;
    constexpr int kDev1 = 1;
    auto owned1 = std::make_unique<FakeAllocator>();
    owned1->total_b = 8 * MIB;
    owned1->free_b = 8 * MIB;
    FakeAllocator* fake1 = owned1.get();
    m.attach_device_allocator(kDev1, std::move(owned1));

    HandleGuard d0(m, m.try_allocate_device(1 * MIB, kDev, 2));
    d0.reset({});
    REQUIRE(m.reusable_payload_slots(MemoryTier::kDevice, 1 * MIB, kDev) == 1);
    REQUIRE(m.reusable_payload_slots(MemoryTier::kDevice, 1 * MIB, kDev1) == 0);

    // Tight 1 MiB budget on dev1 cannot borrow dev0's idle slot; allocates on dev1.
    HandleGuard d1(m, m.try_allocate_device(1 * MIB, kDev1, 1));
    REQUIRE(!d1.handle.null());
    CHECK(m.device_id_of(d1.handle) == kDev1);
    CHECK(fake1->alloc_calls == 1);
    CHECK(m.device_occupied_bytes(kDev) == 1 * MIB);
    CHECK(m.device_occupied_bytes(kDev1) == 1 * MIB);
    CHECK_FALSE(m.device_admits(kDev1, 1, 1 * MIB));
    CHECK(m.device_admits(kDev, 1, 1 * MIB));

    d1.reset({});
    m.reclaim_device_idle(kDev1);
    CHECK(fake1->live_bytes() == 0);
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  }

  // 5) Handle states: valid / double release / stale generation
  SECTION("handle valid, double release, stale generation") {
    Fixture fx(8 * MIB);
    auto& m = fx.mgr;
    BufferHandle h = m.try_allocate_device(64 * KIB, kDev, 2);
    REQUIRE(!h.null());
    CHECK(m.device_read(h) != nullptr);
    m.release_payload(h);
    // Double release must throw.
    CHECK_THROWS(m.release_payload(h));
    // Re-borrow advances generation -> stale handle rejected on read/write/release.
    HandleGuard h2(m, m.try_allocate_device(64 * KIB, kDev, 2));
    REQUIRE(h2.handle.slot == h.slot);
    REQUIRE(h2.handle.generation != h.generation);
    CHECK_THROWS(m.device_read(h));
    CHECK_THROWS(m.device_write(h, 64 * KIB));
    CHECK_THROWS(m.release_payload(h));
    h2.reset({});
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  }

  // 6) Batch allocation: remaining=1 vs remaining>1 vs multi-slot page cap
  SECTION("batching remaining=1, remaining>1, multi-slot page") {
    Fixture fx(kAutoTotal);
    auto& m = fx.mgr;
    constexpr std::uint64_t sz = 64 * KIB;
    // remaining=1 -> single pageless slot
    HandleGuard single(m, m.try_allocate_device(sz, kDev, 0, 1));
    REQUIRE(fx.fake->alloc_calls == 1);
    REQUIRE(fx.fake->live_bytes() == sz);
    single.reset({});
    m.reclaim_device_idle(kDev);

    // remaining=4 with ample headroom -> 4-slot page in 1 physical allocation
    std::deque<HandleGuard> batch;
    for (std::size_t rem = 4; rem >= 1; --rem) {
      batch.emplace_back(m, m.try_allocate_device(sz, kDev, 0, rem));
      REQUIRE(!batch.back().handle.null());
    }
    CHECK(fx.fake->alloc_calls == 2);
    CHECK(fx.fake->live_bytes() == 4 * sz);
    batch.clear();
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  }
}

TEST_CASE("Admission property boundaries: OOM 3 states and hard error 2 states",
          "[memory][contract][admission-unified]") {
  // 7) OOM 3 states: first fail -> retry succeeds; persistent fail -> spill + closed counters;
  //    reclaim insufficient -> immediate spill
  SECTION("OOM first fail then retry succeeds") {
    Fixture fx(8 * MIB);
    auto& m = fx.mgr;
    // Seed 2 MiB idle so reclaim frees room, inject OOM on first new alloc (call 2).
    HandleGuard warm(m, m.try_allocate_device(2 * MIB, kDev, 4));
    warm.reset({});
    const auto before = m.device_meters(kDev);
    fx.fake->oom_at = static_cast<long long>(fx.fake->alloc_calls + 1);
    HandleGuard h(m, m.try_allocate_device(512 * KIB, kDev, 4));
    REQUIRE(!h.handle.null());
    const auto after = m.device_meters(kDev);
    CHECK(after.oom_events == before.oom_events + 1);
    CHECK(after.oom_recovered == before.oom_recovered + 1);
    CHECK(after.oom_spilled == before.oom_spilled);
    h.reset({});
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  }

  SECTION("OOM persistent failure spills with closed counters and zero leak") {
    Fixture fx(8 * MIB);
    auto& m = fx.mgr;
    const auto before = m.device_meters(kDev);
    // Shrink fake physical free below request so both initial and retry OOM.
    fx.fake->free_b = 512 * KIB;
    const BufferHandle h = m.try_allocate_device(1 * MIB, kDev, 4);
    CHECK(h.null());
    const auto after = m.device_meters(kDev);
    CHECK(after.oom_events == before.oom_events + 1);
    CHECK(after.oom_recovered == before.oom_recovered);
    CHECK(after.oom_spilled == before.oom_spilled + 1);
    CHECK(after.device_spills == before.device_spills + 1);
    CHECK(fx.fake->live_bytes() == 0);
    fx.check_identity();
  }

  // 8) Hard device error 2 states: first fail propagates; retry-phase hard fail propagates
  SECTION("Hard error propagates on initial alloc and on OOM retry") {
    Fixture fx(8 * MIB);
    auto& m = fx.mgr;
    fx.fake->hard_fail_at = static_cast<long long>(fx.fake->alloc_calls + 1);
    CHECK_THROWS_AS(m.try_allocate_device(1 * MIB, kDev, 4), std::runtime_error);
    fx.check_identity();

    // First alloc throws OOM, retry alloc throws hard runtime_error -> must propagate.
    fx.fake->oom_at = static_cast<long long>(fx.fake->alloc_calls + 1);
    fx.fake->hard_fail_at = static_cast<long long>(fx.fake->alloc_calls + 2);
    CHECK_THROWS_AS(m.try_allocate_device(1 * MIB, kDev, 4), std::runtime_error);
    fx.check_identity();
  }
}

TEST_CASE("Differential admission oracle with all leases held across diverse pool states",
          "[memory][contract][admission-differential]") {
  auto run_differential = [](const char* label,
                             std::uint64_t total_bytes,
                             std::uint64_t budget_mb,
                             std::uint64_t req_len,
                             std::uint64_t limit,
                             const std::function<void(Fixture&, std::deque<HandleGuard>&)>& setup) {
    INFO("scenario=" << label);
    Fixture fx(total_bytes);
    auto& m = fx.mgr;
    std::deque<HandleGuard> pinned_before;
    setup(fx, pinned_before);

    const std::uint64_t predicted =
        m.device_admissible_blocks(kDev, budget_mb, req_len, limit);
    const std::uint64_t budget_bytes = m.device_budget_bytes(kDev, budget_mb);

    // Hold ALL newly acquired leases until the end (never release mid-loop).
    std::deque<HandleGuard> held;
    std::uint64_t succeeded = 0;
    for (std::uint64_t i = 0; i < limit; ++i) {
      BufferHandle h = m.try_allocate_device(req_len, kDev, budget_mb, 1);
      if (h.null()) break;
      ++succeeded;
      held.emplace_back(m, h);
      CHECK(m.device_occupied_bytes(kDev) <= budget_bytes);
      fx.check_identity();
    }
    CHECK(succeeded == predicted);

    // If predicted < limit, one more attempt must spill (return null).
    if (predicted < limit) {
      BufferHandle extra = m.try_allocate_device(req_len, kDev, budget_mb, 1);
      CHECK(extra.null());
    }

    held.clear();
    pinned_before.clear();
    m.reclaim_device_idle(kDev);
    fx.check_identity();
  };

  // Scenario 1: Empty pool, user budget
  run_differential("empty_user_budget", 16 * MIB, 4, 512 * KIB, 12,
                   [](Fixture&, std::deque<HandleGuard>&) {});

  // Scenario 2: Compatible + incompatible idle single slots
  run_differential("mixed_idle_single_slots", 16 * MIB, 4, 512 * KIB, 12,
                   [](Fixture& fx, std::deque<HandleGuard>&) {
                     HandleGuard a(fx.mgr, fx.mgr.allocate_payload(512 * KIB, MemoryTier::kDevice, kDev));
                     HandleGuard b(fx.mgr, fx.mgr.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
                     HandleGuard c(fx.mgr, fx.mgr.allocate_payload(2 * MIB, MemoryTier::kDevice, kDev));
                     a.reset({});
                     b.reset({});
                     c.reset({});
                   });

  // Scenario 3: Partially leased page (tier-2) + fully idle page (reclaimable)
  run_differential("pinned_page_tier2_plus_idle_page", kAutoTotal, 2, 64 * KIB, 20,
                   [](Fixture& fx, std::deque<HandleGuard>& keep) {
                     auto& m = fx.mgr;
                     // Page A (4 x 256 KiB = 1 MiB): 1 leased, 3 idle -> tier-2 eligible for 64 KiB
                     keep.emplace_back(m, m.try_allocate_device(256 * KIB, kDev, 0, 4));
                     HandleGuard a1(m, m.try_allocate_device(256 * KIB, kDev, 0, 3));
                     HandleGuard a2(m, m.try_allocate_device(256 * KIB, kDev, 0, 2));
                     HandleGuard a3(m, m.try_allocate_device(256 * KIB, kDev, 0, 1));
                     a1.reset({});
                     a2.reset({});
                     a3.reset({});
                     // Page B (4 x 256 KiB = 1 MiB): fully idle -> reclaimable
                     HandleGuard b0(m, m.try_allocate_device(256 * KIB, kDev, 0, 4));
                     HandleGuard b1(m, m.try_allocate_device(256 * KIB, kDev, 0, 3));
                     HandleGuard b2(m, m.try_allocate_device(256 * KIB, kDev, 0, 2));
                     HandleGuard b3(m, m.try_allocate_device(256 * KIB, kDev, 0, 1));
                     b0.reset({});
                     b1.reset({});
                     b2.reset({});
                     b3.reset({});
                   });

  // Scenario 4: Over-budget with reclaimable single slots + pinned page
  run_differential("over_budget_reclaimable_and_pinned", kAutoTotal, 2, 128 * KIB, 16,
                   [](Fixture& fx, std::deque<HandleGuard>& keep) {
                     auto& m = fx.mgr;
                     // 1 MiB pinned page (1 leased, 3 idle of 256 KiB -> tier-1 for 128 KiB)
                     keep.emplace_back(m, m.try_allocate_device(256 * KIB, kDev, 0, 4));
                     HandleGuard p1(m, m.try_allocate_device(256 * KIB, kDev, 0, 3));
                     HandleGuard p2(m, m.try_allocate_device(256 * KIB, kDev, 0, 2));
                     HandleGuard p3(m, m.try_allocate_device(256 * KIB, kDev, 0, 1));
                     p1.reset({});
                     p2.reset({});
                     p3.reset({});
                     // 2 MiB idle single slot -> total occupied 3 MiB > 2 MiB budget, 2 MiB reclaimable
                     HandleGuard big(m, m.allocate_payload(2 * MIB, MemoryTier::kDevice, kDev));
                     big.reset({});
                   });

  // Scenario 5: Automatic budget (user_budget_mb == 0)
  run_differential("auto_budget_mixed", 68 * MIB, 0, 512 * KIB, 12,
                   [](Fixture& fx, std::deque<HandleGuard>& keep) {
                     auto& m = fx.mgr;
                     keep.emplace_back(m, m.allocate_payload(512 * KIB, MemoryTier::kDevice, kDev));
                     HandleGuard idle(m, m.allocate_payload(1 * MIB, MemoryTier::kDevice, kDev));
                     idle.reset({});
                   });
}

TEST_CASE("SQLite-style step fault injection preserves ledger conservation",
          "[memory][contract][admission-fault-injection]") {
  // Run a multi-step workload with OOM or hard error injected at alloc call step = 1..6.
  for (bool inject_hard : {false, true}) {
    for (long long fail_step = 1; fail_step <= 6; ++fail_step) {
      INFO("inject_hard=" << inject_hard << " fail_step=" << fail_step);
      Fixture fx(kAutoTotal);
      auto& m = fx.mgr;
      if (inject_hard) {
        fx.fake->hard_fail_at = fail_step;
      } else {
        fx.fake->oom_at = fail_step;
      }

      std::deque<HandleGuard> held;
      bool caught_hard = false;
      try {
        // Step A: batch page allocation (remaining=3)
        for (std::size_t rem = 3; rem >= 1; --rem) {
          BufferHandle h = m.try_allocate_device(64 * KIB, kDev, 0, rem);
          if (!h.null()) held.emplace_back(m, h);
          fx.check_identity();
        }
        // Step B: release one to create pinned idle, allocate another size
        if (!held.empty()) held.pop_back();
        fx.check_identity();

        for (int i = 0; i < 4; ++i) {
          BufferHandle h = m.try_allocate_device(512 * KIB, kDev, 4, 1);
          if (!h.null()) held.emplace_back(m, h);
          fx.check_identity();
        }
      } catch (const std::runtime_error&) {
        REQUIRE(inject_hard);
        caught_hard = true;
      }

      if (!inject_hard) {
        REQUIRE_FALSE(caught_hard);
      }
      // Every still-held lease must remain valid and readable.
      for (const auto& g : held) {
        CHECK(m.device_read(g.handle) != nullptr);
      }
      fx.check_identity();
      held.clear();
      m.reclaim_device_idle(kDev);
      CHECK(fx.fake->live_bytes() == 0);
      CHECK(m.global_accounting(MemoryTier::kDevice).reserved_in_use == 0);
      CHECK(m.global_accounting(MemoryTier::kDevice).reserved_idle_retained == 0);
    }
  }
}
