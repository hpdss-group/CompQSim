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
#include <vector>

#include "compression/block_format.hpp"
#include "core/buffer_handle.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"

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

  void deallocate(void* p) override {
    if (p == nullptr) {
      return;
    }
    ++dealloc_calls;
    const auto it = live.find(p);
    if (it != live.end()) {
      free_b += it->second;
      live.erase(it);
    }
  }

  std::uint64_t free_bytes() const override {
    ++free_samples;
    return free_b;
  }
  std::uint64_t total_bytes() const override { return total_b; }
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
  (void)fx.mgr.device_budget_bytes(kDev, 0);
  const std::uint64_t samples = fx.fake->free_samples;
  REQUIRE(samples == 1);
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));
  (void)fx.mgr.device_budget_bytes(kDev, 0);
  CHECK(fx.fake->free_samples == samples + 1);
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
      CHECK(h.capacity <= 2 * ((len + 4095) / 4096) * 4096);  // 借用上界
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
    m.debug_force_generation(retired, generation);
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
  CHECK(m.device_admissible_blocks(kDev, 1, size / 2, 16) == 0);
  first.reset({});
  CHECK(m.device_admissible_blocks(kDev, 1, size, 16) == 8);
  CHECK(m.device_admissible_blocks(kDev, 1, size / 2, 16) == 1);
  CHECK(m.device_admissible_blocks(kDev, 1, size / 4, 64) == 32);
  HandleGuard small(m, m.try_allocate_device(size / 2, kDev, 1));
  REQUIRE_FALSE(small.handle.null());
  CHECK(m.try_allocate_device(size / 2, kDev, 1).null());
  f.check_identity();
}
