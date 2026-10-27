#include "memory/memory_manager.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"

namespace compqsim {
namespace memory {
namespace {

constexpr std::uint64_t kSmallGranularity = 64;    // len < 4 KiB:64B 对齐
constexpr std::uint64_t kLargeGranularity = 4096;  // len >= 4 KiB:4KiB 对齐
constexpr std::uint64_t kLargeThreshold = 4096;

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: memory: " + what);
}

}  // namespace

std::uint64_t MemoryManager::round_capacity(std::uint64_t len) {
  if (len == 0) {
    throw_invalid("payload length must be positive");
  }
  const std::uint64_t granularity =
      len < kLargeThreshold ? kSmallGranularity : kLargeGranularity;
  const std::uint64_t rounded = ((len + granularity - 1) / granularity) * granularity;
  if (rounded < len) {
    throw_invalid("capacity rounding overflows");
  }
  return rounded;
}

MemoryManager& MemoryManager::instance() {
  static MemoryManager mgr;
  return mgr;
}

MemoryManager::~MemoryManager() {
  if constexpr (kContractChecks) {
    if (!sets_.empty()) {
      std::fprintf(stderr,
                   "compqsim: memory: %zu storage set(s) alive at manager destruction\n",
                   sets_.size());
      std::abort();
    }
    for (const auto& slot : slots_) {
      if (slot && slot->leased) {
        std::fprintf(stderr, "compqsim: memory: leased slot alive at destruction\n");
        std::abort();
      }
    }
  }
  // 兜底清理:块表残留记录(正式构建不中断)与全部物理缓冲(空闲保留
  // 含在内)。块析构经 RAII 归还租约(仅簿记),随后统一释放缓冲。
  sets_.clear();
  for (auto& slot : slots_) {
    if (!slot) {
      continue;
    }
    delete[] slot->host;
    slot->host = nullptr;
    if (slot->device != nullptr) {
      if (DeviceAllocator* allocator = device_allocator(slot->device_id)) {
        allocator->deallocate(slot->device);
      }
      slot->device = nullptr;
    }
  }
}

void MemoryManager::create_set(std::uint64_t set_id) {
  if (set_id == 0) {
    throw_invalid("storage set id 0 is reserved (null facade)");
  }
  if (!sets_.emplace(set_id, Set{}).second) {
    throw_invalid("storage set " + std::to_string(set_id) + " already exists");
  }
}

std::uint64_t MemoryManager::create_auto_set() {
  ++next_auto_set_;
  const std::uint64_t id = next_auto_set_;
  create_set(id);
  return id;
}

void MemoryManager::destroy_set(std::uint64_t set_id) {
  auto it = sets_.find(set_id);
  if (it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  sets_.erase(it);  // 块表析构经 RAII 归还全部载荷租约
}

bool MemoryManager::has_set(std::uint64_t set_id) const {
  return sets_.find(set_id) != sets_.end();
}

bool MemoryManager::sets_empty() const { return sets_.empty(); }

BufferHandle MemoryManager::install_block(std::uint64_t set_id,
                                          codec::CompressedBlock&& block) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  if constexpr (kContractChecks) {
    // 零证书不变量:Zero 块不携带载荷(空句柄;payload_len == 0)。
    if (!codec::zero_certificate_consistent(block.meta) ||
        (block.meta.is_zero && !block.payload.null())) {
      throw_invalid("install_block: block " + std::to_string(block.id) +
                    " violates zero certificate invariant");
    }
  }
  Set& set = set_it->second;
  const BlockId id = block.id;
  const bool device_tier = block.payload.tier == MemoryTier::kDevice;
  auto [it, inserted] = set.blocks.try_emplace(id, std::move(block));
  if (inserted) {
    set.payload_bytes += it->second.meta.payload_len;
    if (device_tier) {
      set.device_publish_order.push_back(id);
    }
    if constexpr (kContractChecks || kProfiling) {
      set.peak_transient_bytes = std::max(set.peak_transient_bytes, set.payload_bytes);
    }
    return kNullBuffer;
  }
  // 替换:新载荷就绪并校验后才到达这里;旧载荷所有权移出(调用方挂
  // 完成条件后延迟回收,不得在此释放 —— 读取方可能仍在途)。
  set.payload_bytes -= it->second.meta.payload_len;
  // BufferHandle 是平凡句柄:显式置空旧块载荷,旧块析构不再释放租约。
  const BufferHandle old_handle = it->second.payload;
  it->second.payload = kNullBuffer;
  it->second = std::move(block);
  set.payload_bytes += it->second.meta.payload_len;
  const bool old_device = old_handle.tier == MemoryTier::kDevice;
  if (old_device && !device_tier) {
    // 驻留层变化:从发布序移除。
    const auto order_it = std::find(set.device_publish_order.begin(),
                                    set.device_publish_order.end(), id);
    if (order_it != set.device_publish_order.end()) {
      set.device_publish_order.erase(order_it);
    }
  } else if (!old_device && device_tier) {
    set.device_publish_order.push_back(id);
  }
  if constexpr (kContractChecks || kProfiling) {
    set.peak_transient_bytes = std::max(set.peak_transient_bytes, set.payload_bytes);
  }
  return old_handle;
}

void MemoryManager::reserve_pending(std::uint64_t set_id, std::uint64_t bytes) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  if (bytes > std::numeric_limits<std::uint64_t>::max() -
                 set_it->second.pending_reservation_bytes) {
    throw_invalid("pending reservation overflow");
  }
  set_it->second.pending_reservation_bytes += bytes;
}

void MemoryManager::release_pending(std::uint64_t set_id, std::uint64_t bytes) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  if (bytes > set_it->second.pending_reservation_bytes) {
    throw_invalid("pending reservation underflow (release " + std::to_string(bytes) +
                  " > reserved " +
                  std::to_string(set_it->second.pending_reservation_bytes) + ")");
  }
  set_it->second.pending_reservation_bytes -= bytes;
}

std::uint64_t MemoryManager::pending_reservation_bytes(std::uint64_t set_id) const {
  const auto set_it = sets_.find(set_id);
  return set_it == sets_.end() ? 0 : set_it->second.pending_reservation_bytes;
}

const codec::CompressedBlock* MemoryManager::find_block(std::uint64_t set_id,
                                                              BlockId id) const {
  const auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    return nullptr;
  }
  const auto it = set_it->second.blocks.find(id);
  return it == set_it->second.blocks.end() ? nullptr : &it->second;
}

std::uint64_t MemoryManager::block_count(std::uint64_t set_id) const {
  const auto set_it = sets_.find(set_id);
  return set_it == sets_.end() ? 0 : set_it->second.blocks.size();
}

void MemoryManager::remove_block(std::uint64_t set_id, BlockId id) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  Set& set = set_it->second;
  const auto it = set.blocks.find(id);
  if (it == set.blocks.end()) {
    throw_invalid("remove_block: block " + std::to_string(id) + " not held");
  }
  set.payload_bytes -= it->second.meta.payload_len;
  const auto order_it = std::find(set.device_publish_order.begin(),
                                  set.device_publish_order.end(), id);
  if (order_it != set.device_publish_order.end()) {
    set.device_publish_order.erase(order_it);
  }
  set.blocks.erase(it);  // 块析构经 RAII 释放载荷租约
}

void MemoryManager::for_each_block(
    std::uint64_t set_id,
    const std::function<void(BlockId, const codec::CompressedBlock&)>& fn) const {
  const auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    return;
  }
  for (const auto& [id, block] : set_it->second.blocks) {
    fn(id, block);
  }
}

MemoryManager::Slot& MemoryManager::leased_slot(const BufferHandle& handle) const {
  if (handle.null()) {
    throw_invalid("null buffer handle");
  }
  if (handle.slot >= slots_.size() || slots_[handle.slot] == nullptr) {
    throw_invalid("buffer handle slot " + std::to_string(handle.slot) + " does not exist");
  }
  Slot& slot = *slots_[handle.slot];
  if (slot.generation != handle.generation) {
    throw_invalid("stale buffer handle (slot " + std::to_string(handle.slot) +
                  " reused; generation " + std::to_string(handle.generation) +
                  " != " + std::to_string(slot.generation) + ")");
  }
  if (!slot.leased) {
    throw_invalid("buffer handle slot " + std::to_string(handle.slot) + " is not leased");
  }
  return slot;
}

// 共享选槽规则的容量上界:Host 层恒精确;设备层受限 best-fit —— 允许
// 复用至多 2× 需求容量的更大空闲槽(lower_bound 天然优先精确命中),
// 超出即转物理分配。上界同时约束准入判定与租出,两条路径不可分叉。
std::uint64_t MemoryManager::match_upper_bound(MemoryTier tier,
                                               std::uint64_t capacity) {
  if (tier == MemoryTier::kHost) {
    return capacity;
  }
  return capacity > (std::numeric_limits<std::uint64_t>::max)() / 2
             ? (std::numeric_limits<std::uint64_t>::max)()
             : capacity * 2;
}

bool MemoryManager::has_compatible_slot(const FreeList& free_list,
                                        std::uint64_t capacity, std::uint64_t upper,
                                        int device_id) {
  for (auto it = free_list.lower_bound(capacity); it != free_list.end() && it->first <= upper;
       ++it) {
    if (device_id < 0 || it->second->device_id == device_id) {
      return true;  // 短路:单槽请求只需存在性,不统计可复用字节
    }
  }
  return false;
}

MemoryManager::Slot* MemoryManager::lease_compatible_slot(FreeList& free_list,
                                                          std::uint64_t capacity,
                                                          std::uint64_t upper,
                                                          int device_id) {
  for (auto it = free_list.lower_bound(capacity); it != free_list.end() && it->first <= upper;
       ++it) {
    if (device_id < 0 || it->second->device_id == device_id) {
      Slot* slot = it->second;
      free_list.erase(it);
      ++slot->generation;  // 租出推进身份:旧句柄自此失效
      note_idle_gone(*slot);
      return slot;
    }
  }
  return nullptr;
}

void MemoryManager::touch_device_peak(int device_id) {
  const auto it = device_counters_.find(device_id);
  if (it == device_counters_.end()) {
    return;
  }
  const std::uint64_t retained = it->second.in_use + it->second.idle;
  std::uint64_t& peak = device_pool_peak_[device_id];
  if (retained > peak) {
    peak = retained;
  }
}

void MemoryManager::note_leased(const Slot& slot) {
  if (slot.tier == MemoryTier::kHost) {
    host_counters_.in_use += slot.capacity;
  } else {
    device_counters_[slot.device_id].in_use += slot.capacity;
    touch_device_peak(slot.device_id);
  }
}

void MemoryManager::note_released(const Slot& slot) {
  if (slot.tier == MemoryTier::kHost) {
    host_counters_.in_use -= slot.capacity;
    host_counters_.idle += slot.capacity;
  } else {
    device_counters_[slot.device_id].in_use -= slot.capacity;
    device_counters_[slot.device_id].idle += slot.capacity;
    touch_device_peak(slot.device_id);
  }
}

void MemoryManager::note_idle_gone(const Slot& slot) {
  if (slot.tier == MemoryTier::kHost) {
    host_counters_.idle -= slot.capacity;
  } else {
    device_counters_[slot.device_id].idle -= slot.capacity;
    touch_device_peak(slot.device_id);
  }
}

// free 读取时间缓存(自动预算的 hipMemGetInfo 开销 ~百 µs,不允许随每次
// 分配尝试调用;1s 内复用上次读数)。窗口内以 pool_delta 校正池自身的
// 物理净增,使读数始终贴近真实剩余;外部资源变化不经过本池,由登记处
// 失效整条采样强制重采。
std::uint64_t MemoryManager::cached_device_free(int device_id) const {
  const DeviceAllocator* allocator = device_allocator(device_id);
  if (allocator == nullptr) {
    throw_invalid("no device allocator attached for device " +
                  std::to_string(device_id));
  }
  const auto now = std::chrono::steady_clock::now();
  DeviceFreeSample& sample = device_free_cache_[device_id];
  if (!sample.sampled ||
      std::chrono::duration_cast<std::chrono::milliseconds>(now - sample.sampled_at)
              .count() >= 1000) {
    sample.free_bytes = allocator->free_bytes();
    sample.sampled_at = now;
    sample.pool_delta = 0;
    sample.sampled = true;
  }
  const std::int64_t adjusted =
      static_cast<std::int64_t>(sample.free_bytes) - sample.pool_delta;
  return adjusted > 0 ? static_cast<std::uint64_t>(adjusted) : 0;
}

MemoryManager::Slot& MemoryManager::create_slot(MemoryTier tier, std::uint64_t capacity,
                                                int device_id) {
  auto owned = std::make_unique<Slot>();
  owned->tier = tier;
  owned->capacity = capacity;
  owned->generation = 1;  // 0 保留为空句柄
  owned->device_id = device_id;
  if (tier == MemoryTier::kHost) {
    owned->host = new std::byte[capacity]();
  } else {
    DeviceAllocator* allocator = device_allocator(device_id);
    if (allocator == nullptr) {
      throw_invalid("no device allocator attached for device " +
                    std::to_string(device_id));
    }
    owned->device = allocator->allocate(capacity);
    // 池自身物理净增:窗口内校正 free 缓存读数(申请后真实 free 已下降)。
    device_free_cache_[device_id].pool_delta += static_cast<std::int64_t>(capacity);
    ++device_pool_allocs_;
  }
  std::uint32_t index = 0;
  if (!free_slot_indices_.empty()) {
    index = free_slot_indices_.back();
    free_slot_indices_.pop_back();
    slots_[index] = std::move(owned);
  } else {
    index = static_cast<std::uint32_t>(slots_.size());
    if (static_cast<std::uint64_t>(index) >= 0xFFFFFFFFull) {
      throw_invalid("slot index space exhausted");
    }
    slots_.push_back(std::move(owned));
  }
  slots_[index]->index = index;
  return *slots_[index];
}

BufferHandle MemoryManager::allocate_payload(std::uint64_t len, MemoryTier tier,
                                             int device_id) {
  const std::uint64_t capacity = round_capacity(len);
  const std::uint64_t upper = match_upper_bound(tier, capacity);
  FreeList& free_list = tier == MemoryTier::kHost ? host_free_ : device_free_;
  Slot* slot = lease_compatible_slot(free_list, capacity, upper,
                                     tier == MemoryTier::kHost ? -1 : device_id);
  if (slot == nullptr) {
    slot = &create_slot(tier, capacity, device_id);
  } else if (tier == MemoryTier::kDevice) {
    ++device_reuse_hits_;
  }
  slot->leased = true;
  note_leased(*slot);
  return BufferHandle{slot->index, slot->generation, slot->capacity, slot->tier};
}

void MemoryManager::release_payload(const BufferHandle& handle) {
  Slot& slot = leased_slot(handle);
  slot.leased = false;
  ++slot.generation;  // 归还推进身份:该句柄自此失效(重复释放即陈旧)
  note_released(slot);
  if (slot.tier == MemoryTier::kHost) {
    host_free_.emplace(slot.capacity, &slot);
  } else {
    device_free_.emplace(slot.capacity, &slot);
  }
}

const std::byte* MemoryManager::host_read(const BufferHandle& handle,
                                          std::uint64_t len) const {
  const Slot& slot = leased_slot(handle);
  if (slot.tier != MemoryTier::kHost) {
    throw_invalid("host_read on non-host buffer (device data moves via device-side APIs)");
  }
  if (len > slot.capacity) {
    throw_invalid("read length " + std::to_string(len) + " exceeds capacity " +
                  std::to_string(slot.capacity));
  }
  return slot.host;
}

std::byte* MemoryManager::host_write(const BufferHandle& handle, std::uint64_t len) {
  Slot& slot = leased_slot(handle);
  if (slot.tier != MemoryTier::kHost) {
    throw_invalid("host_write on non-host buffer (device data moves via device-side APIs)");
  }
  if (len > slot.capacity) {
    throw_invalid("write length " + std::to_string(len) + " exceeds capacity " +
                  std::to_string(slot.capacity));
  }
  return slot.host;
}

Accounting MemoryManager::set_accounting(std::uint64_t set_id) const {
  Accounting acc;
  const auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    return acc;
  }
  acc.payload_bytes = set_it->second.payload_bytes;
  for (const auto& [id, block] : set_it->second.blocks) {
    acc.reserved_in_use += block.payload.capacity;
  }
  return acc;
}

Accounting MemoryManager::global_accounting(MemoryTier tier) const {
  // O(1):增量计数(payload 仍按集合汇总,集合数量少)。
  Accounting acc;
  for (const auto& [set_id, set] : sets_) {
    acc.payload_bytes += set.payload_bytes;
  }
  if (tier == MemoryTier::kHost) {
    acc.reserved_in_use = host_counters_.in_use;
    acc.reserved_idle_retained = host_counters_.idle;
  } else {
    for (const auto& [dev, counters] : device_counters_) {
      acc.reserved_in_use += counters.in_use;
      acc.reserved_idle_retained += counters.idle;
    }
  }
  return acc;
}

void MemoryManager::note_transient(std::uint64_t set_id, std::uint64_t pending_bytes) {
  if constexpr (kContractChecks || kProfiling) {
    const auto set_it = sets_.find(set_id);
    if (set_it == sets_.end()) {
      return;
    }
    Set& set = set_it->second;
    set.peak_transient_bytes =
        std::max(set.peak_transient_bytes, set.payload_bytes + pending_bytes);
  }
}

std::uint64_t MemoryManager::peak_transient(std::uint64_t set_id) const {
  const auto set_it = sets_.find(set_id);
  return set_it == sets_.end() ? 0 : set_it->second.peak_transient_bytes;
}

std::uint64_t MemoryManager::reclaim_idle(bool device) {
  std::uint64_t reclaimed = 0;
  for (auto& [capacity, slot] : host_free_) {
    static_cast<void>(capacity);
    const std::uint32_t index = slot->index;  // Slot 对象即将销毁,先取下标
    reclaimed += slot->capacity;
    note_idle_gone(*slot);
    delete[] slot->host;
    slots_[index] = nullptr;  // unique_ptr 析构 Slot(此后 slot 指针失效)
    free_slot_indices_.push_back(index);
  }
  host_free_.clear();
  if (device) {
    // 设备空闲释放(延迟回收):安全点调用(无在途 stream 操作引用);
    // 按设备分组归还分配器。
    std::map<int, std::vector<void*>> to_free;
    for (auto& [capacity, slot] : device_free_) {
      static_cast<void>(capacity);
      const std::uint32_t index = slot->index;
      reclaimed += slot->capacity;
      if (slot->device != nullptr) {
        to_free[slot->device_id].push_back(slot->device);
      }
      slot->device = nullptr;
      note_idle_gone(*slot);
      device_free_cache_[slot->device_id].pool_delta -=
          static_cast<std::int64_t>(slot->capacity);
      slots_[index] = nullptr;
      free_slot_indices_.push_back(index);
    }
    device_free_.clear();
    for (auto& [dev, ptrs] : to_free) {
      if (DeviceAllocator* allocator = device_allocator(dev)) {
        for (void* ptr : ptrs) {
          allocator->deallocate(ptr);
        }
      }
    }
  }
  return reclaimed;
}

void MemoryManager::attach_device_allocator(int device_id,
                                            std::unique_ptr<DeviceAllocator> allocator) {
  device_allocators_[device_id] = std::move(allocator);
  // 新分配器 = 新数据源:free/total 缓存与保留水位全部失效重来。
  device_free_cache_.erase(device_id);
  device_total_cache_.erase(device_id);
  device_pool_peak_.erase(device_id);
}

DeviceAllocator* MemoryManager::device_allocator(int device_id) const {
  const auto it = device_allocators_.find(device_id);
  return it == device_allocators_.end() ? nullptr : it->second.get();
}

bool MemoryManager::has_device_allocator(int device_id) const {
  return device_allocators_.find(device_id) != device_allocators_.end();
}

std::uint64_t MemoryManager::device_idle_bytes(int device_id) const {
  const auto it = device_counters_.find(device_id);
  return it == device_counters_.end() ? 0 : it->second.idle;
}

std::uint64_t MemoryManager::device_external_bytes(int device_id) const {
  std::uint64_t bytes = 0;
  for (const auto& [key, value] : external_device_) {
    if (key.first == device_id) {
      bytes += value;
    }
  }
  return bytes;
}

DeviceMeters MemoryManager::device_meters(int device_id) const {
  DeviceMeters m;
  m.oom_events = oom_events_;
  m.oom_recovered = oom_recovered_;
  m.oom_spilled = oom_spilled_;
  m.device_spills = device_spills_;
  m.device_spilled_bytes = device_spilled_bytes_;
  m.device_pool_allocs = device_pool_allocs_;
  m.device_reuse_hits = device_reuse_hits_;
  const auto counters = [&](int dev) {
    const auto it = device_counters_.find(dev);
    if (it == device_counters_.end()) {
      return;
    }
    const std::uint64_t retained = it->second.in_use + it->second.idle;
    m.device_retained_now_bytes = std::max(m.device_retained_now_bytes, retained);
    const auto peak = device_pool_peak_.find(dev);
    if (peak != device_pool_peak_.end()) {
      m.device_retained_peak_bytes =
          std::max(m.device_retained_peak_bytes, peak->second);
    }
  };
  if (device_id < 0) {
    for (const auto& [dev, counter] : device_counters_) {
      static_cast<void>(counter);
      counters(dev);
    }
  } else {
    counters(device_id);
  }
  return m;
}

std::uint64_t MemoryManager::device_occupied_bytes(int device_id) const {
  // O(1):增量计数 + 外部登记汇总(逐槽扫描在分配热路径上不可接受)。
  const auto it = device_counters_.find(device_id);
  std::uint64_t bytes =
      it == device_counters_.end() ? 0 : (it->second.in_use + it->second.idle);
  bytes += device_external_bytes(device_id);
  return bytes;
}

std::uint64_t MemoryManager::device_budget_bytes(int device_id,
                                                 std::uint64_t user_budget_mb) const {
  const DeviceAllocator* allocator = device_allocator(device_id);
  if (allocator == nullptr) {
    throw_invalid("no device allocator attached for device " + std::to_string(device_id));
  }
  if (user_budget_mb != 0) {
    return user_budget_mb << 20;
  }
  // 自动总预算 = 本库当前物理占用 + 可用空闲容量(空闲是可新增容量,
  // 不是总占用上界);安全余量沿用执行上下文的保留约定。free 读取经
  // 时间缓存(热路径逐次 hipMemGetInfo 不可接受)。
  std::uint64_t& total = device_total_cache_[device_id];
  if (total == 0) {
    total = allocator->total_bytes();
  }
  const std::uint64_t reserve = std::max<std::uint64_t>(64u << 20, total / 20);
  const std::uint64_t free_now = cached_device_free(device_id);
  const std::uint64_t available = free_now > reserve ? free_now - reserve : 0;
  return device_occupied_bytes(device_id) + available;
}

bool MemoryManager::device_admits(int device_id, std::uint64_t user_budget_mb,
                                  std::uint64_t demand_bytes) const {
  const std::uint64_t budget = device_budget_bytes(device_id, user_budget_mb);
  const std::uint64_t occupied = device_occupied_bytes(device_id);
  // 增量判定:空闲保留中只有与租出同一选槽规则兼容的槽才能满足本次
  // 需求(短路存在性判定,不把不兼容空闲当可用容量);无兼容槽则整笔
  // 需求都需要新增物理容量 —— 按取整后容量计价(物理申请即该容量,
  // 原始长度会把取整粒度内的差额漏出预算)。
  const std::uint64_t demand_capacity =
      demand_bytes == 0 ? 0 : round_capacity(demand_bytes);
  const bool satisfied_by_idle =
      demand_bytes == 0 ||
      has_compatible_slot(device_free_, demand_capacity,
                          match_upper_bound(MemoryTier::kDevice, demand_capacity),
                          device_id);
  const std::uint64_t need_new = satisfied_by_idle ? 0 : demand_capacity;
  return occupied + need_new <= budget;
}

std::uint64_t MemoryManager::device_idle_reusable_bytes(
    int device_id, std::uint64_t demand_bytes) const {
  if (demand_bytes == 0) {
    return 0;
  }
  const std::uint64_t cap = round_capacity(demand_bytes);
  const std::uint64_t upper = match_upper_bound(MemoryTier::kDevice, cap);
  std::uint64_t bytes = 0;
  for (auto it = device_free_.lower_bound(cap);
       it != device_free_.end() && it->first <= upper; ++it) {
    if (it->second->device_id == device_id) {
      bytes += it->first;
    }
  }
  return bytes;
}

BufferHandle MemoryManager::try_allocate_device(std::uint64_t len, int device_id,
                                                std::uint64_t user_budget_mb) {
  if (device_allocator(device_id) == nullptr) {
    return BufferHandle{};  // 设备层不可用:调用方降级 Host
  }
  const std::uint64_t capacity = round_capacity(len);
  if (!device_admits(device_id, user_budget_mb, capacity)) {
    // 仅回收该设备的空闲保留再判 —— 不触碰 Host 空闲表(逐次全池回收
    // 会摧毁 Host 池复用,造成每块 new+清零的分配churn)。
    if (device_idle_bytes(device_id) > 0) {
      reclaim_device_idle(device_id);
      if (!device_admits(device_id, user_budget_mb, capacity)) {
        ++device_spills_;  // 无可完成设备路径:降级 Host(可完成性由 Host 保证)
        device_spilled_bytes_ += capacity;
        return BufferHandle{};
      }
    } else {
      ++device_spills_;
      device_spilled_bytes_ += capacity;
      return BufferHandle{};
    }
  }
  try {
    return allocate_payload(len, MemoryTier::kDevice, device_id);
  } catch (const DeviceOOMError&) {
    // OOM 恢复(低频慢路径,全量回收可接受):刷新实际状态(失效 free
    // 缓存,下判读强制重采样)→ 回收该设备安全 idle → 重新准入 →
    // 最多重试一次;普通错误(非 OOM)不进入本路径,原样上抛。
    ++oom_events_;
    device_free_cache_.erase(device_id);
    if (device_idle_bytes(device_id) > 0) {
      reclaim_device_idle(device_id);
    }
    if (!device_admits(device_id, user_budget_mb, capacity)) {
      ++oom_spilled_;
      ++device_spills_;
      device_spilled_bytes_ += capacity;
      return BufferHandle{};
    }
    try {
      BufferHandle handle = allocate_payload(len, MemoryTier::kDevice, device_id);
      ++oom_recovered_;
      return handle;
    } catch (const DeviceOOMError&) {
      ++oom_spilled_;
      ++device_spills_;
      device_spilled_bytes_ += capacity;
      return BufferHandle{};
    }
  }
}

// 仅回收设备层空闲槽(按设备隔离;安全点语义同 reclaim_idle 的设备段)。
void MemoryManager::reclaim_device_idle(int device_id) {
  std::vector<void*> to_free;
  for (auto it = device_free_.begin(); it != device_free_.end();) {
    Slot* slot = it->second;
    const std::uint32_t index = slot->index;
    if (slot->device_id == device_id && slot->device != nullptr) {
      to_free.push_back(slot->device);
      slot->device = nullptr;
      note_idle_gone(*slot);
      // 池自身物理净减:窗口内校正 free 缓存读数(释放后真实 free 已回升)。
      device_free_cache_[device_id].pool_delta -= static_cast<std::int64_t>(slot->capacity);
      slots_[index] = nullptr;
      free_slot_indices_.push_back(index);
      it = device_free_.erase(it);
    } else {
      ++it;
    }
  }
  if (DeviceAllocator* allocator = device_allocator(device_id)) {
    for (void* ptr : to_free) {
      allocator->deallocate(ptr);
    }
  }
}

const void* MemoryManager::device_read(const BufferHandle& handle) const {
  const Slot& slot = leased_slot(handle);
  if (slot.tier != MemoryTier::kDevice) {
    throw_invalid("device_read on non-device buffer");
  }
  return slot.device;
}

void* MemoryManager::device_write(const BufferHandle& handle, std::uint64_t len) {
  Slot& slot = leased_slot(handle);
  if (slot.tier != MemoryTier::kDevice) {
    throw_invalid("device_write on non-device buffer");
  }
  if (len > slot.capacity) {
    throw_invalid("write length " + std::to_string(len) + " exceeds capacity " +
                  std::to_string(slot.capacity));
  }
  return slot.device;
}

bool MemoryManager::demote_block(std::uint64_t set_id, BlockId id) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  Set& set = set_it->second;
  const auto block_it = set.blocks.find(id);
  if (block_it == set.blocks.end()) {
    throw_invalid("demote_block: block " + std::to_string(id) + " not published");
  }
  codec::CompressedBlock& block = block_it->second;
  if (block.payload.tier != MemoryTier::kDevice) {
    return true;  // 已在 Host:no-op
  }
  // 设备槽自持 device_id(分配时记录);按其归属设备取分配器。
  const Slot& slot = leased_slot(block.payload);
  DeviceAllocator* allocator = device_allocator(slot.device_id);
  if (allocator == nullptr) {
    throw_invalid("no device allocator for demotion (device " +
                  std::to_string(slot.device_id) + ")");
  }
  const std::uint64_t len = block.meta.payload_len;
  BufferHandle host = allocate_payload(len, MemoryTier::kHost);
  allocator->copy_d2h(device_read(block.payload), host_write(host, len), len);
  const BufferHandle old = block.payload;
  block.payload = host;
  release_payload(old);  // 设备槽进入空闲保留(延迟释放)
  const auto order_it = std::find(set.device_publish_order.begin(),
                                  set.device_publish_order.end(), id);
  if (order_it != set.device_publish_order.end()) {
    set.device_publish_order.erase(order_it);
  }
  return true;
}

std::uint64_t MemoryManager::demote_device_blocks(std::uint64_t set_id,
                                                  std::uint64_t leave_bytes) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    return 0;
  }
  Set& set = set_it->second;
  std::uint64_t freed = 0;
  // 发布序先入先降(确定性序;安全点调用,同步拷贝)。
  for (std::size_t i = 0; i < set.device_publish_order.size() && freed < leave_bytes;) {
    const BlockId id = set.device_publish_order[i];
    const auto block_it = set.blocks.find(id);
    if (block_it == set.blocks.end() ||
        block_it->second.payload.tier != MemoryTier::kDevice) {
      set.device_publish_order.erase(set.device_publish_order.begin() +
                                     static_cast<std::ptrdiff_t>(i));
      continue;
    }
    freed += block_it->second.payload.capacity;
    demote_block(set_id, id);
    ++i;
  }
  return freed;
}

void MemoryManager::note_external_device_usage(int device_id, const std::string& key,
                                               std::uint64_t bytes) {
  const auto it = external_device_.find({device_id, key});
  if (it != external_device_.end() && it->second == bytes) {
    return;  // 登记值未变:不扰动 free 缓存
  }
  // 外部资源变化不经本池,无法用 pool_delta 表达 —— 失效该设备采样,
  // 下一次预算判读强制重采样真实 free。
  external_device_[{device_id, key}] = bytes;
  device_free_cache_.erase(device_id);
}

void MemoryManager::note_external_host_usage(const std::string& key, std::uint64_t bytes) {
  external_host_[key] = bytes;
}

std::uint64_t MemoryManager::external_host_bytes() const {
  std::uint64_t bytes = 0;
  for (const auto& [key, value] : external_host_) {
    bytes += value;
  }
  return bytes;
}

codec::CompressedBlock make_block(BlockId id, const codec::BlockMeta& meta,
                                        const void* data, std::uint64_t len) {
  if constexpr (kContractChecks) {
    if (meta.is_zero) {
      throw_invalid("make_block: zero-certificated blocks carry no payload "
                    "(use codec::make_zero_block)");
    }
  }
  codec::CompressedBlock block;
  block.id = id;
  block.meta = meta;
  block.payload = MemoryManager::instance().allocate_payload(len);
  std::byte* dst = MemoryManager::instance().host_write(block.payload, len);
  std::memcpy(dst, data, len);
  return block;
}

codec::CompressedBlock make_block(BlockId id, const codec::BlockMeta& meta,
                                        std::byte fill, std::uint64_t len) {
  if constexpr (kContractChecks) {
    if (meta.is_zero) {
      throw_invalid("make_block: zero-certificated blocks carry no payload "
                    "(use codec::make_zero_block)");
    }
  }
  codec::CompressedBlock block;
  block.id = id;
  block.meta = meta;
  block.payload = MemoryManager::instance().allocate_payload(len);
  std::byte* dst = MemoryManager::instance().host_write(block.payload, len);
  std::fill(dst, dst + len, fill);
  return block;
}

const std::byte* block_payload_read(const codec::CompressedBlock& block) {
  if (block.meta.is_zero) {
    throw_invalid("block_payload_read: block " + std::to_string(block.id) +
                  " is zero-certificated and carries no payload");
  }
  return MemoryManager::instance().host_read(block.payload, block.meta.payload_len);
}

}  // namespace memory
}  // namespace compqsim
