#include "memory/memory_manager.hpp"

#include <algorithm>
#include <array>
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

constexpr std::size_t kMaxPacketSlots = 32;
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
        if (!slot->segment) allocator->deallocate(slot->device);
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

bool MemoryManager::sets_empty() const { return sets_.empty(); }

HostUsage MemoryManager::host_usage() const {
  HostUsage usage;
  usage.reserved_in_use = host_counters_.in_use;
  usage.reserved_idle_retained = host_counters_.idle;
  usage.external_bytes = external_host_bytes();
  usage.metadata_bytes = metadata_bytes();
  return usage;
}

std::uint64_t MemoryManager::metadata_bytes() const {
  // Include every live source/candidate/result set and ordered-map node links.
  std::uint64_t total = sets_.size() * (sizeof(Set) + sizeof(std::uint64_t) + 4 * sizeof(void*));
  for (const auto& entry : sets_) {
    total += entry.second.blocks.size() * kBlockMetaOverheadBytes;
  }
  return total;
}

void MemoryManager::install_block(std::uint64_t set_id,
                                  compression::CompressedBlock&& block) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  Set& set = set_it->second;
  const BlockId id = block.id;
  auto [it, inserted] = set.blocks.try_emplace(id, std::move(block));
  if (inserted) {
    set.payload_bytes += it->second.meta.payload_len;
  } else {
    // 替换:新载荷就绪并校验后才到达这里;旧块析构自动释放旧载荷租约。
    set.payload_bytes -= it->second.meta.payload_len;
    it->second = std::move(block);
    set.payload_bytes += it->second.meta.payload_len;
  }
  if constexpr (kContractChecks || kProfiling) {
    set.peak_transient_bytes = std::max(set.peak_transient_bytes, set.payload_bytes);
    note_host_transient();  // 安装使元数据账本增加,采样含新元数据的总量
  }
}

const compression::CompressedBlock* MemoryManager::find_block(std::uint64_t set_id,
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
  set.blocks.erase(it);  // 块析构经 RAII 释放载荷租约
}

void MemoryManager::for_each_block(
    std::uint64_t set_id,
    const std::function<void(BlockId, const compression::CompressedBlock&)>& fn) const {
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

void MemoryManager::Slot::enqueue() noexcept {
  auto& queue = bin->second;
  if (!fresh) {
    prev = nullptr;
    next = queue.first;
    if (next) next->prev = this;
    else queue.last = this;
    queue.first = this;
  } else {
    prev = queue.last;
    next = nullptr;
    if (prev) prev->next = this;
    else queue.first = this;
    queue.last = this;
  }
}

void MemoryManager::Slot::unlink() noexcept {
  auto& queue = bin->second;
  if (prev) prev->next = next;
  else queue.first = next;
  if (next) next->prev = prev;
  else queue.last = prev;
  prev = next = nullptr;
}

MemoryManager::Slot* MemoryManager::compatible(
    const FreeList& list, std::uint64_t capacity, std::uint64_t upper, int device_id) {
  for (auto it = list.lower_bound(capacity); it != list.end() && it->first <= upper; ++it) {
    for (auto* slot = it->second.first; slot; slot = slot->next) {
      if (it->first > capacity && slot->fresh) break;
      if (slot->reusable(capacity, device_id)) return slot;
    }
  }
  return nullptr;
}

BufferHandle MemoryManager::borrow(MemoryTier tier, std::uint64_t capacity, int device_id) {
  auto& list = tier == MemoryTier::kHost ? host_free_ : device_free_;
  auto* found = compatible(list, capacity, match_upper_bound(tier, capacity),
                           tier == MemoryTier::kHost ? -1 : device_id);
  if (!found) return {};
  auto& slot = *found;
  slot.unlink();
  if (!slot.fresh) slot.generation = *detail::next_generation(slot.generation);
  if (tier == MemoryTier::kDevice) ++device_reuse_hits_;
  note_idle_gone(slot);
  return activate(slot);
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

MemoryManager::TierCounters& MemoryManager::counters_for(const Slot& slot) {
  return slot.tier == MemoryTier::kHost ? host_counters_
                                        : device_counters_[slot.device_id];
}

void MemoryManager::note_host_transient() {
  if constexpr (kContractChecks || kProfiling) {
    // O(1) counters + metadata estimate over the (few) storage sets; no
    // per-block table scan.
    const std::uint64_t total =
        host_counters_.in_use + external_host_total_ + metadata_bytes();
    host_transient_peak_bytes_ = std::max(host_transient_peak_bytes_, total);
  }
}

void MemoryManager::note_leased(const Slot& slot) {
  auto& used = counters_for(slot);
  used.in_use += slot.capacity;
  if (slot.tier != MemoryTier::kHost) {
    if (slot.page) {
      if (slot.page->leased++ == 0)
        used.pinned += (slot.page->members.size() - 1) * slot.capacity;
      else
        used.pinned -= slot.capacity;
    }
    touch_device_peak(slot.device_id);
  } else {
    note_host_transient();
  }
}

void MemoryManager::note_released(const Slot& slot) {
  auto& used = counters_for(slot);
  used.in_use -= slot.capacity;
  used.idle += slot.capacity;
  if (slot.tier != MemoryTier::kHost) {
    if (slot.page) {
      if (--slot.page->leased == 0)
        used.pinned -= (slot.page->members.size() - 1) * slot.capacity;
      else
        used.pinned += slot.capacity;
    }
    touch_device_peak(slot.device_id);
  }
}

void MemoryManager::note_idle_gone(const Slot& slot) {
  counters_for(slot).idle -= slot.capacity;
  if (slot.tier != MemoryTier::kHost) touch_device_peak(slot.device_id);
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
                                                int device_id, std::size_t count) {
  // Prepare the entire page and its size class before physical allocation.
  // Recycled identities are consumed only after allocation succeeds.
  const auto reused = std::min(count, free_slot_indices_.size());
  const auto needed = slots_.size() + (count - reused);
  if (needed > std::numeric_limits<std::uint32_t>::max())
    throw_invalid("slot index space exhausted");
  if (slots_.capacity() < needed) slots_.reserve(std::max(needed, slots_.capacity() * 2));
  DeviceAllocator* allocator = nullptr;
  if (tier == MemoryTier::kDevice) {
    allocator = device_allocator(device_id);
    if (!allocator) throw_invalid("no device allocator attached for device " + std::to_string(device_id));
    (void)device_free_cache_[device_id];
    (void)device_counters_[device_id];
    (void)device_pool_peak_[device_id];
  }
  std::shared_ptr<DevicePage> page;
  if (count > 1) {
    page = std::make_shared<DevicePage>();
    page->members.resize(count);
  }
  std::array<std::unique_ptr<Slot>, kMaxPacketSlots> pending;
  for (std::size_t i = 0; i < count; ++i) {
    auto& slot = pending[i];
    slot = std::make_unique<Slot>();
    slot->tier = tier;
    slot->device_id = device_id;
    slot->capacity = capacity;
    slot->page = page;
    slot->segment = static_cast<std::uint8_t>(i);
    if (page) page->members[i] = slot.get();
  }
  Slot& first = *pending.front();
  auto& list = tier == MemoryTier::kHost ? host_free_ : device_free_;
  const auto [bin, inserted] = list.try_emplace(capacity);
  try {
    if (tier == MemoryTier::kHost) {
      first.host = new std::byte[capacity];
    } else {
      auto* base = static_cast<std::byte*>(allocator->allocate(capacity * count));
      for (std::size_t i = 0; i < count; ++i) pending[i]->device = base + i * capacity;
      device_free_cache_[device_id].pool_delta += static_cast<std::int64_t>(capacity * count);
      device_counters_[device_id].idle += capacity * (count - 1);
      ++device_pool_allocs_;
    }
  } catch (...) {
    if (inserted) list.erase(bin);
    throw;
  }
  bin->second.owners += count;
  for (std::size_t i = 0; i < count; ++i) {
    auto& slot = *pending[i];
    if (i < reused) {
      const auto identity = free_slot_indices_.back();
      free_slot_indices_.pop_back();
      slot.index = identity.index;
      slot.generation = identity.generation;
      slots_[slot.index] = std::move(pending[i]);
    } else {
      slot.index = static_cast<std::uint32_t>(slots_.size());
      slot.generation = 1;
      slots_.push_back(std::move(pending[i]));
    }
    slot.bin = bin;
    if (i) slot.enqueue();
  }
  return first;
}

BufferHandle MemoryManager::activate(Slot& slot) {
  slot.fresh = false;
  slot.leased = true;
  note_leased(slot);
  return BufferHandle{slot.index, slot.generation, slot.capacity, slot.tier};
}

BufferHandle MemoryManager::allocate_payload(std::uint64_t len, MemoryTier tier,
                                             int device_id) {
  const auto capacity = round_capacity(len);
  auto handle = borrow(tier, capacity, device_id);
  return handle.null() ? activate(create_slot(tier, capacity, device_id)) : handle;
}

void MemoryManager::release_payload(const BufferHandle& handle) {
  Slot& slot = leased_slot(handle);
  slot.leased = false;
  note_released(slot);
  // Retire now if either this release or the next lease would wrap.
  const auto next = detail::next_generation(slot.generation);
  if (!next || !detail::next_generation(*next)) {
    slot.generation = 0;
  } else {
    slot.generation = *next;
  }
  slot.enqueue();
}

MemoryManager::Slot& MemoryManager::leased_host_slot(const BufferHandle& handle,
                                                     std::uint64_t len, const char* op) const {
  Slot& slot = leased_slot(handle);
  if (slot.tier != MemoryTier::kHost) {
    throw_invalid(std::string("host_") + op +
                  " on non-host buffer (device data moves via device-side APIs)");
  }
  if (len > slot.capacity) {
    throw_invalid(std::string(op) + " length " + std::to_string(len) + " exceeds capacity " +
                  std::to_string(slot.capacity));
  }
  return slot;
}

const std::byte* MemoryManager::host_read(const BufferHandle& handle,
                                          std::uint64_t len) const {
  return leased_host_slot(handle, len, "read").host;
}

std::byte* MemoryManager::host_write(const BufferHandle& handle, std::uint64_t len) {
  return leased_host_slot(handle, len, "write").host;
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

std::uint64_t MemoryManager::host_transient_peak() const {
  return host_transient_peak_bytes_;
}

void MemoryManager::reset_host_transient_peak() {
  if constexpr (kContractChecks || kProfiling) {
    host_transient_peak_bytes_ = 0;
    note_host_transient();  // 以当前账本总量为新运行起点(含既存占用)
  }
}

void MemoryManager::reserve_reclaim_indices(std::size_t additional) {
  // 几何扩容(避免逐次精确预留的平方搬迁);reserve 可抛,调用方须在
  // 销毁任何槽之前完成全部预留(批量回收的准备阶段不变量)。
  const std::size_t needed = free_slot_indices_.size() + additional;
  if (needed > free_slot_indices_.capacity()) {
    const std::size_t cap = free_slot_indices_.capacity();
    free_slot_indices_.reserve(cap == 0 ? needed : std::max(needed, cap * 2));
  }
}

std::uint64_t MemoryManager::reclaim_idle(bool device) {
  return reclaim(true, device, -1, std::numeric_limits<std::uint64_t>::max());
}

std::uint64_t MemoryManager::reclaim_device_idle(int device_id, std::uint64_t target) {
  if (!target || !reclaimable_bytes(device_id)) return 0;
  return reclaim(false, true, device_id, target);
}

std::uint64_t MemoryManager::reclaim(bool host, bool device, int device_id, std::uint64_t target) {
  // Select whole allocations, largest first. Only the base segment emits
  // siblings. Allocate all scratch before mutating any list or recycled id.
  std::vector<Slot*> victims;
  std::vector<std::pair<DeviceAllocator*, void*>> buffers;
  std::uint64_t bytes = 0;
  if (device) {
    for (auto it = device_free_.rbegin(); it != device_free_.rend() && bytes < target; ++it) {
      for (auto* slot = it->second.last; slot && bytes < target; slot = slot->prev) {
        if ((device_id >= 0 && device_id != slot->device_id) || slot->segment) continue;
        if (slot->page && slot->page->leased) continue;
        (void)device_free_cache_[slot->device_id];
        buffers.emplace_back(device_allocator(slot->device_id), slot->device);
        if (slot->page) {
          const auto& members = slot->page->members;
          victims.insert(victims.end(), members.begin(), members.end());
          bytes += slot->capacity * members.size();
        } else {
          victims.push_back(slot);
          bytes += slot->capacity;
        }
      }
    }
  }
  if (host) {
    for (const auto& entry : host_free_)
      for (auto* slot = entry.second.first; slot; slot = slot->next)
        victims.push_back(slot);
  }
  reserve_reclaim_indices(victims.size());
  for (auto* slot : victims) {
    const auto index = slot->index;
    if (slot->generation) free_slot_indices_.push_back({index, slot->generation});
    note_idle_gone(*slot);
    const bool on_host = slot->tier == MemoryTier::kHost;
    if (on_host) {
      bytes += slot->capacity;
      delete[] slot->host;
    } else {
      device_free_cache_[slot->device_id].pool_delta -= static_cast<std::int64_t>(slot->capacity);
    }
    slot->unlink();
    if (--slot->bin->second.owners == 0)
      (on_host ? host_free_ : device_free_).erase(slot->bin);
    slots_[index].reset();
  }
  for (const auto& [allocator, ptr] : buffers) allocator->deallocate(ptr);
  return bytes;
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

std::uint64_t MemoryManager::reclaimable_bytes(int device_id) const {
  const auto it = device_counters_.find(device_id);
  return it == device_counters_.end() ? 0 : it->second.idle - it->second.pinned;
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

DeviceUsage MemoryManager::device_usage(int device_id, std::uint64_t user_budget_mb) const {
  return DeviceUsage{device_occupied_bytes(device_id),
                     device_budget_bytes(device_id, user_budget_mb)};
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
  const auto available = physical_room(cached_device_free(device_id), total);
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
      compatible(device_free_, demand_capacity, match_upper_bound(MemoryTier::kDevice, demand_capacity),
                 device_id) != nullptr;
  const std::uint64_t need_new = satisfied_by_idle ? 0 : demand_capacity;
  return occupied <= budget && need_new <= budget - occupied;
}

std::uint64_t MemoryManager::reusable_payload_slots(MemoryTier tier, std::uint64_t len,
                                                    int device_id) const {
  if (len == 0) return 0;
  const std::uint64_t capacity = round_capacity(len);
  const std::uint64_t upper = match_upper_bound(tier, capacity);
  const FreeList& free_list = tier == MemoryTier::kHost ? host_free_ : device_free_;
  std::uint64_t count = 0;
  for (auto it = free_list.lower_bound(capacity);
       it != free_list.end() && it->first <= upper; ++it) {
    for (auto* slot = it->second.first; slot; slot = slot->next)
      if (slot->reusable(capacity, tier == MemoryTier::kHost ? -1 : device_id)) ++count;
  }
  return count;
}

std::uint64_t MemoryManager::device_admissible_blocks(
    int device_id, std::uint64_t user_budget_mb, std::uint64_t len,
    std::uint64_t limit) const {
  if (limit == 0 || len == 0 || device_allocator(device_id) == nullptr) return 0;
  const std::uint64_t capacity = round_capacity(len);
  const std::uint64_t upper = match_upper_bound(MemoryTier::kDevice, capacity);
  const std::uint64_t budget = device_budget_bytes(device_id, user_budget_mb);
  const auto occupied = device_occupied_bytes(device_id);
  auto reclaimable = reclaimable_bytes(device_id);
  // Over quota, the allocator reclaims complete idle pages before borrowing.
  // In-use pages survive: their free slots are reusable but never reclaimable.
  if (occupied - reclaimable > budget) return 0;
  std::uint64_t reused = 0;
  for (auto it = device_free_.lower_bound(capacity);
       it != device_free_.end() && it->first <= upper; ++it) {
    for (auto* entry = it->second.first; entry; entry = entry->next) {
      const auto& slot = *entry;
      if (!slot.reusable(capacity, device_id)) continue;
      if (!slot.page || !slot.page->leased) {
        if (occupied > budget) continue;
        if (!slot.page) {
          reclaimable -= slot.capacity;
        } else {
          // The first matching segment pins the entire page. Segment zero may
          // have retired, so charge the lowest reusable index exactly once.
          const auto& idle = slot.page->members;
          if (std::none_of(idle.begin(), idle.begin() + slot.segment, [&](auto pos) {
                return pos->reusable(capacity, device_id);
              }))
            reclaimable -= slot.capacity * idle.size();
        }
      }
      if (++reused == limit) return limit;
    }
  }
  const auto room = user_budget_mb ? budget - (occupied - reclaimable)
      : physical_room(cached_device_free(device_id) + reclaimable, device_total_cache_.at(device_id));
  return reused + std::min(limit - reused, room / capacity);
}

BufferHandle MemoryManager::try_allocate_device(std::uint64_t len, int device_id,
                                                std::uint64_t user_budget_mb,
                                                std::size_t remaining) {
  if (!device_allocator(device_id)) return {};
  const auto capacity = round_capacity(len);
  // Borrowing an idle slot needs no new physical headroom.
  if (!user_budget_mb || device_occupied_bytes(device_id) <= (user_budget_mb << 20)) {
    auto handle = borrow(MemoryTier::kDevice, capacity, device_id);
    if (!handle.null()) return handle;
  }
  const auto spill = [&]() {
    ++device_spills_;  // 无可完成设备路径:降级 Host(可完成性由 Host 保证)
    device_spilled_bytes_ += capacity;
    return BufferHandle{};
  };
  const auto usage = device_usage(device_id, user_budget_mb);
  const auto need_reclaim = usage.room_bytes() < capacity;
  if (need_reclaim) {
    const auto missing = capacity - usage.room_bytes();
    if (usage.occupied_bytes > usage.budget_bytes || (!user_budget_mb && !usage.room_bytes())) {
      reclaim_device_idle(device_id);
    } else if (!user_budget_mb || missing <= reclaimable_bytes(device_id)) {
      reclaim_device_idle(device_id, missing);
    }
    if (!device_admits(device_id, user_budget_mb, capacity)) return spill();
  }
  try {
    if (need_reclaim) return allocate_payload(len, MemoryTier::kDevice, device_id);
    // Never speculate near the device limit. One page is at most 2 MiB.
    std::size_t count = 1;
    if (remaining > 1 && capacity <= (512u << 10) &&
        usage.room_bytes() >= (128u << 20))
      count = std::min<std::size_t>({remaining, kMaxPacketSlots, (2u << 20) / capacity});
    return activate(create_slot(MemoryTier::kDevice, capacity, device_id, count));
  } catch (const DeviceOOMError&) {
    // OOM 恢复(低频慢路径,全量回收可接受):刷新实际状态(失效 free
    // 缓存,下判读强制重采样)→ 回收该设备安全 idle → 重新准入 →
    // 最多重试一次;普通错误(非 OOM)不进入本路径,原样上抛。
    ++oom_events_;
    device_free_cache_.erase(device_id);
    reclaim_device_idle(device_id);
    if (!device_admits(device_id, user_budget_mb, capacity)) {
      ++oom_spilled_;
      return spill();
    }
    try {
      BufferHandle handle = allocate_payload(len, MemoryTier::kDevice, device_id);
      ++oom_recovered_;
      return handle;
    } catch (const DeviceOOMError&) {
      ++oom_spilled_;
      return spill();
    }
  }
}

void MemoryManager::debug_force_generation(const BufferHandle& handle,
                                           std::uint64_t generation) {
  if (handle.slot >= slots_.size() || slots_[handle.slot] == nullptr) {
    throw_invalid("debug_force_generation: slot does not exist");
  }
  slots_[handle.slot]->generation = generation;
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

void MemoryManager::copy_device_to_host(const BufferHandle& handle, void* dst,
                                        std::uint64_t len) const {
  const Slot& slot = leased_slot(handle);
  if (slot.tier != MemoryTier::kDevice) {
    throw_invalid("device copy source is not a device buffer");
  }
  if (len > slot.capacity) {
    throw_invalid("copy length " + std::to_string(len) + " exceeds capacity " +
                  std::to_string(slot.capacity));
  }
  DeviceAllocator* allocator = device_allocator(slot.device_id);
  if (!allocator) throw_invalid("no device allocator for copy source");
  allocator->copy_d2h(slot.device, dst, len);
}

void MemoryManager::demote_block(std::uint64_t set_id, BlockId id) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  Set& set = set_it->second;
  const auto block_it = set.blocks.find(id);
  if (block_it == set.blocks.end()) {
    throw_invalid("demote_block: block " + std::to_string(id) + " not published");
  }
  compression::CompressedBlock& block = block_it->second;
  if (block.payload.tier != MemoryTier::kDevice) {
    return;  // 已在 Host:no-op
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
  try {
    allocator->copy_d2h(device_read(block.payload), host_write(host, len), len);
  } catch (...) {
    release_payload(host);  // 拷贝失败归还租约,块仍驻留设备层
    throw;
  }
  const BufferHandle old = block.payload;
  block.payload = host;
  release_payload(old);  // 设备槽进入空闲保留(延迟释放)
}

void MemoryManager::note_external_device_usage(int device_id, const std::string& key,
                                               std::uint64_t bytes) {
  // Resource teardown also clears this entry, so its lookup must not allocate.
  const auto it = external_device_.find(ExternalDeviceKeyLess::KeyView{device_id, key});
  if (bytes == 0) {
    if (it == external_device_.end()) return;
    external_device_.erase(it);
  } else if (it == external_device_.end()) {
    external_device_.emplace(std::make_pair(device_id, key), bytes);
  } else {
    if (it->second == bytes) return;
    it->second = bytes;
  }
  // 外部资源变化不经本池,无法用 pool_delta 表达 —— 失效该设备采样,
  // 下一次预算判读强制重采样真实 free。
  device_free_cache_.erase(device_id);
}

void MemoryManager::note_external_host_usage(const std::string& key, std::uint64_t bytes) {
  const auto it = external_host_.find(key);
  const std::uint64_t previous = it == external_host_.end() ? 0 : it->second;
  if (bytes == 0) {
    if (it != external_host_.end()) external_host_.erase(it);
  } else {
    external_host_[key] = bytes;
  }
  external_host_total_ = external_host_total_ - previous + bytes;
  if (bytes > previous) note_host_transient();
}

std::uint64_t MemoryManager::external_host_bytes() const {
  return external_host_total_;
}

compression::CompressedBlock make_block(BlockId id, const compression::BlockMeta& meta,
                                        const void* data, std::uint64_t len) {
  compression::CompressedBlock block;
  block.id = id;
  block.meta = meta;
  block.payload = MemoryManager::instance().allocate_payload(len);
  std::byte* dst = MemoryManager::instance().host_write(block.payload, len);
  std::memcpy(dst, data, len);
  return block;
}

compression::CompressedBlock make_block(BlockId id, const compression::BlockMeta& meta,
                                        std::byte fill, std::uint64_t len) {
  compression::CompressedBlock block;
  block.id = id;
  block.meta = meta;
  block.payload = MemoryManager::instance().allocate_payload(len);
  std::byte* dst = MemoryManager::instance().host_write(block.payload, len);
  std::fill(dst, dst + len, fill);
  return block;
}

const std::byte* block_payload_read(const compression::CompressedBlock& block) {
  if (!block.meta.payload_len && block.meta.representation == compression::Representation::kZero)
    return nullptr;
  return MemoryManager::instance().host_read(block.payload, block.meta.payload_len);
}

}  // namespace memory

namespace compression {

// The block payload lease is owned by storage, so format-only translation
// units do not need to link MemoryManager just to destroy a block.
void CompressedBlock::reset() noexcept {
  if (!payload.null()) {
    memory::MemoryManager::instance().release_payload(payload);
  }
  payload = kNullBuffer;
}

}  // namespace compression
}  // namespace compqsim
