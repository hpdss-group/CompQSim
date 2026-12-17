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

bool MemoryManager::has_compatible_slot(const FreeList& free_list,
                                        std::uint64_t capacity, std::uint64_t upper,
                                        int device_id) {
  for (auto it = free_list.lower_bound(capacity); it != free_list.end() && it->first <= upper;
       ++it) {
    if (it->second->device_id == device_id) {
      return true;  // 短路:单槽请求只需存在性,不统计可复用字节
    }
  }
  return false;
}

void MemoryManager::retire_slot(Slot* slot) {
  // 调用方已预留 retired_slots_ 容量(allocate_payload 准备阶段),此处不分配。
  retired_slots_.push_back(slot);
}

MemoryManager::Slot* MemoryManager::lease_compatible_slot(FreeList& free_list,
                                                          std::uint64_t capacity,
                                                          std::uint64_t upper,
                                                          int device_id) {
  // 单趟迭代:extract 使迭代器失效,耗尽退役后重新 lower_bound 取新起点
  // (不递增失效迭代器)。
  auto it = free_list.lower_bound(capacity);
  while (it != free_list.end() && it->first <= upper) {
    if (device_id >= 0 && it->second->device_id != device_id) {
      ++it;
      continue;
    }
    Slot* slot = it->second;
    auto node = free_list.extract(it);  // 节点所有权移入槽,归还时插回(不分配)
    const auto next = detail::next_generation(slot->generation);
    if (!next) {
      // 代次耗尽:槽退役进入回收表(generation=0 墓碑,节点随槽回收),
      // 物理缓冲仍经统一回收路径释放;重新定位搜索起点。
      slot->generation = 0;
      retire_slot(slot);
      it = free_list.lower_bound(capacity);
      continue;
    }
    slot->generation = *next;  // 租出推进身份:旧句柄自此失效
    slot->free_node_ = std::move(node);
    note_idle_gone(*slot);
    return slot;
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
  counters_for(slot).in_use += slot.capacity;
  if (slot.tier != MemoryTier::kHost) {
    touch_device_peak(slot.device_id);
  } else {
    note_host_transient();
  }
}

void MemoryManager::note_released(const Slot& slot) {
  auto& counters = counters_for(slot);
  counters.in_use -= slot.capacity;
  counters.idle += slot.capacity;
  if (slot.tier != MemoryTier::kHost) touch_device_peak(slot.device_id);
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
                                                int device_id) {
  // 创建分两阶段:一切可抛的准备(索引决策/预留/缓存条目/空闲节点/物理
  // 分配)全部在登记之前完成;登记提交只剩 noexcept 操作,分配成功后
  // 不存在失败窗口,无需回滚守卫。
  while (!free_slot_indices_.empty() && free_slot_indices_.back().generation == 0) {
    free_slot_indices_.pop_back();  // 耗尽墓碑索引:永久退役,跳过不复用
  }
  const bool reuse_index = !free_slot_indices_.empty();
  std::uint32_t index = 0;
  std::uint64_t generation = 1;  // 新索引首次发行(0 保留为空句柄)
  if (reuse_index) {
    index = free_slot_indices_.back().index;
    generation = free_slot_indices_.back().generation;  // 回收时保存的下一代次
  } else {
    if (static_cast<std::uint64_t>(slots_.size()) >= 0xFFFFFFFFull) {
      throw_invalid("slot index space exhausted");
    }
    index = static_cast<std::uint32_t>(slots_.size());
    if (slots_.size() == slots_.capacity()) {
      // 几何扩容(总搬迁 O(N));逐次 reserve(index+1) 在此工具链上为平方退化。
      const std::size_t cap = slots_.capacity();
      slots_.reserve(cap == 0 ? 1 : cap * 2);
    }
  }
  DeviceAllocator* allocator = nullptr;
  if (tier == MemoryTier::kDevice) {
    allocator = device_allocator(device_id);
    if (allocator == nullptr) {
      throw_invalid("no device allocator attached for device " +
                    std::to_string(device_id));
    }
    (void)device_free_cache_[device_id];  // 缓存条目预建
  }
  auto owned = std::make_unique<Slot>();
  owned->tier = tier;
  owned->capacity = capacity;
  owned->generation = generation;
  owned->device_id = device_id;
  owned->index = index;
  FreeList& free_list = tier == MemoryTier::kHost ? host_free_ : device_free_;
  // 空闲节点预分配:插入失败时自由表不变、owned 析构回收;成功后节点
  // 归槽持有,物理分配失败亦随 owned 析构回收,池无变更。
  owned->free_node_ = free_list.extract(free_list.insert({capacity, owned.get()}));
  if (tier == MemoryTier::kHost) {
    owned->host = new std::byte[capacity]();
  } else {
    owned->device = allocator->allocate(capacity);
  }
  // 登记提交:noexcept 操作(pop_back / 已预留下标赋值或尾插 / 算术计数)。
  if (reuse_index) {
    free_slot_indices_.pop_back();
    slots_[index] = std::move(owned);
  } else {
    slots_.push_back(std::move(owned));
  }
  if (tier == MemoryTier::kDevice) {
    // 池自身物理净增:窗口内校正 free 缓存读数(申请后真实 free 已下降)。
    device_free_cache_[device_id].pool_delta += static_cast<std::int64_t>(capacity);
    ++device_pool_allocs_;
  }
  return *slots_[index];
}

BufferHandle MemoryManager::allocate_payload(std::uint64_t len, MemoryTier tier,
                                             int device_id) {
  if (tier == MemoryTier::kDevice) {
    // 计数条目预建:note_leased 的 map 插入不得在槽已租出后失败。
    (void)device_counters_[device_id];
    (void)device_pool_peak_[device_id];
  }
  if (retired_slots_.capacity() < slots_.size() + 1) {
    // 几何扩容:逐次精确预留(slots+1)会把退役表拖成平方搬迁(热路径)。
    const std::size_t cap = retired_slots_.capacity();
    const std::size_t needed = slots_.size() + 1;
    retired_slots_.reserve(cap == 0 ? needed : std::max(needed, cap * 2));
  }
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
  const auto next = detail::next_generation(slot.generation);
  slot.leased = false;
  note_released(slot);
  if (!next) {
    // 代次耗尽:槽退役进回收表(generation=0 墓碑,节点随槽回收),
    // 不进入空闲表、永不再发行;物理缓冲经 reclaim 统一回收。
    slot.generation = 0;
    slot.free_node_ = {};
    retire_slot(&slot);
    return;
  }
  slot.generation = *next;  // 归还推进身份:该句柄自此失效(重复释放即陈旧)
  FreeList& free_list = slot.tier == MemoryTier::kHost ? host_free_ : device_free_;
  free_list.insert(std::move(slot.free_node_));  // 节点句柄插回,零分配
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

// 单槽退役共用提交步骤(调用方须已预留索引与设备指针缓冲):Host 槽
// 释裸缓冲,Device 槽摘指针到 device_ptrs 延迟归还分配器;两层同一
// 记账顺序(note_idle_gone 在毁槽前,索引回收置于最后),返回容量字节。
std::uint64_t MemoryManager::destroy_reclaimed_slot(Slot* slot, std::uint64_t generation,
                                                    std::vector<void*>* device_ptrs) {
  const std::uint32_t index = slot->index;  // Slot 对象即将销毁,先取下标
  const std::uint64_t capacity = slot->capacity;
  if (slot->tier == MemoryTier::kDevice && device_ptrs != nullptr && slot->device != nullptr) {
    device_ptrs->push_back(slot->device);
    slot->device = nullptr;
  }
  note_idle_gone(*slot);
  if (slot->tier == MemoryTier::kHost) {
    delete[] slot->host;
  } else {
    // 池自身物理净减:窗口内校正 free 缓存读数(释放后真实 free 已回升)。
    device_free_cache_[slot->device_id].pool_delta -= static_cast<std::int64_t>(capacity);
  }
  slots_[index] = nullptr;  // unique_ptr 析构 Slot(此后 slot 指针失效)
  free_slot_indices_.push_back({index, generation});
  return capacity;
}

std::uint64_t MemoryManager::reclaim_idle(bool device) {
  // 准备(可抛,池未变更):回收索引向量与逐设备缓冲向量按待回收数预留
  // (几何扩容,避免逐次精确预留的平方搬迁),缓存条目预建。提交阶段只剩
  // noexcept 操作——杜绝"先毁槽再扩容失败、在空闲表中留下悬空指针"的窗口。
  std::size_t retired_host = 0, retired_device = 0;
  for (const Slot* slot : retired_slots_) {
    if (slot->tier == MemoryTier::kHost) ++retired_host; else ++retired_device;
  }
  reserve_reclaim_indices(host_free_.size() + retired_host +
                           (device ? device_free_.size() + retired_device : std::size_t{0}));
  std::map<int, std::vector<void*>> to_free;
  if (device) {
    std::map<int, std::size_t> counts;
    for (const auto& [capacity, slot] : device_free_) {
      static_cast<void>(capacity);
      ++counts[slot->device_id];
      (void)device_free_cache_[slot->device_id];
    }
    for (const Slot* slot : retired_slots_) {
      if (slot->tier == MemoryTier::kDevice) {
        ++counts[slot->device_id];
        (void)device_free_cache_[slot->device_id];
      }
    }
    for (const auto& [dev, count] : counts) to_free[dev].reserve(count);
  }
  std::uint64_t reclaimed = 0;
  for (auto it = host_free_.begin(); it != host_free_.end();) {
    Slot* slot = it->second;
    reclaimed += destroy_reclaimed_slot(slot, slot->generation, nullptr);
    it = host_free_.erase(it);
  }
  // 退役 Host 槽:与空闲槽同一回收路径(索引以 generation=0 墓碑回收)。
  for (auto it = retired_slots_.begin(); it != retired_slots_.end();) {
    Slot* slot = *it;
    if (slot->tier != MemoryTier::kHost) {
      ++it;
      continue;
    }
    reclaimed += destroy_reclaimed_slot(slot, 0, nullptr);
    it = retired_slots_.erase(it);
  }
  if (device) {
    // 设备空闲释放(延迟回收):安全点调用(无在途 stream 操作引用);
    // 按设备分组归还分配器。指针已在提交阶段全部摘除,此后 deallocate
    // 失败至多泄漏缓冲,池状态保持一致。
    for (auto it = retired_slots_.begin(); it != retired_slots_.end();) {
      Slot* slot = *it;
      if (slot->tier != MemoryTier::kDevice) {
        ++it;
        continue;
      }
      reclaimed += destroy_reclaimed_slot(slot, 0, &to_free[slot->device_id]);
      it = retired_slots_.erase(it);
    }
    for (auto it = device_free_.begin(); it != device_free_.end();) {
      Slot* slot = it->second;
      reclaimed += destroy_reclaimed_slot(slot, slot->generation, &to_free[slot->device_id]);
      it = device_free_.erase(it);
    }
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

std::uint64_t MemoryManager::reusable_payload_slots(MemoryTier tier, std::uint64_t len,
                                                    int device_id) const {
  if (len == 0) return 0;
  const std::uint64_t capacity = round_capacity(len);
  const std::uint64_t upper = match_upper_bound(tier, capacity);
  const FreeList& free_list = tier == MemoryTier::kHost ? host_free_ : device_free_;
  std::uint64_t count = 0;
  for (auto it = free_list.lower_bound(capacity);
       it != free_list.end() && it->first <= upper; ++it) {
    if (tier == MemoryTier::kDevice && it->second->device_id != device_id) continue;
    ++count;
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
  std::uint64_t occupied = device_occupied_bytes(device_id);
  const std::uint64_t total_idle = device_idle_bytes(device_id);
  std::uint64_t compatible_count = 0;
  std::uint64_t compatible_capacity = 0;
  for (auto it = device_free_.lower_bound(capacity);
       it != device_free_.end() && it->first <= upper; ++it) {
    if (it->second->device_id != device_id) continue;
    ++compatible_count;
    compatible_capacity += it->first;
  }
  const auto available_new = [&](std::uint64_t used) -> std::uint64_t {
    return used < budget ? (budget - used) / capacity : 0;
  };
  if (occupied <= budget) {
    const std::uint64_t reused = std::min(limit, compatible_count);
    if (reused == limit) return limit;
    // All compatible idle slots are consumed before new physical capacity or
    // the allocator's single idle-reclaim retry is needed.
    const std::uint64_t idle_after_reuse = total_idle - compatible_capacity;
    std::uint64_t admitted = reused;
    std::uint64_t remaining = limit - reused;
    const std::uint64_t fresh = std::min(remaining, available_new(occupied));
    admitted += fresh;
    remaining -= fresh;
    occupied += fresh * capacity;
    if (remaining != 0 && idle_after_reuse != 0) {
      occupied -= idle_after_reuse;
      admitted += std::min(remaining, available_new(occupied));
    }
    return admitted;
  }
  // Existing occupancy already exceeds the budget: the first attempt reclaims
  // all device idle slots before retrying (reusable slots are reclaimed too).
  occupied = occupied > total_idle ? occupied - total_idle : 0;
  return std::min(limit, available_new(occupied));
}

BufferHandle MemoryManager::try_allocate_device(std::uint64_t len, int device_id,
                                                std::uint64_t user_budget_mb) {
  if (device_allocator(device_id) == nullptr) {
    return BufferHandle{};  // 设备层不可用:调用方降级 Host
  }
  const std::uint64_t capacity = round_capacity(len);
  const auto spill = [&]() {
    ++device_spills_;  // 无可完成设备路径:降级 Host(可完成性由 Host 保证)
    device_spilled_bytes_ += capacity;
    return BufferHandle{};
  };
  if (!device_admits(device_id, user_budget_mb, capacity)) {
    // 仅回收该设备的空闲保留再判 —— 不触碰 Host 空闲表(逐次全池回收
    // 会摧毁 Host 池复用,造成每块 new+清零的分配churn)。
    bool recovered = false;
    if (device_idle_bytes(device_id) > 0) {
      reclaim_device_idle(device_id);
      recovered = device_admits(device_id, user_budget_mb, capacity);
    }
    if (!recovered) return spill();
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

// 仅回收设备层空闲槽(按设备隔离;安全点语义同 reclaim_idle 的设备段)。
void MemoryManager::reclaim_device_idle(int device_id) {
  // 准备(可抛,池未变更):缓冲向量与回收索引按匹配槽数预留,缓存条目预建。
  std::size_t matching = 0;
  for (const auto& [capacity, slot] : device_free_) {
    static_cast<void>(capacity);
    if (slot->device_id == device_id && slot->device != nullptr) ++matching;
  }
  for (const Slot* slot : retired_slots_) {
    if (slot->tier == MemoryTier::kDevice && slot->device_id == device_id &&
        slot->device != nullptr) {
      ++matching;
    }
  }
  std::vector<void*> to_free;
  to_free.reserve(matching);
  reserve_reclaim_indices(matching);
  (void)device_free_cache_[device_id];
  for (auto it = retired_slots_.begin(); it != retired_slots_.end();) {
    Slot* slot = *it;
    if (slot->tier == MemoryTier::kDevice && slot->device_id == device_id &&
        slot->device != nullptr) {
      destroy_reclaimed_slot(slot, 0, &to_free);
      it = retired_slots_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = device_free_.begin(); it != device_free_.end();) {
    Slot* slot = it->second;
    if (slot->device_id == device_id && slot->device != nullptr) {
      destroy_reclaimed_slot(slot, slot->generation, &to_free);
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
  if (!block.meta.payload_len && block.meta.representation == compqsim::compression::Representation::kZero) return nullptr;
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
