#include "memory/memory_manager.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"

namespace compqsim {
namespace memory {
namespace {

compression::CompressedBlock make_zero(BlockId id, std::uint32_t amps) {
  compression::CompressedBlock block;
  block.id = id;
  block.meta.amplitude_count = amps;
  block.meta.representation = compression::Representation::kZero;
  block.meta.params = compression::ZeroParams{};
  return block;
}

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
      if (slot && (slot->leased || slot->retiring)) {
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
  // 分配器工作区 pinned 镜像(meta/staging 的宿主侧)与外部登记同账本:
  // 物理上是已分配的 pinned 容量,此后任何 Host 准入都必须看见它。
  usage.external_bytes =
      external_host_bytes() + allocator_pinned_host_bytes() + host_reservation_total_;
  usage.metadata_bytes = metadata_bytes();
  return usage;
}

std::uint64_t MemoryManager::allocator_pinned_host_bytes() const {
  std::uint64_t total = 0;
  for (const auto& [device_id, allocator] : device_allocators_) {
    (void)device_id;
    total += allocator->pinned_host_bytes();
  }
  return total;
}

std::uint64_t MemoryManager::metadata_bytes() const {
  // Include every live source/candidate/result set and ordered-map node links.
  std::uint64_t total = sets_.size() * (sizeof(Set) + sizeof(std::uint64_t) + 4 * sizeof(void*));
  for (const auto& entry : sets_) {
    const auto& set = entry.second;
    total += (set.blocks.size() + set.zero_views.size()) * kBlockMetaOverheadBytes;
    total += set.zeros.bytes();
  }
  return total;
}

void MemoryManager::enable_zero_directory(std::uint64_t set_id, std::uint32_t amps) {
  auto& set = sets_.at(set_id);
  if (!amps || !set.blocks.empty() || set.zeros.size())
    throw_invalid("zero directory requires an empty storage set");
  set.zero_amps = amps;
}

void MemoryManager::install_zero_group(std::uint64_t set_id, const BlockGroupIterator& it,
                                       std::uint64_t group) {
  auto& set = sets_.at(set_id);
  if (!set.zero_amps || set.zero_amps != it.layout().block_amplitudes())
    throw_invalid("zero group requires a compatible directory");
  // Publication is append-only. A duplicate is a fatal protocol error, just
  // like a failed allocation during ordinary per-block candidate publication.
  auto next = set.blocks.lower_bound(it.block_id(group, 0));
  it.for_each_word(group, [&](std::uint64_t word, std::uint64_t mask) {
    if (next != set.blocks.end() && (next->first >> 6) < word)
      next = set.blocks.lower_bound(word << 6);
    while (next != set.blocks.end() && (next->first >> 6) == word) {
      if ((mask >> (next->first & 63)) & 1u)
        throw_invalid("zero group overlaps an existing block");
      ++next;
    }
    if (!set.zeros.insert_word(word, mask))
      throw_invalid("zero group already published");
  });
  if constexpr (kContractChecks || kProfiling) note_host_transient();
}

void MemoryManager::discard_zero_remainder(std::uint64_t set_id, std::uint64_t expected) {
  auto& set = sets_.at(set_id);
  if (!set.blocks.empty() || set.zeros.size() != expected || set.payload_bytes)
    throw_invalid("unconsumed source differs from deferred zero groups");
  set.zero_views.clear();
  set.zeros = {};
}

bool MemoryManager::has_block(std::uint64_t set_id, BlockId id) const noexcept {
  const auto found = sets_.find(set_id);
  if (found == sets_.end()) return false;
  const auto& set = found->second;
  return set.zeros.contains(id) || set.blocks.count(id);
}

void MemoryManager::install_block(std::uint64_t set_id,
                                  compression::CompressedBlock&& block) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  Set& set = set_it->second;
  const BlockId id = block.id;
  if (set.zero_amps && compression::is_canonical_zero(block, set.zero_amps)) {
    // Allocate first: failure must not remove a previous payload or lease.
    if (!set.zeros.insert(id)) return;
    const auto old = set.blocks.find(id);
    if (old != set.blocks.end()) {
      set.payload_bytes -= old->second.meta.payload_len;
      set.blocks.erase(old);
    }
    if constexpr (kContractChecks || kProfiling) note_host_transient();
    return;
  }
  auto [it, inserted] = set.blocks.try_emplace(id, std::move(block));
  if (set.zeros.erase(id)) set.zero_views.erase(id);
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

void MemoryManager::install_block_once(std::uint64_t set_id,
                                       compression::CompressedBlock&& block) {
  if (has_block(set_id, block.id)) {
    throw_invalid("block " + std::to_string(block.id) +
                  " already published in this storage set");
  }
  install_block(set_id, std::move(block));
}

void MemoryManager::install_block_replace(std::uint64_t set_id,
                                          compression::CompressedBlock&& block) {
  if (!has_block(set_id, block.id)) {
    throw_invalid("block " + std::to_string(block.id) +
                  " does not exist for replacement in this storage set");
  }
  install_block(set_id, std::move(block));
}

const compression::CompressedBlock* MemoryManager::find_block(std::uint64_t set_id,
                                                              BlockId id) const {
  const auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    return nullptr;
  }
  const auto& set = set_it->second;
  if (set.zeros.contains(id)) {
    auto [view, inserted] = set.zero_views.try_emplace(id);
    if (inserted) {
      view->second = make_zero(id, set.zero_amps);
      note_host_transient();
    }
    return &view->second;
  }
  const auto it = set.blocks.find(id);
  return it == set.blocks.end() ? nullptr : &it->second;
}

std::uint64_t MemoryManager::block_count(std::uint64_t set_id) const {
  const auto set_it = sets_.find(set_id);
  return set_it == sets_.end() ? 0 : set_it->second.blocks.size() + set_it->second.zeros.size();
}

void MemoryManager::remove_block(std::uint64_t set_id, BlockId id) {
  auto set_it = sets_.find(set_id);
  if (set_it == sets_.end()) {
    throw_invalid("storage set " + std::to_string(set_id) + " does not exist");
  }
  Set& set = set_it->second;
  if (set.zeros.erase(id)) {
    set.zero_views.erase(id);
    return;
  }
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
  const auto& set = set_it->second;
  auto it = set.blocks.begin();
  // The callback borrows a zero only for the call. read_held uses a separate
  // stable cache, so a nested lookup cannot disturb this sorted merge.
  auto zero = make_zero(0, set.zero_amps);
  set.zeros.each([&](BlockId id) {
    while (it != set.blocks.end() && it->first < id) {
      fn(it->first, it->second);
      ++it;
    }
    zero.id = id;
    fn(id, zero);
  });
  for (; it != set.blocks.end(); ++it) fn(it->first, it->second);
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
  if (!slot.leased && !slot.retiring) {
    throw_invalid("buffer handle slot " + std::to_string(handle.slot) + " is not leased");
  }
  return slot;
}

// 一级选槽规则的容量上界:Host 层为无界 best-fit —— 允许复用任意
// 不小于需求的空闲槽(lower_bound 天然优先最小命中);设备层受限
// best-fit —— 一级允许复用至多 2× 需求容量的空闲槽。设备层二级规则
// (见 borrow_device_slot):一级落空且新物理将突破预算时,复用任意
// 已入账的足够大空闲槽(零新增物理)—— 准入按 Raw 容量计价认可的
// 槽位在按压缩后实际长度分配时由此兑现,不回落 Host。此前 Host 恒
// 精确匹配与准入按 Raw 容量计价、设备层二级缺失相分叉:Raw 大槽无法
// 复用时新分配或 Host 溢出叠加在空闲保留之上,峰值超预算而准入通过。
std::uint64_t MemoryManager::match_upper_bound(MemoryTier tier,
                                               std::uint64_t capacity) {
  if (tier == MemoryTier::kHost) {
    return (std::numeric_limits<std::uint64_t>::max)();
  }
  return capacity > (std::numeric_limits<std::uint64_t>::max)() / 2
             ? (std::numeric_limits<std::uint64_t>::max)()
             : capacity * 2;
}

MemoryManager::Slot* MemoryManager::FreeBin::first_candidate() const noexcept {
  // A last release can make a previously eligible page idle. Skip such a
  // prefix lazily, once per bin, without caching device or generation tests.
  while (candidate && candidate->page && !candidate->page->leased)
    candidate = candidate->next;
  return candidate;
}

void MemoryManager::Slot::enqueue() noexcept {
  auto& queue = bin->second;
  if (!fresh) {
    prev = nullptr;
    next = queue.first;
    if (next) next->prev = this;
    else queue.last = this;
    queue.first = this;
    if (!page || page->leased) queue.candidate = this;
  } else {
    // New page segments are queued before the first lease is published.
    if (!queue.candidate) queue.candidate = this;
    prev = queue.last;
    next = nullptr;
    if (prev) prev->next = this;
    else queue.first = this;
    queue.last = this;
  }
}

void MemoryManager::Slot::unlink() noexcept {
  auto& queue = bin->second;
  if (queue.candidate == this) queue.candidate = next;
  if (prev) prev->next = next;
  else queue.first = next;
  if (next) next->prev = prev;
  else queue.last = prev;
  prev = next = nullptr;
}

bool MemoryManager::tier1_device_eligible(const Slot& slot, std::uint64_t capacity,
                                          int device_id, bool skip_pageless) noexcept {
  // 未发布页(无租约成员)段不借用:借用一槽会钉住整页并销毁其可回收字节;
  // 超预算时无页单槽经回收变现,不在此路重复计价。
  if (slot.page && slot.page->leased == 0) return false;
  if (skip_pageless && !slot.page) return false;
  return slot.reusable(capacity, device_id);
}

bool MemoryManager::tier2_budget_allows(const DeviceUsage& usage,
                                        std::uint64_t capacity) noexcept {
  return usage.occupied_bytes <= usage.budget_bytes &&
         usage.room_bytes() < capacity;
}

MemoryManager::Slot* MemoryManager::compatible(
    const FreeList& list, std::uint64_t capacity, std::uint64_t upper, int device_id) {
  for (auto it = list.lower_bound(capacity); it != list.end() && it->first <= upper; ++it) {
    auto* start = device_id >= 0 ? it->second.first_candidate() : it->second.first;
    for (auto* slot = start; slot; slot = slot->next) {
      if (it->first > capacity && slot->fresh) break;
      const bool ok = device_id >= 0
                          ? tier1_device_eligible(*slot, capacity, device_id)
                          : slot->reusable(capacity, device_id);
      if (ok) return slot;
    }
  }
  return nullptr;
}

BufferHandle MemoryManager::borrow_found(Slot& slot, MemoryTier tier) {
  slot.unlink();
  if (!slot.fresh) slot.generation = *detail::next_generation(slot.generation);
  if (tier == MemoryTier::kDevice) {
    ++device_reuse_hits_;
  } else if constexpr (kProfiling) {
    ++host_reuse_hits_;
  }
  note_idle_gone(slot);
  return activate(slot);
}

BufferHandle MemoryManager::borrow(MemoryTier tier, std::uint64_t capacity, int device_id,
                                   std::uint64_t upper) {
  auto& list = tier == MemoryTier::kHost ? host_free_ : device_free_;
  auto* found = compatible(list, capacity, upper,
                           tier == MemoryTier::kHost ? -1 : device_id);
  return found ? borrow_found(*found, tier) : BufferHandle{};
}

bool MemoryManager::tier2_eligible(const Slot& slot, std::uint64_t capacity,
                                   std::uint64_t upper1, int device_id) noexcept {
  // 严格保持二级借用槽位侧全部条件:代际有效、设备匹配、容量满足、非退场/无读租约、
  // 排除一级槽、所在页仍有租约成员(不可整页回收的已入账空间);第 7 项预算条件由
  // tier2_budget_allows 在调用点判定。
  if (!slot.generation || slot.read_leases != 0 || slot.retiring || slot.is_free_failed() ||
      slot.capacity < capacity || (device_id >= 0 && slot.device_id != device_id)) {
    return false;
  }
  // 一级槽不重复计入二级(真实分配中一级落空后不存在此类槽;准入模拟
  // 中一级已消费的槽由此排除,避免同一物理容量计价两次)。
  if (slot.capacity <= upper1 && slot.reusable(capacity, device_id)) return false;
  // 仅不可回收空间:所在页仍有租约成员。无页单槽/无租约整页均可整体
  // 回收,其字节只能经回收变现(同一容量不得两路计价)。
  return slot.page && slot.page->leased > 0;
}

MemoryManager::Slot* MemoryManager::compatible_tier2(const FreeList& list,
                                                     std::uint64_t capacity,
                                                     int device_id) {
  const std::uint64_t upper1 = match_upper_bound(MemoryTier::kDevice, capacity);
  for (auto it = list.lower_bound(capacity); it != list.end(); ++it) {
    for (auto* slot = it->second.first; slot; slot = slot->next) {
      if (tier2_eligible(*slot, capacity, upper1, device_id)) return slot;
    }
  }
  return nullptr;
}

MemoryManager::Slot* MemoryManager::find_borrowable_device_slot(
    std::uint64_t capacity, int device_id, const DeviceUsage& usage) const {
  if (usage.occupied_bytes > usage.budget_bytes) return nullptr;
  if (auto* found = compatible(device_free_, capacity,
                               match_upper_bound(MemoryTier::kDevice, capacity),
                               device_id)) {
    return found;
  }
  if (tier2_budget_allows(usage, capacity)) {
    // 新物理必突破预算:复用不可回收页内的已入账空闲槽(含从未租出的
    // fresh 成员,零新增);可回收大槽不走此路,由回收流程变现。
    return compatible_tier2(device_free_, capacity, device_id);
  }
  return nullptr;
}

BufferHandle MemoryManager::borrow_device_slot(std::uint64_t capacity, int device_id,
                                               const DeviceUsage& usage) {
  auto* found = find_borrowable_device_slot(capacity, device_id, usage);
  return found ? borrow_found(*found, MemoryTier::kDevice) : BufferHandle{};
}

BufferHandle MemoryManager::borrow_or_allocate_device(std::uint64_t len,
                                                      std::uint64_t capacity,
                                                      int device_id,
                                                      std::uint64_t user_budget_mb) {
  if (auto handle = borrow_device_slot(capacity, device_id,
                                       device_usage(device_id, user_budget_mb));
      !handle.null()) {
    return handle;
  }
  return allocate_payload(len, MemoryTier::kDevice, device_id);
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

void MemoryManager::note_host_transient() const {
  if constexpr (kContractChecks || kProfiling) {
    // O(1) counters + metadata estimate over the (few) storage sets; no
    // per-block table scan.
    const std::uint64_t external = external_host_total_ + allocator_pinned_host_bytes();
    const std::uint64_t metadata = metadata_bytes();
    // Physical peak excludes unfulfilled reservations; the committed peak
    // (and the legacy transient peak used for budget checks) includes them.
    const std::uint64_t physical = host_counters_.in_use + external + metadata;
    const std::uint64_t committed = physical + host_reservation_total_;
    host_transient_peak_bytes_ = std::max(host_transient_peak_bytes_, committed);
    host_peak_bytes_ = std::max(host_peak_bytes_, physical + host_counters_.idle);
    host_committed_peak_bytes_ =
        std::max(host_committed_peak_bytes_, committed + host_counters_.idle);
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
  auto& counters = counters_for(slot);
  counters.idle -= slot.capacity;
  if (slot.is_free_failed()) counters.free_failed -= slot.capacity;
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
  const auto now = clock_();
  DeviceFreeSample& sample = device_free_cache_[device_id];
  if (!sample.sampled ||
      std::chrono::duration_cast<std::chrono::milliseconds>(now - sample.sampled_at)
              .count() >= 1000) {
    sample.free_bytes = allocator->free_bytes();
    sample.sampled_at = now;
    sample.pool_delta = 0;
    sample.scratch_bytes = allocator->scratch_bytes();
    sample.sampled = true;
  }
  // 工作区增长同样消耗物理空闲:以采样时点的 scratch 为基准校正
  // (与 pool_delta 同式;工作区只增不减,替换分配器会整条失效重采)。
  const std::int64_t scratch_delta =
      static_cast<std::int64_t>(allocator->scratch_bytes()) -
      static_cast<std::int64_t>(sample.scratch_bytes);
  const std::int64_t adjusted =
      static_cast<std::int64_t>(sample.free_bytes) - sample.pool_delta - scratch_delta;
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
      if constexpr (kProfiling) ++host_pool_allocs_;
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
  auto handle = borrow(tier, capacity, device_id, match_upper_bound(tier, capacity));
  return handle.null() ? activate(create_slot(tier, capacity, device_id)) : handle;
}

void MemoryManager::finish_slot_release(Slot& slot) {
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

void MemoryManager::release_payload(const BufferHandle& handle) {
  Slot& slot = leased_slot(handle);
  if (!slot.leased) {
    throw_invalid("release_payload: payload lease already released (slot " +
                  std::to_string(handle.slot) + ")");
  }
  slot.leased = false;
  if (slot.read_leases > 0) {
    // 只读租约存活:物理槽转 retiring(仍计 reserved_in_use、不进空闲链、
    // 代次不推进),待最后一个读租约释放时 finish_slot_release。
    slot.retiring = true;
    counters_for(slot).retiring += slot.capacity;
    return;
  }
  finish_slot_release(slot);
}

void MemoryManager::acquire_read_lease(const BufferHandle& handle) {
  Slot& slot = leased_slot(handle);
  if (!slot.leased) {
    throw_invalid("acquire_read_lease: payload lease already released (slot " +
                  std::to_string(handle.slot) + ")");
  }
  ++slot.read_leases;
  ++active_read_leases_;
}

void MemoryManager::release_read_lease(const BufferHandle& handle) {
  Slot& slot = leased_slot(handle);
  if (slot.read_leases == 0) {
    throw_invalid("release_read_lease: no active read lease (slot " +
                  std::to_string(handle.slot) + ")");
  }
  --slot.read_leases;
  --active_read_leases_;
  if (slot.read_leases == 0 && slot.retiring) {
    slot.retiring = false;
    counters_for(slot).retiring -= slot.capacity;
    finish_slot_release(slot);
  }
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
  Slot& slot = leased_host_slot(handle, len, "write");
  if (slot.read_leases > 0) {
    throw_invalid("host_write rejected: active read lease on slot " +
                  std::to_string(handle.slot));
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
    if (block.meta.payload_len != 0)
      acc.rounded_bytes += round_capacity(block.meta.payload_len);
  }
  return acc;
}

Accounting MemoryManager::global_accounting(MemoryTier tier) const {
  Accounting acc;
  for (const auto& [set_id, set] : sets_) {
    for (const auto& [id, block] : set.blocks) {
      if (block.payload.tier == tier) {
        acc.payload_bytes += block.meta.payload_len;
        if (block.meta.payload_len != 0)
          acc.rounded_bytes += round_capacity(block.meta.payload_len);
      }
    }
  }
  if (tier == MemoryTier::kHost) {
    acc.reserved_in_use = host_counters_.in_use - host_counters_.retiring;
    acc.reserved_idle_retained = host_counters_.idle;
    acc.retiring_bytes = host_counters_.retiring;
    acc.idle_reclaimable_bytes = host_counters_.idle;
  } else {
    for (const auto& [dev, counters] : device_counters_) {
      acc.reserved_in_use += counters.in_use - counters.retiring;
      acc.reserved_idle_retained += counters.idle;
      acc.retiring_bytes += counters.retiring;
      acc.idle_reclaimable_bytes += counters.idle - counters.pinned - counters.free_failed;
      acc.idle_reusable_only_bytes += counters.pinned;
      acc.idle_free_failed_bytes += counters.free_failed;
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

std::uint64_t MemoryManager::host_peak_bytes() const {
  return host_peak_bytes_;
}

std::uint64_t MemoryManager::host_committed_peak_bytes() const {
  return host_committed_peak_bytes_;
}

void MemoryManager::reset_host_transient_peak() {
  host_returned_baseline_ = host_returned_bytes_;
  device_returned_baseline_ = device_returned_bytes_;
  if constexpr (kContractChecks || kProfiling) {
    host_transient_peak_bytes_ = 0;
    host_peak_bytes_ = 0;
    host_committed_peak_bytes_ = 0;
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
  if (!target) return 0;
  const auto it = device_counters_.find(device_id);
  // Even when every idle byte is marked free-failed, an explicit reclaim
  // retries the underlying free (the failure may have been transient);
  // until one succeeds those bytes stay out of reclaimable room.
  if (it == device_counters_.end() || it->second.idle == 0) return 0;
  return reclaim(false, true, device_id, target);
}

std::uint64_t MemoryManager::reclaim_device_after_stage(int device_id) {
  const auto it = device_counters_.find(device_id);
  if (it == device_counters_.end()) return 0;
  const std::uint64_t live_bytes = it->second.in_use;
  const std::uint64_t freeable = reclaimable_bytes(device_id);
  const std::uint64_t high = std::max<std::uint64_t>(64u << 20, live_bytes / 4);
  const std::uint64_t low = std::max<std::uint64_t>(16u << 20, live_bytes / 8);
  if (freeable <= high) return 0;
  return reclaim_device_idle(device_id, freeable - low);
}

std::uint64_t MemoryManager::reclaim_host_idle(std::uint64_t target) {
  if (!target || !host_counters_.idle) return 0;
  return reclaim(true, false, -1, target);
}

std::uint64_t MemoryManager::returned_bytes(MemoryTier tier) const noexcept {
  return tier == MemoryTier::kHost ? host_returned_bytes_ : device_returned_bytes_;
}

std::uint64_t MemoryManager::run_returned_bytes(MemoryTier tier) const noexcept {
  return tier == MemoryTier::kHost ? host_returned_bytes_ - host_returned_baseline_
                                   : device_returned_bytes_ - device_returned_baseline_;
}

void MemoryManager::invalidate_device_free_cache(int device_id) {
  device_free_cache_.erase(device_id);
}

void MemoryManager::destroy_slot(Slot& slot) noexcept {
  const auto index = slot.index;
  if (slot.generation) free_slot_indices_.push_back({index, slot.generation});
  note_idle_gone(slot);
  const bool on_host = slot.tier == MemoryTier::kHost;
  if (on_host) {
    delete[] slot.host;
    host_returned_bytes_ += slot.capacity;
  }
  slot.unlink();
  if (--slot.bin->second.owners == 0)
    (on_host ? host_free_ : device_free_).erase(slot.bin);
  slots_[index].reset();
}

std::uint64_t MemoryManager::reclaim_host_slots(std::uint64_t target) {
  std::uint64_t returned = 0;
  for (auto it = host_free_.empty() ? host_free_.end() : std::prev(host_free_.end());
       returned < target && !host_free_.empty();) {
    const bool has_predecessor = it != host_free_.begin();
    auto predecessor = it;
    if (has_predecessor) --predecessor;
    for (Slot* slot = it->second.last; slot && returned < target;) {
      Slot* next_slot = slot->prev;
      reserve_reclaim_indices(1);
      returned += slot->capacity;
      destroy_slot(*slot);
      slot = next_slot;
    }
    if (!has_predecessor) break;
    it = predecessor;
  }
  return returned;
}

std::uint64_t MemoryManager::release_device_allocation(Slot& slot, std::uint64_t epoch) {
  const bool is_page = slot.page != nullptr;
  const std::size_t member_count = is_page ? slot.page->members.size() : std::size_t{1};
  const std::uint64_t bytes = slot.capacity * member_count;
  void* ptr = slot.device;
  DeviceAllocator* allocator = device_allocator(slot.device_id);
  (void)device_free_cache_[slot.device_id];
  reserve_reclaim_indices(member_count);
  if (!allocator->deallocate(ptr)) {
    const bool was_failed = slot.is_free_failed();
    if (is_page) {
      for (auto* member : slot.page->members) member->free_failed_epoch = epoch;
    } else {
      slot.free_failed_epoch = epoch;
    }
    if (!was_failed) counters_for(slot).free_failed += bytes;
    return 0;
  }
  std::array<Slot*, kMaxPacketSlots> members{};
  std::size_t member_total = 0;
  if (is_page) {
    for (auto* member : slot.page->members) members[member_total++] = member;
  } else {
    members[member_total++] = &slot;
  }
  device_free_cache_[slot.device_id].pool_delta -= static_cast<std::int64_t>(bytes);
  device_returned_bytes_ += bytes;
  for (std::size_t i = 0; i < member_total; ++i) destroy_slot(*members[i]);
  return bytes;
}

std::uint64_t MemoryManager::reclaim_device_pass(int device_id, std::uint64_t target,
                                                 bool retry_failed, std::uint64_t epoch) {
  std::uint64_t returned = 0;
  for (auto it = device_free_.empty() ? device_free_.end() : std::prev(device_free_.end());
       returned < target && !device_free_.empty();) {
    const bool has_predecessor = it != device_free_.begin();
    auto predecessor = it;
    if (has_predecessor) --predecessor;
    for (Slot* slot = it->second.last; slot && returned < target;) {
      Slot* next_slot = slot->prev;
      const bool phase_match =
          retry_failed ? (slot->free_failed_epoch != 0 && slot->free_failed_epoch < epoch)
                       : (slot->free_failed_epoch == 0);
      if (slot->segment || (device_id >= 0 && slot->device_id != device_id) ||
          (slot->page && slot->page->leased) || !phase_match) {
        slot = next_slot;
        continue;
      }
      // Advance past siblings in the same page before release_device_allocation
      // destroys them so `next_slot` stays valid without rescanning the bin.
      if (slot->page) {
        const DevicePage* page = slot->page.get();
        while (next_slot && next_slot->page.get() == page) {
          next_slot = next_slot->prev;
        }
      }
      returned += release_device_allocation(*slot, epoch);
      slot = next_slot;
    }
    if (!has_predecessor) break;
    it = predecessor;
  }
  return returned;
}

std::uint64_t MemoryManager::reclaim(bool host, bool device, int device_id, std::uint64_t target) {
  // Stream whole allocations in place, largest first, stopping once target
  // is actually returned. Normal device allocations run before retries of
  // previously failed frees (an allocation that fails in this call is not
  // immediately retried in the same call).
  std::uint64_t returned_device = 0;
  if (device && target > 0) {
    const std::uint64_t epoch = ++reclaim_epoch_;
    returned_device = reclaim_device_pass(device_id, target, false, epoch);
    if (returned_device < target) {
      returned_device +=
          reclaim_device_pass(device_id, target - returned_device, true, epoch);
    }
  }
  const std::uint64_t returned_host = host && target > 0 ? reclaim_host_slots(target) : 0;
  return returned_device + returned_host;
}

void MemoryManager::attach_device_allocator(int device_id,
                                            std::unique_ptr<DeviceAllocator> allocator) {
  if (allocator == nullptr) {
    throw_invalid("cannot attach null device allocator for device " + std::to_string(device_id));
  }
  // 工作区扩容点复核同一预算上界(峰值增量):分配器不自带预算参数,
  // 经本钩子向管理器查询,保证 meta/staging 增长不突破用户预算。
  allocator->install_scratch_hooks(
      [this, device_id](std::uint64_t device_growth, std::uint64_t host_growth,
                        const ScratchBudget& budget) {
        return device_scratch_admits(device_id, device_growth, host_growth, budget);
      },
      [this]() { note_host_transient(); });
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
  if (it == device_counters_.end()) return 0;
  if constexpr (kContractChecks) {
    // Pinned and free-failed are disjoint subsets of idle by construction:
    // a failed allocation can never be borrowed, hence never pinned.
    if (it->second.idle < it->second.pinned + it->second.free_failed) {
      std::fprintf(stderr,
                   "compqsim: memory: device %d idle classification overlap "
                   "(idle %llu pinned %llu free_failed %llu)\n",
                   device_id, static_cast<unsigned long long>(it->second.idle),
                   static_cast<unsigned long long>(it->second.pinned),
                   static_cast<unsigned long long>(it->second.free_failed));
      std::abort();
    }
  }
  return it->second.idle - it->second.pinned - it->second.free_failed;
}

std::uint64_t MemoryManager::device_external_bytes(int device_id) const {
  const auto it = external_device_totals_.find(device_id);
  return it == external_device_totals_.end() ? 0 : it->second;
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
  m.device_returned_bytes = device_returned_bytes_;
  const auto counters = [&](int dev) {
    const auto it = device_counters_.find(dev);
    if (it == device_counters_.end()) {
      return;
    }
    const std::uint64_t retained = it->second.in_use + it->second.idle;
    m.device_retained_now_bytes = std::max(m.device_retained_now_bytes, retained);
    m.device_idle_reclaimable_bytes +=
        it->second.idle - it->second.pinned - it->second.free_failed;
    m.device_idle_reusable_only_bytes += it->second.pinned;
    m.device_idle_free_failed_bytes += it->second.free_failed;
    m.device_retiring_bytes += it->second.retiring;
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
  // O(1):增量计数 + 外部登记汇总 + 分配器会话级工作区(逐槽扫描在
  // 分配热路径上不可接受;scratch_bytes 是分配器自有容量计数)。
  const auto it = device_counters_.find(device_id);
  std::uint64_t bytes =
      it == device_counters_.end() ? 0 : (it->second.in_use + it->second.idle);
  bytes += device_external_bytes(device_id);
  if (const auto* allocator = device_allocator(device_id))
    bytes += allocator->scratch_bytes();
  return bytes;
}

std::uint64_t MemoryManager::device_budget_bytes(int device_id,
                                                 std::uint64_t user_budget_mb) const {
  const DeviceAllocator* allocator = device_allocator(device_id);
  if (allocator == nullptr) {
    throw_invalid("no device allocator attached for device " + std::to_string(device_id));
  }
  // 只读查询:无任何状态写入(预算由调用方逐次显式传入)。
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
  const auto usage = device_usage(device_id, user_budget_mb);
  if (usage.occupied_bytes > usage.budget_bytes) return false;
  if (demand_bytes == 0) return true;
  // 与 borrow_device_slot 共享唯一选槽判据(find_borrowable_device_slot):
  // 无可借槽则按取整后容量计价新增物理空间。
  const std::uint64_t demand_capacity = round_capacity(demand_bytes);
  if (find_borrowable_device_slot(demand_capacity, device_id, usage) != nullptr) {
    return true;
  }
  return usage.room_bytes() >= demand_capacity;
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
    for (auto* slot = it->second.first; slot; slot = slot->next) {
      const bool ok = tier == MemoryTier::kDevice
                          ? tier1_device_eligible(*slot, capacity, device_id)
                          : slot->reusable(capacity, -1);
      if (ok) ++count;
    }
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
  // Over quota, try_allocate_device reclaims all complete idle pages and
  // pageless single slots before borrowing. In-use pages survive: their free
  // slots remain reusable (tier1/tier2) while reclaimed bytes feed room_now().
  const bool over_budget = occupied > budget;
  if (occupied - reclaimable > budget) return 0;
  // 顺序模拟(与逐块实际分配同序,单游标提前结束,不预扫/预分配):
  // 每块依次走一级槽 → 余量足够则新物理(可回收字节经回收变现计入
  // 余量)→ 余量不足则二级非回收槽;新物理与页钉住同步更新模拟余量。
  std::uint64_t new_bytes = 0;
  const std::uint64_t free_cached = user_budget_mb ? 0 : cached_device_free(device_id);
  const auto room_now = [&]() -> std::uint64_t {
    if (user_budget_mb) {
      const std::uint64_t effective = occupied - reclaimable + new_bytes;
      return budget > effective ? budget - effective : 0;
    }
    const std::int64_t free_sim = static_cast<std::int64_t>(free_cached) +
                                  static_cast<std::int64_t>(reclaimable) -
                                  static_cast<std::int64_t>(new_bytes);
    return physical_room(free_sim > 0 ? static_cast<std::uint64_t>(free_sim) : 0,
                         device_total_cache_.at(device_id));
  };
  auto it1 = device_free_.lower_bound(capacity);
  Slot* cur1 = it1 == device_free_.end() ? nullptr : it1->second.first;
  auto it2 = device_free_.lower_bound(capacity);
  Slot* cur2 = it2 == device_free_.end() ? nullptr : it2->second.first;
  std::uint64_t reused = 0;
  for (std::uint64_t block = 0; block < limit; ++block) {
    const Slot* tier1 = nullptr;
    while (it1 != device_free_.end() && it1->first <= upper && tier1 == nullptr) {
      while (cur1 != nullptr) {
        Slot* slot = cur1;
        cur1 = cur1->next;
        if (tier1_device_eligible(*slot, capacity, device_id, over_budget)) {
          tier1 = slot;
          break;
        }
      }
      if (tier1 == nullptr) {
        ++it1;
        cur1 = it1 == device_free_.end() ? nullptr : it1->second.first;
      }
    }
    if (tier1 != nullptr) {
      // 无页单槽借用即从可回收中扣除该槽;已钉住页成员无回收变化。
      // (tier1 永不返回 free_failed 槽:reusable() 已排除。)
      if (!tier1->page) reclaimable -= tier1->capacity;
      ++reused;
      continue;
    }
    // 二级准入与单块路径共用 tier2_budget_allows:以 room_now() 为唯一
    // 余量构造模拟快照(占用项为 0;不超预算前缀已由开头判定保证)。
    DeviceUsage simulated;
    simulated.budget_bytes = room_now();
    if (!tier2_budget_allows(simulated, capacity)) {
      new_bytes += capacity;
      ++reused;
      continue;
    }
    const Slot* tier2 = nullptr;
    while (it2 != device_free_.end() && tier2 == nullptr) {
      while (cur2 != nullptr) {
        Slot* slot = cur2;
        cur2 = cur2->next;
        if (tier2_eligible(*slot, capacity, upper, device_id)) {
          tier2 = slot;
          break;
        }
      }
      if (tier2 == nullptr) {
        ++it2;
        cur2 = it2 == device_free_.end() ? nullptr : it2->second.first;
      }
    }
    if (tier2 == nullptr) break;
    ++reused;  // 二级槽所在页必被租约钉住,无回收量变化
  }
  return reused;
}

BufferHandle MemoryManager::try_allocate_device(std::uint64_t len, int device_id,
                                                std::uint64_t user_budget_mb,
                                                std::size_t remaining) {
  if (!device_allocator(device_id)) return {};
  const auto capacity = round_capacity(len);
  // Borrowing an idle slot needs no new physical headroom. Two-tier rule:
  // preferred [cap,2cap] always; oversized already-counted slots only when
  // new physical capacity would breach the budget (see borrow_device_slot).
  if (user_budget_mb == 0) {
    // Under automatic budgeting, budget = occupied + available >= occupied,
    // so Tier-1 reuse never violates the budget and skips device_usage/clock.
    if (auto handle = borrow(MemoryTier::kDevice, capacity, device_id,
                             match_upper_bound(MemoryTier::kDevice, capacity));
        !handle.null()) {
      return handle;
    }
  }
  if (auto handle = borrow_device_slot(capacity, device_id,
                                        device_usage(device_id, user_budget_mb));
      !handle.null()) {
    return handle;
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
    if (need_reclaim) {
      // 回收后完整重走选槽:与 OOM 重试共用 borrow_or_allocate_device,
      // 确保二级非回收槽经 borrow_device_slot 兑现,不旁路申请新物理显存。
      return borrow_or_allocate_device(len, capacity, device_id, user_budget_mb);
    }
    // Never speculate near the device limit. One page is at most 2 MiB.
    std::size_t count = 1;
    if (remaining > 1 && capacity <= (512u << 10) &&
        usage.room_bytes() >= (128u << 20))
      count = std::min<std::size_t>({remaining, kMaxPacketSlots, (2u << 20) / capacity});
    // Only replace a new multi-slot allocation that already fits with
    // ample headroom. Ordinary borrowing and low-budget admission still
    // treat a completely idle page as reclaimable, never as both credits.
    if (count > 1) {
      const auto bin = device_free_.find(capacity);
      if (bin != device_free_.end()) {
        for (auto* slot = bin->second.first; slot; slot = slot->next) {
          const auto& page = slot->page;
          if (!page || page->leased || page->members.size() != count ||
              !slot->reusable(capacity, device_id)) continue;
          // A retired generation must not reduce the usable page size.
          if (std::all_of(page->members.begin(), page->members.end(),
                          [&](const Slot* s) { return s->reusable(capacity, device_id); })) {
            auto handle = borrow_found(*slot, MemoryTier::kDevice);
            // Reactivation makes siblings in the skipped prefix eligible again.
            bin->second.candidate = bin->second.first;
            return handle;
          }
        }
      }
    }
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
      BufferHandle handle =
          borrow_or_allocate_device(len, capacity, device_id, user_budget_mb);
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

void MemoryManager::debug_fail_external_device_ledger_allocation_for_test(int step) {
  external_device_allocation_failure_ = step;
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
  if (slot.read_leases > 0) {
    throw_invalid("device_write rejected: active read lease on slot " +
                  std::to_string(handle.slot));
  }
  return slot.device;
}

int MemoryManager::device_id_of(const BufferHandle& handle) const {
  const Slot& slot = leased_slot(handle);
  if (slot.tier != MemoryTier::kDevice) {
    throw_invalid("device_id_of on non-device buffer");
  }
  return slot.device_id;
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
  if (slot.read_leases > 0) {
    throw_invalid("demote_block rejected: active read lease on block " +
                  std::to_string(id));
  }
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

void MemoryManager::install_clock_for_test(
    std::function<std::chrono::steady_clock::time_point()> clock) {
  clock_ = std::move(clock);
}

void MemoryManager::note_external_device_usage(int device_id, const std::string& key,
                                               std::uint64_t bytes) {
  // Resource teardown also clears this entry, so lookups must not allocate.
  const auto it = external_device_.find(ExternalDeviceKeyLess::KeyView{device_id, key});
  const std::uint64_t previous = it == external_device_.end() ? 0 : it->second;
  if (bytes == 0) {
    if (it == external_device_.end()) return;
    external_device_.erase(it);
    const auto total_it = external_device_totals_.find(device_id);
    if constexpr (kContractChecks) {
      if (total_it == external_device_totals_.end() || total_it->second < previous) {
        std::fprintf(stderr,
                     "compqsim: memory: external device ledger underflow on clear "
                     "(device %d, previous %llu)\n",
                     device_id, static_cast<unsigned long long>(previous));
        std::abort();
      }
    }
    total_it->second -= previous;
  } else {
    // Ensure the summary entry exists before committing the detail record:
    // a failed summary allocation must not leave detail without a total, and
    // later updates must not allocate after the detail insert succeeded.
    if (external_device_allocation_failure_ == 0) {
      external_device_allocation_failure_ = -1;
      throw std::bad_alloc();
    }
    auto [total_it, inserted] = external_device_totals_.try_emplace(device_id, 0);
    (void)inserted;
    if (it == external_device_.end()) {
      if (external_device_allocation_failure_ == 1) {
        external_device_allocation_failure_ = -1;
        throw std::bad_alloc();
      }
      external_device_.emplace(std::make_pair(device_id, key), bytes);
    } else {
      if (it->second == bytes) return;
      it->second = bytes;
    }
    if constexpr (kContractChecks) {
      if (total_it->second < previous) {
        std::fprintf(stderr,
                     "compqsim: memory: external device ledger underflow on update "
                     "(device %d, total %llu, previous %llu)\n",
                     device_id, static_cast<unsigned long long>(total_it->second),
                     static_cast<unsigned long long>(previous));
        std::abort();
      }
    }
    total_it->second = total_it->second - previous + bytes;
  }
  if constexpr (kContractChecks) {
    // Invariant: the per-device summary equals the sum of its detail entries.
    std::uint64_t sum = 0;
    for (const auto& entry : external_device_) {
      if (entry.first.first == device_id) sum += entry.second;
    }
    const auto total_it = external_device_totals_.find(device_id);
    if ((total_it == external_device_totals_.end() && sum != 0) ||
        (total_it != external_device_totals_.end() && total_it->second != sum)) {
      std::fprintf(stderr, "compqsim: memory: external device ledger mismatch (device %d)\n",
                   device_id);
      std::abort();
    }
  }
  // 外部资源变化不经本池,无法用 pool_delta 表达 —— 失效该设备采样,
  // 下一次预算判读强制重采样真实 free。
  device_free_cache_.erase(device_id);
}

void MemoryManager::note_external_host_usage(const std::string& key, std::uint64_t bytes) {
  update_host_charge(key, bytes, 0);
}

std::uint64_t MemoryManager::external_host_bytes() const {
  return external_host_total_;
}

void MemoryManager::update_host_charge(const std::string& key,
                                       std::uint64_t allocated_bytes,
                                       std::uint64_t reserved_bytes) {
  auto it = host_charges_.find(key);
  if (it == host_charges_.end()) {
    // Clearing a charge that was never registered must not allocate (this
    // runs on noexcept teardown paths).
    if (allocated_bytes == 0 && reserved_bytes == 0) return;
    // One owner, one record: the node is inserted before any count changes,
    // so an allocation failure leaves the previous observable state
    // untouched; the field updates below cannot allocate.
    it = host_charges_.try_emplace(key).first;
  }
  const std::uint64_t previous_actual = it->second.allocated;
  const std::uint64_t previous_reserved = it->second.reserved;
  it->second.allocated = allocated_bytes;
  it->second.reserved = reserved_bytes;
  external_host_total_ = external_host_total_ - previous_actual + allocated_bytes;
  host_reservation_total_ = host_reservation_total_ - previous_reserved + reserved_bytes;
  if (allocated_bytes == 0 && reserved_bytes == 0) host_charges_.erase(it);
  note_host_transient();
}

bool MemoryManager::device_scratch_admits(int device_id, std::uint64_t device_growth,
                                          std::uint64_t host_growth,
                                          const ScratchBudget& budget) const {
  if (device_growth > 0 &&
      device_growth > device_usage(device_id, budget.device_mb).room_bytes()) {
    return false;
  }
  if (host_growth > 0 && budget.host_mb != 0) {
    const std::uint64_t host_budget = budget.host_mb << 20;
    const std::uint64_t occupied = host_usage().occupied_bytes();
    if (host_growth > (host_budget > occupied ? host_budget - occupied : 0)) return false;
  }
  return true;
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
