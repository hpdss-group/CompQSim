#include "memory/memory_manager.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

BufferHandle MemoryManager::allocate_payload(std::uint64_t len, MemoryTier tier) {
  if (tier == MemoryTier::kDevice) {
    throw_invalid("device tier not enabled in this build stage");
  }
  const std::uint64_t capacity = round_capacity(len);
  Slot* slot = nullptr;
  const auto free_it = host_free_.find(capacity);
  if (free_it != host_free_.end()) {
    slot = free_it->second;
    host_free_.erase(free_it);
    ++slot->generation;  // 租出推进身份:旧句柄自此失效
  } else {
    auto owned = std::make_unique<Slot>();
    owned->tier = tier;
    owned->host = new std::byte[capacity]();
    owned->capacity = capacity;
    owned->generation = 1;  // 0 保留为空句柄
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
    slot = slots_[index].get();
  }
  slot->leased = true;
  return BufferHandle{slot->index, slot->generation, slot->capacity, slot->tier};
}

void MemoryManager::release_payload(const BufferHandle& handle) {
  Slot& slot = leased_slot(handle);
  slot.leased = false;
  ++slot.generation;  // 归还推进身份:该句柄自此失效(重复释放即陈旧)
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
  Accounting acc;
  for (const auto& [set_id, set] : sets_) {
    acc.payload_bytes += set.payload_bytes;
  }
  for (const auto& slot : slots_) {
    if (!slot || slot->tier != tier) {
      continue;
    }
    if (slot->leased) {
      acc.reserved_in_use += slot->capacity;
    } else if (slot->host != nullptr || slot->device != nullptr) {
      acc.reserved_idle_retained += slot->capacity;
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

std::uint64_t MemoryManager::reclaim_idle() {
  std::uint64_t reclaimed = 0;
  for (auto& [capacity, slot] : host_free_) {
    static_cast<void>(capacity);
    const std::uint32_t index = slot->index;  // Slot 对象即将销毁,先取下标
    reclaimed += slot->capacity;
    delete[] slot->host;
    slots_[index] = nullptr;  // unique_ptr 析构 Slot(此后 slot 指针失效)
    free_slot_indices_.push_back(index);
  }
  host_free_.clear();
  // Device 层空闲回收(②接入设备分配器后生效):同构处理。
  for (auto& [capacity, slot] : device_free_) {
    static_cast<void>(capacity);
    static_cast<void>(slot);  // ① 无设备槽;保留结构
  }
  return reclaimed;
}

void MemoryManager::attach_device_allocator(int device_id,
                                            std::unique_ptr<DeviceAllocator> allocator) {
  device_allocators_[device_id] = std::move(allocator);
}

DeviceAllocator* MemoryManager::device_allocator(int device_id) const {
  const auto it = device_allocators_.find(device_id);
  return it == device_allocators_.end() ? nullptr : it->second.get();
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
  return MemoryManager::instance().host_read(block.payload, block.meta.payload_len);
}

}  // namespace memory
}  // namespace compqsim
