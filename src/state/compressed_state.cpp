#include "state/compressed_state.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

CompressedState::CompressedState(StateLayout layout, std::uint64_t storage_set)
    : CompressedState(std::move(layout), 0, 1, storage_set) {}

CompressedState::CompressedState(StateLayout layout, int shard_rank, int shard_size,
                                 std::uint64_t storage_set)
    : CompressedState(std::move(layout), shard_rank, BlockPlacement::round_robin(shard_size),
                      storage_set) {}

CompressedState::CompressedState(StateLayout layout, int shard_rank, BlockPlacement placement,
                                 std::uint64_t storage_set)
    : layout_(std::move(layout)),
      shard_rank_(shard_rank),
      placement_(std::move(placement)) {
  const int size = placement_.shard_size();
  if (shard_rank < 0 || shard_rank >= size) {
    throw_invalid("CompressedState: shard_rank out of range [0, " +
                  std::to_string(size) + ")");
  }
  auto& manager = memory::MemoryManager::instance();
  if (storage_set == 0) {
    set_ = manager.create_auto_set();
  } else {
    manager.create_set(storage_set);
    set_ = storage_set;
  }
}

CompressedState::~CompressedState() {
  if (set_ != 0) {
    memory::MemoryManager::instance().destroy_set(set_);
    set_ = 0;
  }
}

CompressedState::CompressedState(CompressedState&& other) noexcept
    : layout_(other.layout_),
      shard_rank_(other.shard_rank_),
      placement_(std::move(other.placement_)),
      set_(other.set_) {
  other.set_ = 0;  // 移动后源为空门面:不再销毁集合
}

CompressedState& CompressedState::operator=(CompressedState&& other) noexcept {
  if (this != &other) {
    if (set_ != 0) {
      memory::MemoryManager::instance().destroy_set(set_);
    }
    layout_ = other.layout_;
    shard_rank_ = other.shard_rank_;
    placement_ = std::move(other.placement_);
    set_ = other.set_;
    other.set_ = 0;
  }
  return *this;
}

bool CompressedState::owns(BlockId id) const {
  return placement_.owns(shard_rank_, id);
}

std::uint64_t CompressedState::owned_block_count() const noexcept {
  return placement_.owned_count(shard_rank_, layout_.num_blocks());
}

bool CompressedState::complete() const noexcept {
  return set_ != 0 &&
         memory::MemoryManager::instance().block_count(set_) == owned_block_count();
}

const compression::CompressedBlock& CompressedState::read_block(BlockId id) const {
  if (!owns(id)) {
    throw_invalid("read_block: block " + std::to_string(id) + " owned by rank " +
                  std::to_string(placement_.owner(id)) + ", not this shard (" +
                  std::to_string(shard_rank_) + "/" +
                  std::to_string(placement_.shard_size()) + ")");
  }
  const compression::CompressedBlock* block =
      memory::MemoryManager::instance().find_block(set_, id);
  if (block == nullptr) {
    throw_invalid("read_block: block " + std::to_string(id) + " not published yet");
  }
  return *block;
}

const std::byte* CompressedState::host_materialize(BlockId id) const {
  const compression::CompressedBlock& block = read_block(id);  // 归属/发布校验
  if (block.payload.tier == MemoryTier::kDevice) {
    memory::MemoryManager::instance().demote_block(set_, id);
    return memory::MemoryManager::instance().host_read(
        memory::MemoryManager::instance().find_block(set_, id)->payload,
        block.meta.payload_len);
  }
  return memory::MemoryManager::instance().host_read(block.payload,
                                                     block.meta.payload_len);
}

void CompressedState::replace_block(compression::CompressedBlock&& block) {
  if (!owns(block.id)) {
    throw_invalid("replace_block: block " + std::to_string(block.id) +
                  " owned by rank " + std::to_string(placement_.owner(block.id)) +
                  ", not this shard (" + std::to_string(shard_rank_) + "/" +
                  std::to_string(placement_.shard_size()) + ")");
  }
  memory::MemoryManager::instance().install_block(set_, std::move(block));
}

void CompressedState::note_transient(std::uint64_t pending_bytes) {
  memory::MemoryManager::instance().note_transient(set_, pending_bytes);
}

StorageStats CompressedState::storage_statistics() const {
  const memory::Accounting acc =
      memory::MemoryManager::instance().set_accounting(set_);
  StorageStats stats;
  stats.block_count = set_ == 0 ? 0 : memory::MemoryManager::instance().block_count(set_);
  stats.payload_bytes = acc.payload_bytes;
  stats.reserved_bytes = acc.reserved_in_use;
  stats.peak_transient_bytes =
      memory::MemoryManager::instance().peak_transient(set_);
  return stats;
}

}  // namespace compqsim
