#include "state/compressed_state.hpp"
#include "core/errors.hpp"

#include <cmath>
#include <string>
#include <utility>

#include "memory/memory_manager.hpp"

namespace compqsim {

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
      set_(other.set_),
      reconstruction_gain_(other.reconstruction_gain_) {
  other.set_ = 0;  // 移动后源为空门面:不再销毁集合
  other.reconstruction_gain_ = 1.0f;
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
    reconstruction_gain_ = other.reconstruction_gain_;
    other.set_ = 0;
    other.reconstruction_gain_ = 1.0f;
  }
  return *this;
}

void CompressedState::set_reconstruction_gain(float gain) {
  static_assert(sizeof(float) == 4, "global FP32 reconstruction metadata requires four bytes");
  if (!(gain > 0.0f) || !std::isfinite(gain)) {
    throw_invalid("CompressedState: reconstruction gain must be positive and finite");
  }
  reconstruction_gain_ = gain;
}

std::uint64_t CompressedState::held_count() const noexcept {
  return set_ == 0 ? 0 : memory::MemoryManager::instance().block_count(set_);
}

void CompressedState::enable_zero_directory() {
  if (layout_.block_qubits <= 28)
    memory::MemoryManager::instance().enable_zero_directory(
        set_, static_cast<std::uint32_t>(layout_.block_amplitudes()));
}

void CompressedState::publish_zero_group(const BlockGroupIterator& it, std::uint64_t group) {
  if (it.layout() != layout_) throw_invalid("zero group layout mismatch");
  memory::MemoryManager::instance().install_zero_group(set_, it, group);
}

void CompressedState::discard_zero_remainder(std::uint64_t expected) {
  memory::MemoryManager::instance().discard_zero_remainder(set_, expected);
}

bool CompressedState::is_held(BlockId id) const noexcept {
  return set_ != 0 && memory::MemoryManager::instance().has_block(set_, id);
}

const compression::CompressedBlock& CompressedState::read_held(BlockId id) const {
  const compression::CompressedBlock* block =
      memory::MemoryManager::instance().find_block(set_, id);
  if (block == nullptr) {
    throw_invalid("read_held: block " + std::to_string(id) + " not held by rank " +
                  std::to_string(shard_rank_));
  }
  return *block;
}

void CompressedState::for_each_held(
    const std::function<void(BlockId, const compression::CompressedBlock&)>& fn) const {
  if (set_ == 0) {
    return;
  }
  // 升序遍历(块表按 BlockId 组织);fn 只读,不改变持有集合。
  memory::MemoryManager::instance().for_each_block(set_, fn);
}

void CompressedState::publish(compression::CompressedBlock&& block) {
  if (set_ == 0) {
    throw_invalid("publish: null state facade");
  }
  memory::MemoryManager::instance().install_block_once(set_, std::move(block));
}

void CompressedState::replace(compression::CompressedBlock&& block) {
  if (set_ == 0) {
    throw_invalid("replace: null state facade");
  }
  memory::MemoryManager::instance().install_block_replace(set_, std::move(block));
}

void CompressedState::retract(BlockId id) {
  if (set_ == 0) {
    throw_invalid("retract: null state facade");
  }
  memory::MemoryManager::instance().remove_block(set_, id);
}

std::uint64_t CompressedState::initial_block_count() const noexcept {
  return placement_.owned_count(shard_rank_, layout_.num_blocks());
}

BlockId CompressedState::initial_block_id(std::uint64_t k) const {
  return placement_.owned_id(shard_rank_, k);
}

const std::byte* CompressedState::host_materialize(BlockId id) {
  const compression::CompressedBlock& block = read_held(id);
  if (!block.meta.payload_len && block.meta.representation == compqsim::compression::Representation::kZero) return nullptr;
  auto& manager = memory::MemoryManager::instance();
  if (block.payload.tier == MemoryTier::kDevice) {
    manager.demote_block(set_, id);  // Updates this record in place.
  }
  return manager.host_read(block.payload, block.meta.payload_len);
}

void CompressedState::note_transient(std::uint64_t pending_bytes) {
  memory::MemoryManager::instance().note_transient(set_, pending_bytes);
}

}  // namespace compqsim
