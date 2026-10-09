#include "state/compressed_state.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

CompressedState::CompressedState(StateLayout layout) : CompressedState(layout, 0, 1) {}

CompressedState::CompressedState(StateLayout layout, int shard_rank, int shard_size)
    : layout_(layout), shard_rank_(shard_rank), shard_size_(shard_size) {
  if (shard_size < 1) {
    throw_invalid("CompressedState: shard_size must be >= 1");
  }
  if (shard_rank < 0 || shard_rank >= shard_size) {
    throw_invalid("CompressedState: shard_rank out of range [0, shard_size)");
  }
  blocks_.reserve(static_cast<std::size_t>(owned_block_count()));
}

bool CompressedState::owns(BlockId id) const {
  return owner_of(id, shard_size_) == static_cast<BlockId>(shard_rank_);
}

std::uint64_t CompressedState::owned_block_count() const noexcept {
  const std::uint64_t num_blocks = layout_.num_blocks();
  if (static_cast<std::uint64_t>(shard_rank_) >= num_blocks) {
    return 0;  // 空分片
  }
  return (num_blocks - 1 - static_cast<std::uint64_t>(shard_rank_)) /
             static_cast<std::uint64_t>(shard_size_) +
         1;
}

bool CompressedState::complete() const noexcept {
  return blocks_.size() == owned_block_count();
}

const compression::CompressedBlock& CompressedState::read_block(BlockId id) const {
  if (!owns(id)) {
    throw_invalid("read_block: block " + std::to_string(id) + " owned by rank " +
                  std::to_string(owner_of(id, shard_size_)) + ", not this shard (" +
                  std::to_string(shard_rank_) + "/" + std::to_string(shard_size_) + ")");
  }
  const std::uint64_t local = id / static_cast<std::uint64_t>(shard_size_);
  if (local >= blocks_.size()) {
    throw_invalid("read_block: block " + std::to_string(id) + " (local " +
                  std::to_string(local) + ") not inserted yet (stored " +
                  std::to_string(blocks_.size()) + " blocks)");
  }
  return blocks_[static_cast<std::size_t>(local)];
}

void CompressedState::replace_block(compression::CompressedBlock&& block) {
  if (!owns(block.id)) {
    throw_invalid("replace_block: block " + std::to_string(block.id) +
                  " owned by rank " +
                  std::to_string(owner_of(block.id, shard_size_)) +
                  ", not this shard (" + std::to_string(shard_rank_) + "/" +
                  std::to_string(shard_size_) + ")");
  }
  const std::uint64_t local = block.id / static_cast<std::uint64_t>(shard_size_);
  if (local == blocks_.size()) {
    // 顺序插入(按 k 升序的流式初始化)。
    payload_bytes_ += block.meta.payload_len;
    blocks_.push_back(std::move(block));
  } else if (local < blocks_.size()) {
    // 原地替换(写回提交):新载荷就绪并校验后才到达这里。
    payload_bytes_ -= blocks_[static_cast<std::size_t>(local)].meta.payload_len;
    payload_bytes_ += block.meta.payload_len;
    blocks_[static_cast<std::size_t>(local)] = std::move(block);
  } else {
    throw_invalid("replace_block: block " + std::to_string(block.id) + " (local " +
                  std::to_string(local) + ") skips insertion position " +
                  std::to_string(blocks_.size()));
  }
  peak_transient_bytes_ = std::max(peak_transient_bytes_, payload_bytes_);
}

void CompressedState::note_transient(std::uint64_t pending_bytes) {
  peak_transient_bytes_ = std::max(peak_transient_bytes_, payload_bytes_ + pending_bytes);
}

StorageStats CompressedState::storage_statistics() const {
  StorageStats stats;
  stats.block_count = blocks_.size();
  stats.payload_bytes = payload_bytes_;
  stats.reserved_bytes = blocks_.capacity() * sizeof(compression::CompressedBlock);
  stats.peak_transient_bytes = peak_transient_bytes_;
  return stats;
}

}  // namespace compqsim
