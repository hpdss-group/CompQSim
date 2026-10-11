#include "state/compressed_state.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

CompressedState::CompressedState(StateLayout layout) : CompressedState(layout, 0, 1) {}

CompressedState::CompressedState(StateLayout layout, int shard_rank, int shard_size)
    : CompressedState(layout, shard_rank, BlockPlacement::round_robin(shard_size)) {}

CompressedState::CompressedState(StateLayout layout, int shard_rank, BlockPlacement placement)
    : layout_(layout), shard_rank_(shard_rank), placement_(std::move(placement)) {
  const int size = placement_.shard_size();
  if (shard_rank < 0 || shard_rank >= size) {
    throw_invalid("CompressedState: shard_rank out of range [0, " +
                  std::to_string(size) + ")");
  }
  blocks_.reserve(static_cast<std::size_t>(owned_block_count()));
}

bool CompressedState::owns(BlockId id) const {
  return placement_.owns(shard_rank_, id);
}

std::uint64_t CompressedState::owned_block_count() const noexcept {
  return placement_.owned_count(shard_rank_, layout_.num_blocks());
}

bool CompressedState::complete() const noexcept {
  return blocks_.size() == owned_block_count();
}

const compression::CompressedBlock& CompressedState::read_block(BlockId id) const {
  if (!owns(id)) {
    throw_invalid("read_block: block " + std::to_string(id) + " owned by rank " +
                  std::to_string(placement_.owner(id)) + ", not this shard (" +
                  std::to_string(shard_rank_) + "/" +
                  std::to_string(placement_.shard_size()) + ")");
  }
  const std::uint64_t local = placement_.local_index(id);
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
                  " owned by rank " + std::to_string(placement_.owner(block.id)) +
                  ", not this shard (" + std::to_string(shard_rank_) + "/" +
                  std::to_string(placement_.shard_size()) + ")");
  }
  const std::uint64_t local = placement_.local_index(block.id);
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
  // 峰值为统计字段(消费者仅统计构建,ADR 0009 §7):正式构建不维护。
  if constexpr (kContractChecks || kProfiling) {
    peak_transient_bytes_ = std::max(peak_transient_bytes_, payload_bytes_);
  }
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
