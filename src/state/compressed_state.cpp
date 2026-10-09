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

CompressedState::CompressedState(StateLayout layout) : layout_(layout) {
  blocks_.reserve(static_cast<std::size_t>(layout_.num_blocks()));
}

bool CompressedState::complete() const noexcept {
  return blocks_.size() == layout_.num_blocks();
}

const compression::CompressedBlock& CompressedState::read_block(BlockId id) const {
  if (id >= blocks_.size()) {
    throw_invalid("read_block: id " + std::to_string(id) + " out of range (stored " +
                  std::to_string(blocks_.size()) + " blocks)");
  }
  return blocks_[static_cast<std::size_t>(id)];
}

void CompressedState::replace_block(compression::CompressedBlock&& block) {
  if (block.id == blocks_.size()) {
    // 顺序插入(流式初始化)。
    payload_bytes_ += block.meta.payload_len;
    blocks_.push_back(std::move(block));
  } else if (block.id < blocks_.size()) {
    // 原地替换(写回提交):新载荷就绪并校验后才到达这里。
    payload_bytes_ -= blocks_[static_cast<std::size_t>(block.id)].meta.payload_len;
    payload_bytes_ += block.meta.payload_len;
    blocks_[static_cast<std::size_t>(block.id)] = std::move(block);
  } else {
    throw_invalid("replace_block: id " + std::to_string(block.id) +
                  " skips insertion position " + std::to_string(blocks_.size()));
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
