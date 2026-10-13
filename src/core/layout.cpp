#include "core/layout.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

std::string to_str(std::uint64_t v) { return std::to_string(v); }

}  // namespace

// 每振幅 16 字节(AoS double2 / complex<double>);block_bytes 需在 uint64
// 内可表示,故 block_qubits <= 59(2^59 * 16 = 2^63)。
constexpr std::uint32_t kMaxBlockQubits = 59;

StateLayout::StateLayout(std::size_t num_qubits_in, std::uint32_t block_qubits_in)
    : num_qubits(num_qubits_in), block_qubits(block_qubits_in) {
  if (num_qubits == 0 || num_qubits > kMaxQubits) {
    throw_invalid("StateLayout num_qubits must be in [1, 63], got " +
                  to_str(num_qubits));
  }
  if (block_qubits == 0 || block_qubits > num_qubits) {
    throw_invalid("StateLayout block_qubits must be in [1, num_qubits=" +
                  to_str(num_qubits) + "], got " + to_str(block_qubits));
  }
  if (block_qubits > kMaxBlockQubits) {
    throw_invalid("StateLayout block_qubits must be <= 59 for byte-size safety, got " +
                  to_str(block_qubits));
  }
  num_blocks_ = std::uint64_t{1} << (num_qubits - block_qubits);
  block_amps_ = std::uint64_t{1} << block_qubits;
  block_bytes_ = block_amps_ * 16;
}

BlockId block_of(std::uint64_t global_index, const StateLayout& layout) {
  if (global_index >> layout.num_qubits != 0) {
    throw_invalid("global index " + to_str(global_index) + " out of range (n=" +
                  to_str(layout.num_qubits) + ")");
  }
  return global_index >> layout.block_qubits;
}

std::uint32_t local_of(std::uint64_t global_index, const StateLayout& layout) {
  if (global_index >> layout.num_qubits != 0) {
    throw_invalid("global index " + to_str(global_index) + " out of range (n=" +
                  to_str(layout.num_qubits) + ")");
  }
  return static_cast<std::uint32_t>(global_index & (layout.block_amplitudes() - 1));
}

std::uint64_t global_index(BlockId block, std::uint32_t local, const StateLayout& layout) {
  if (block >= layout.num_blocks()) {
    throw_invalid("block id " + to_str(block) + " out of range (num_blocks=" +
                  to_str(layout.num_blocks()) + ")");
  }
  if (local >= layout.block_amplitudes()) {
    throw_invalid("local index " + to_str(local) + " out of range (block_amps=" +
                  to_str(layout.block_amplitudes()) + ")");
  }
  return (block << layout.block_qubits) | local;
}

std::uint32_t ws_local_bit(const std::vector<std::uint32_t>& inner,
                           std::uint32_t block_qubits, std::uint32_t global_bit) {
  if (global_bit < block_qubits) {
    return global_bit;
  }
  const auto it = std::lower_bound(inner.begin(), inner.end(), global_bit);
  if (it == inner.end() || *it != global_bit) {
    throw_invalid("qubit " + to_str(global_bit) +
                  " is not in the working set ([0,b) ∪ inner)");
  }
  return block_qubits + static_cast<std::uint32_t>(it - inner.begin());
}

BlockGroupIterator::BlockGroupIterator(const StateLayout& layout,
                                       std::vector<std::uint32_t> inner)
    : layout_(layout), inner_(std::move(inner)) {
  const std::uint32_t b = layout_.block_qubits;
  const std::size_t n = layout_.num_qubits;
  for (std::size_t i = 0; i < inner_.size(); ++i) {
    const std::uint32_t q = inner_[i];
    if (q < b || static_cast<std::size_t>(q) >= n) {
      throw_invalid("inner qubit " + to_str(q) + " must be in [" + to_str(b) +
                    "," + to_str(n) + ")");
    }
    if (i > 0 && inner_[i - 1] >= q) {
      throw_invalid("inner qubits must be strictly ascending");
    }
  }
  if (static_cast<std::uint64_t>(b) + inner_.size() > kMaxQubits) {
    throw_invalid("working set width b+|inner| must be <= 63");
  }
  blocks_per_group_ = std::uint64_t{1} << inner_.size();
  group_count_ = layout_.num_blocks() / blocks_per_group_;
}

BlockId BlockGroupIterator::block_id(std::uint64_t group, std::uint64_t rank) const {
  if (group >= group_count_) {
    throw_invalid("group " + to_str(group) + " out of range (groups=" +
                  to_str(group_count_) + ")");
  }
  if (rank >= blocks_per_group_) {
    throw_invalid("rank " + to_str(rank) + " out of range (blocks_per_group=" +
                  to_str(blocks_per_group_) + ")");
  }
  BlockId id = 0;
  std::size_t inner_idx = 0;
  std::size_t outer_idx = 0;
  for (std::uint32_t j = layout_.block_qubits; j < layout_.num_qubits; ++j) {
    const bool is_inner = inner_idx < inner_.size() && inner_[inner_idx] == j;
    std::uint64_t bit;
    if (is_inner) {
      bit = (rank >> inner_idx) & 1;
      ++inner_idx;
    } else {
      bit = (group >> outer_idx) & 1;
      ++outer_idx;
    }
    id |= bit << (j - layout_.block_qubits);
  }
  return id;
}

BlockGroupIterator::GroupSlot BlockGroupIterator::locate(BlockId id) const {
  if (id >= layout_.num_blocks()) {
    throw_invalid("block " + to_str(id) + " out of range (blocks=" +
                  to_str(layout_.num_blocks()) + ")");
  }
  // 与 block_id 同一比特交织的逆向抽取(互逆由单测穷举验证)。
  GroupSlot out;
  std::size_t inner_idx = 0;
  std::size_t outer_idx = 0;
  for (std::uint32_t j = layout_.block_qubits; j < layout_.num_qubits; ++j) {
    const std::uint64_t bit = (id >> (j - layout_.block_qubits)) & 1;
    const bool is_inner = inner_idx < inner_.size() && inner_[inner_idx] == j;
    if (is_inner) {
      out.slot |= bit << inner_idx;
      ++inner_idx;
    } else {
      out.group |= bit << outer_idx;
      ++outer_idx;
    }
  }
  return out;
}

std::uint64_t BlockGroupIterator::ws_offset(std::uint64_t rank) const {
  if (rank >= blocks_per_group_) {
    throw_invalid("rank " + to_str(rank) + " out of range (blocks_per_group=" +
                  to_str(blocks_per_group_) + ")");
  }
  return rank << layout_.block_qubits;
}

std::uint32_t BlockGroupIterator::ws_local_bit(std::uint32_t global_bit) const {
  return compqsim::ws_local_bit(inner_, layout_.block_qubits, global_bit);
}

std::uint32_t BlockGroupIterator::outer_bit_position(std::uint32_t global_bit) const {
  const std::uint32_t b = layout_.block_qubits;
  if (global_bit < b || static_cast<std::size_t>(global_bit) >= layout_.num_qubits) {
    throw_invalid("qubit " + to_str(global_bit) + " is not a high bit in [b, n)");
  }
  const auto it = std::lower_bound(inner_.begin(), inner_.end(), global_bit);
  if (it != inner_.end() && *it == global_bit) {
    throw_invalid("qubit " + to_str(global_bit) + " is an inner qubit, not outer");
  }
  const std::size_t inner_below = static_cast<std::size_t>(it - inner_.begin());
  return (global_bit - b) - static_cast<std::uint32_t>(inner_below);
}

unsigned BlockGroupIterator::outer_value(std::uint64_t group,
                                         std::uint32_t global_bit) const {
  if (group >= group_count_) {
    throw_invalid("group " + to_str(group) + " out of range (groups=" +
                  to_str(group_count_) + ")");
  }
  return static_cast<unsigned>((group >> outer_bit_position(global_bit)) & 1);
}

}  // namespace compqsim
