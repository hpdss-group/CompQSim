#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "runtime/distribution.hpp"

namespace compqsim {

// Compiled before the first gate. In canonical rank coordinates the previous
// owner is a linear function of the new (group, slot) bits. The inverse
// below visits just the sender's slots, without a per-block routing table.
class StageRoute {
public:
  static std::optional<StageRoute> compile(const StageDistribution& source,
                                           const BlockGroupIterator& target);

  // Fixed for every contributing rank. Other ranks produce no slots.
  std::uint64_t blocks_per_source() const noexcept {
    return std::uint64_t{1} << id_steps_.size();
  }

  // Retirement needs just this rank's contribution, even on a many-rank
  // window. Full-rank layouts give every source the same multiplicity.
  std::uint64_t blocks_from(std::uint64_t group, int source_rank) const {
    if (image_.size() == pivots_.size() || first_for_source(group, source_rank))
      return blocks_per_source();
    return 0;
  }

  // Each source appears once. Includes inputs already on the executor.
  template <class F> void for_sources(std::uint64_t group, F&& visit) const {
    auto code = group_code(group);
    const auto multiplicity = blocks_per_source();
    const auto count = std::uint64_t{1} << image_.size();
    for (std::uint64_t j = 0;;) {
      const auto slot = (code + shift_) & rank_mask_;
      visit(topology_ ? topology_->slot_to_rank[slot] : static_cast<int>(slot), multiplicity);
      if (++j == count) break;
      code ^= image_[__builtin_ctzll(j)];
    }
  }

  // Use the same layout and inner bits as compile(). Scatter only the first
  // slot. XOR steps change only inner bits, preserving increasing id order.
  template <class F> void for_ids(const BlockGroupIterator& target, std::uint64_t group,
                                  int source_rank, F&& visit) const {
    const auto first_slot = first_for_source(group, source_rank);
    if (!first_slot) return;
    auto id = target.block_id(group, *first_slot);
    const auto count = blocks_per_source();
    for (std::uint64_t j = 0;;) {
      visit(id);
      if (++j == count) break;
      id ^= id_steps_[__builtin_ctzll(j)];
    }
  }

private:
  struct Pivot {
    unsigned code = 0;
    std::uint64_t slots = 0;
  };
  std::shared_ptr<const ClusterTopology> topology_;
  unsigned shift_ = 0;
  unsigned rank_mask_ = 0;
  std::vector<unsigned> groups_;
  std::vector<Pivot> pivots_;
  std::vector<unsigned> image_;
  std::vector<std::uint64_t> id_steps_;

  std::optional<std::uint64_t> first_for_source(std::uint64_t group, int source_rank) const {
    const auto slot = topology_ ? topology_->rank_to_slot[source_rank] : source_rank;
    auto code = group_code(group) ^ ((static_cast<unsigned>(slot) - shift_) & rank_mask_);
    std::uint64_t first_slot = 0;
    while (code) {
      const auto& p = pivots_[__builtin_ctz(code)];
      if (!p.code) return std::nullopt;
      code ^= p.code;
      first_slot ^= p.slots;
    }
    return first_slot;
  }

  unsigned group_code(std::uint64_t group) const {
    unsigned code = 0;
    for (; group; group &= group - 1)
      code ^= groups_[__builtin_ctzll(group)];
    return code;
  }
};

}  // namespace compqsim
