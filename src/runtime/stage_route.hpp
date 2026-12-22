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

  // Each source appears once. Includes inputs already on the executor.
  template <class F> void for_sources(std::uint64_t group, F&& visit) const {
    auto code = group_code(group);
    const auto multiplicity = std::uint64_t{1} << steps_.size();
    const auto count = std::uint64_t{1} << image_.size();
    for (std::uint64_t j = 0;;) {
      const auto slot = (code + shift_) & rank_mask_;
      visit(topology_ ? topology_->slot_to_rank[slot] : static_cast<int>(slot), multiplicity);
      if (++j == count) break;
      code ^= image_[__builtin_ctzll(j)];
    }
  }

  // Increasing slot order gives the same by-id packet order as the generic
  // planner. Free columns have distinct increasing leading slot bits.
  template <class F> void for_slots(std::uint64_t group, int source_rank, F&& visit) const {
    const auto slot = topology_ ? topology_->rank_to_slot[source_rank] : source_rank;
    auto code = group_code(group) ^ ((static_cast<unsigned>(slot) - shift_) & rank_mask_);
    std::uint64_t first = 0;
    while (code) {
      const auto& p = pivots_[__builtin_ctz(code)];
      if (!p.code) return;
      code ^= p.code;
      first ^= p.slots;
    }
    const auto count = std::uint64_t{1} << steps_.size();
    for (std::uint64_t j = 0;;) {
      visit(first);
      if (++j == count) break;
      first ^= steps_[__builtin_ctzll(j)];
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
  std::vector<std::uint64_t> steps_;

  unsigned group_code(std::uint64_t group) const {
    unsigned code = 0;
    for (; group; group &= group - 1)
      code ^= groups_[__builtin_ctzll(group)];
    return code;
  }
};

}  // namespace compqsim
