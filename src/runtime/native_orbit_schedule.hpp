#pragma once

#include <cstdint>
#include <stdexcept>

#include "backend/pauli_orbit_plan.hpp"
#include "core/layout.hpp"

namespace compqsim::pauli_orbit {

// An amplitude XOR decomposes into independent group, slot and in-block XORs
// in the original stage layout. Only the visit order changes for one rank.
class GroupSchedule {
 public:
  GroupSchedule(const BlockGroupIterator& groups, std::uint64_t amplitude_flip)
      : group_count_(groups.group_count()) {
    const auto location = locate_orbit_xor(groups, amplitude_flip);
    group_xor_ = location.group_xor;
    slot_xor_ = location.slot_xor;
    local_xor_ = location.local_xor;
    group_pivot_ = location.group_pivot;
  }

  std::uint64_t group_xor() const noexcept { return group_xor_; }
  std::uint64_t slot_xor() const noexcept { return slot_xor_; }
  std::uint64_t local_xor() const noexcept { return local_xor_; }

  // The highest set Outer bit selects the representative. Removing that bit
  // enumerates every orbit once, including when the Inner bits are noncontiguous.
  std::uint64_t group_at(std::uint64_t visit) const {
    if (visit >= group_count_) {
      throw std::out_of_range("compqsim: orbit group visit is outside the stage");
    }
    if (!group_pivot_) {
      return visit;
    }
    const auto index = visit >> 1;
    const auto below = group_pivot_ - 1;
    const auto representative = (index & below) | ((index & ~below) << 1);
    return (visit & 1) ? representative ^ group_xor_ : representative;
  }

 private:
  std::uint64_t group_count_ = 0;
  std::uint64_t group_xor_ = 0;
  std::uint64_t slot_xor_ = 0;
  std::uint64_t local_xor_ = 0;
  std::uint64_t group_pivot_ = 0;
};

}  // namespace compqsim::pauli_orbit
