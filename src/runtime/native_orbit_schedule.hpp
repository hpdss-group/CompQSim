#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/layout.hpp"

namespace compqsim::pauli_orbit {

// An amplitude XOR decomposes into independent group, slot and in-block XORs
// in the original stage layout. Only the visit order changes for one rank.
class GroupSchedule {
 public:
  GroupSchedule(const BlockGroupIterator& groups, std::uint64_t amplitude_flip)
      : group_count_(groups.group_count()), slot_count_(groups.blocks_per_group()) {
    const auto& layout = groups.layout();
    if (amplitude_flip >= (std::uint64_t{1} << layout.num_qubits)) {
      throw std::invalid_argument("compqsim: orbit flip is outside the stage layout");
    }
    const auto location = groups.locate(amplitude_flip >> layout.block_qubits);
    group_xor_ = location.group;
    slot_xor_ = location.slot;
    local_xor_ = amplitude_flip & (layout.block_amplitudes() - 1);
    for (auto remaining = group_xor_; remaining; remaining >>= 1) {
      group_pivot_ = group_pivot_ ? group_pivot_ << 1 : 1;
    }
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

  std::uint64_t partner_group(std::uint64_t group) const {
    if (group >= group_count_) {
      throw std::out_of_range("compqsim: orbit group is outside the stage");
    }
    return group ^ group_xor_;
  }

  std::uint64_t partner_slot(std::uint64_t slot) const {
    if (slot >= slot_count_) {
      throw std::out_of_range("compqsim: orbit slot is outside the stage group");
    }
    return slot ^ slot_xor_;
  }

  // Quality records arrive in visit order. Restore the native group/slot
  // reduction order in place so a schedule-only experiment preserves rounding.
  template<class Record>
  void restore_group_order(std::vector<Record>& records) const {
    if (!group_pivot_) {
      return;
    }
    if (records.size() != group_count_ * slot_count_) {
      throw std::logic_error("compqsim: orbit quality record count does not match the stage layout");
    }
    std::vector<bool> visited(group_count_);
    for (std::uint64_t first = 0; first < group_count_; ++first) {
      if (visited[first]) {
        continue;
      }
      auto pivot = records.begin() + first * slot_count_;
      auto source = first;
      for (;;) {
        visited[source] = true;
        const auto target = group_at(source);
        if (target == first) {
          break;
        }
        std::swap_ranges(pivot, pivot + slot_count_, records.begin() + target * slot_count_);
        source = target;
      }
    }
  }

 private:
  std::uint64_t group_count_ = 0;
  std::uint64_t slot_count_ = 0;
  std::uint64_t group_xor_ = 0;
  std::uint64_t slot_xor_ = 0;
  std::uint64_t local_xor_ = 0;
  std::uint64_t group_pivot_ = 0;
};

}  // namespace compqsim::pauli_orbit
