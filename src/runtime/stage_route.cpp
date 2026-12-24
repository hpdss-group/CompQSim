#include "runtime/stage_route.hpp"

namespace compqsim {

std::optional<StageRoute> StageRoute::compile(const StageDistribution& source,
                                              const BlockGroupIterator& target) {
  const auto& s = source.schedule();
  const auto& layout = source.iterator().layout();
  if (s.ranks < 2 || (s.ranks & (s.ranks - 1)) != 0 ||
      layout.num_qubits != target.layout().num_qubits ||
      layout.block_qubits != target.layout().block_qubits ||
      (s.topology &&
       (!s.topology->valid() || !s.topology->homogeneous() || s.topology->ranks != s.ranks)))
    return std::nullopt;

  // Power-of-two contiguous chunks and cyclic layouts select coordinate
  // bits. Pair normalization only adds XORs. Undo the rank permutation
  // and test shift before extracting the map by its basis columns.
  StageRoute plan;
  if (s.use_topology_slots()) plan.topology_ = s.topology;
  plan.rank_mask_ = static_cast<unsigned>(s.ranks - 1);
  plan.shift_ = static_cast<unsigned>(s.shift);
  plan.pivots_.resize(__builtin_ctz(static_cast<unsigned>(s.ranks)));
  const auto owner = [&](std::uint64_t group, std::uint64_t slot) {
    return static_cast<unsigned>(s.canonical_slot(source.holder(target.block_id(group, slot))));
  };
  for (std::uint64_t bit = 1; bit < target.group_count(); bit <<= 1)
    plan.groups_.push_back(owner(bit, 0));

  std::uint64_t carry = 0;
  for (std::uint64_t bit = 1; bit < target.blocks_per_group(); bit <<= 1) {
    auto code = owner(0, bit);
    auto slots = bit;
    while (code) {
      auto& p = plan.pivots_[__builtin_ctz(code)];
      if (!p.code) {
        p = {code, slots};
        plan.image_.push_back(code);
        break;
      }
      code ^= p.code;
      slots ^= p.slots;
    }
    if (!code) {
      carry ^= slots;
      plan.id_steps_.push_back(target.block_id(0, carry));
    }
  }
  return plan;
}

}  // namespace compqsim
