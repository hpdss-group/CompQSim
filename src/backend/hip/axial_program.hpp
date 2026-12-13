#pragma once

#include "backend/hip/mix_program.hpp"
#include "backend/hip/permutation_program.hpp"

namespace compqsim::backend::hip {

// Fuse distinct rotations with same-target flips, plus one shared extra
// target when its flip conditions can all be evaluated at the input.
struct AxialMix : MixProgram {
  static constexpr unsigned capacity = max_width;
  std::uint64_t control[max_width];
};

inline std::size_t prepare_axial(const PreparedGate* gates, std::size_t count,
                                 AxialMix& p) {
  std::size_t used = 0;
  std::uint64_t partner = 0, offset = 0, reads = 0;
  while (p.width + !!partner < AxialMix::capacity && used + 1 < count) {
    const auto& rotation = gates[used];
    if (!mix_rotation(rotation.type) || ((p.targets | partner) & rotation.mask0)) break;
    const auto targets = p.targets | rotation.mask0;
    auto i = used + 1;
    auto other = partner, flip = offset, inputs = reads;
    std::uint64_t control = 0;
    for (; i < count; ++i) {
      const auto& g = gates[i];
      const bool cx = g.type == GateType::CX;
      if (!cx && g.type != GateType::X) break;
      const auto dst = cx ? g.mask1 : g.mask0;
      const auto src = cx ? g.mask0 : PermutationProgram::one;
      if (dst == rotation.mask0) {
        control ^= src;
        inputs |= src;
      } else {
        // This extra translation commutes to the input iff its source
        // was not written and its destination was neither read nor written.
        if ((other && other != dst) || ((src | dst) & targets)) break;
        other = dst;
        flip ^= src;
      }
    }
    if (i == used + 1 || (other & inputs) || p.width + 1 + !!other > AxialMix::capacity ||
        (i < count && (gates[i].type == GateType::CX || gates[i].type == GateType::X ||
                       phase_rotation(gates[i].type)))) break;
    p.control[p.width] = control;
    set_rotation(p.axis[p.width++], rotation);
    p.targets = targets;
    partner = other;
    offset = flip;
    reads = inputs;
    used = i;
  }
  if (p.width < 2) return 0;
  if (offset) {
    // A permutation-only axis is evaluated before any mixing, since a
    // subsequent rotation is allowed to overwrite one of its controls.
    for (unsigned i = p.width; i > 0; --i) {
      p.axis[i] = p.axis[i - 1];
      p.control[i] = p.control[i - 1];
    }
    ++p.width;
    p.axis[0] = {};  // identity rotation, only the flip remains
    p.axis[0].type = GateType::I;
    p.axis[0].mask = partner;
    p.control[0] = offset;
    p.targets |= partner;
  }
  return used;
}

}  // namespace compqsim::backend::hip
