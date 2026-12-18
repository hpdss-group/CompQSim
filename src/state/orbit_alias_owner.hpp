#pragma once

#include <stdexcept>
#include "core/layout.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

inline const compression::CompressedBlock& orbit_alias_owner(
    const compression::CompressedBlock& alias, const CompressedState& state) {
  compression::validate_block_meta(alias.meta);
  const auto* params = std::get_if<compression::OrbitAliasParams>(&alias.meta.params);
  const auto& layout = state.layout();
  if (!params || alias.meta.representation != compqsim::compression::Representation::kAlias || !alias.payload.null() ||
      layout.num_qubits > kMaxQubits ||
      alias.id>=layout.num_blocks() || params->owner>=layout.num_blocks() || params->owner==alias.id ||
      params->parity >= (std::uint64_t{1} << layout.num_qubits))
    throw std::invalid_argument("compqsim: invalid orbit alias owner or layout");
  // The owner must be held by this rank's state. Cross-card aliases are
  // resolved through the owner cache while loading the next stage.
  if (!state.is_held(params->owner))
    throw std::invalid_argument("compqsim: orbit alias owner is not held locally");
  const auto& owner = state.read_held(params->owner);
  if (owner.meta.representation==compqsim::compression::Representation::kAlias || owner.meta.amplitude_count!=alias.meta.amplitude_count)
    throw std::invalid_argument("compqsim: chained orbit alias or incompatible owner");
  return owner;
}

}  // namespace compqsim
