#pragma once

#include <cstdint>
#include <stdexcept>
#include <variant>

#include "core/layout.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

template <typename LookupOwner>
inline const compression::CompressedBlock& orbit_alias_owner(
    const compression::CompressedBlock& alias, const StateLayout& layout,
    LookupOwner&& lookup_owner) {
  compression::validate_block_meta(alias.meta);
  const auto* params = std::get_if<compression::OrbitAliasParams>(&alias.meta.params);
  if (!params || alias.meta.representation != compqsim::compression::Representation::kAlias ||
      !alias.payload.null() || layout.num_qubits > kMaxQubits ||
      alias.id >= layout.num_blocks() || params->owner >= layout.num_blocks() ||
      params->owner == alias.id || params->parity >= (std::uint64_t{1} << layout.num_qubits))
    throw std::invalid_argument("compqsim: invalid orbit alias owner or layout");
  const compression::CompressedBlock* owner = lookup_owner(params->owner);
  if (!owner)
    throw std::invalid_argument("compqsim: orbit alias owner is neither local nor cached");
  if (owner->id != params->owner ||
      owner->meta.representation == compqsim::compression::Representation::kAlias ||
      owner->meta.amplitude_count != alias.meta.amplitude_count)
    throw std::invalid_argument("compqsim: chained orbit alias or incompatible owner");
  return *owner;
}

inline const compression::CompressedBlock& orbit_alias_owner(
    const compression::CompressedBlock& alias, const CompressedState& state) {
  return orbit_alias_owner(alias, state.layout(), [&](BlockId owner_id) {
    return state.is_held(owner_id) ? &state.read_held(owner_id) : nullptr;
  });
}

}  // namespace compqsim
