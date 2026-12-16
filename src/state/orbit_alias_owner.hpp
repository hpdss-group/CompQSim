#pragma once

#include <stdexcept>
#include "state/compressed_state.hpp"

namespace compqsim {

// Rank-local queries and remote reloads must validate against the same layout.
// A detached workspace can still check the wire format and the owner identity.
template<class FindRemote>
inline const compression::CompressedBlock& orbit_alias_owner(
    const compression::CompressedBlock& alias, const CompressedState* state, FindRemote remote) {
  compression::validate_block_meta(alias.meta);
  const auto* params = std::get_if<compression::OrbitAliasParams>(&alias.meta.params);
  if (!params || alias.meta.codec != compression::kCodecOrbitAlias || !alias.payload.null() ||
      params->owner == alias.id)
    throw std::invalid_argument("compqsim: invalid orbit alias");
  if (state) {
    const auto& layout = state->layout();
    if (alias.meta.amplitude_count != layout.block_amplitudes() ||
        alias.id >= layout.num_blocks() || params->owner >= layout.num_blocks() ||
        params->parity >= (std::uint64_t{1} << layout.num_qubits))
      throw std::invalid_argument("compqsim: invalid orbit alias layout");
  }
  const auto* owner = state && state->is_held(params->owner)
      ? &state->read_held(params->owner) : remote(params->owner);
  if (!owner || owner->id != params->owner || owner->meta.codec == compression::kCodecOrbitAlias ||
      owner->meta.amplitude_count != alias.meta.amplitude_count)
    throw std::invalid_argument("compqsim: missing or incompatible orbit alias owner");
  return *owner;
}

inline const compression::CompressedBlock& orbit_alias_owner(
    const compression::CompressedBlock& alias, const CompressedState& state) {
  return orbit_alias_owner(alias, &state, [](BlockId) { return nullptr; });
}

}  // namespace compqsim
