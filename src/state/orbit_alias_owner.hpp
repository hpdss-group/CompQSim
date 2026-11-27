#pragma once

#include <stdexcept>
#include "state/compressed_state.hpp"

namespace compqsim {

inline const compression::CompressedBlock& orbit_alias_owner(
    const compression::CompressedBlock& alias, const CompressedState& state) {
  compression::validate_block_meta(alias.meta);
  const auto* params = std::get_if<compression::OrbitAliasParams>(&alias.meta.params);
  const auto& layout = state.layout();
  if (!params || alias.meta.codec != compression::kCodecOrbitAlias || !alias.payload.null() ||
      state.shard_size()!=1 || layout.num_qubits>28 || layout.block_qubits!=16 ||
      alias.id>=layout.num_blocks() || params->owner>=layout.num_blocks() || params->owner==alias.id ||
      params->parity >= (std::uint64_t{1} << layout.num_qubits))
    throw std::invalid_argument("compqsim: invalid orbit alias owner or layout");
  const auto& owner = state.read_held(params->owner);
  if (owner.meta.codec==compression::kCodecOrbitAlias || owner.meta.amplitude_count!=alias.meta.amplitude_count)
    throw std::invalid_argument("compqsim: chained orbit alias or incompatible owner");
  return owner;
}

}  // namespace compqsim
