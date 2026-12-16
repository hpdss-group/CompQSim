// Final Native capability matrix shared by startup and direct execution.
// HIP/MPI-free; returns a stable error for collective startup aggregation.
#pragma once

#include <string>

#include "compqsim/options.hpp"
#include "compression/envelope_format.hpp"

namespace compqsim::compression {

struct NativeMatrixCheck {
  bool ok = true;
  std::string error;
};

inline NativeMatrixCheck validate_native_matrix(const Options& options,
                                                const StateLayout& layout, int ranks) {
  if (!state_byte_counts_fit(layout))
    return {false, "state byte count exceeds uint64 range"};
  if (options.codec == kCodecRaw) return {};
  if (options.codec != kCodecNative)
    return {false, "unsupported codec for native execution: " + options.codec};
  const double budget = options.fidelity_error_budget;
  if (!(budget > 0.0 && budget < 1.0))
    return {false, "native compression requires fidelity_error_budget in (0,1); use codec=raw for exact storage"};
  if (layout.block_qubits > 27)
    return {false, "native compression requires block_qubits in [1,27]"};
  // The large-state path uses the same 16-bit blocks and 64-bit indices.
  // Other block widths and distributed execution keep their tested domain.
  const bool wide = ranks == 1 && layout.block_qubits == 16 &&
                    options.fidelity_layout == FidelityLayout::kInterleaved;
  if (!wide && (layout.num_qubits > 32 || layout.num_blocks() > 65536))
    return {false, "larger native states require one rank, interleaved layout and block_qubits=16"};
  return {};
}

}  // namespace compqsim::compression
