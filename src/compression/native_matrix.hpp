// Final Native capability matrix shared by startup and direct execution.
// HIP/MPI-free; returns a stable error for collective startup aggregation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "compqsim/options.hpp"
#include "compression/block_format.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim::compression {

struct NativeMatrixCheck {
  bool ok = true;
  std::string error;
};

inline NativeMatrixCheck validate_native_matrix(const Options& options,
                                                std::size_t num_qubits,
                                                const PlanConfig& config,
                                                std::uint64_t blocks) {
  NativeMatrixCheck result;
  if (options.codec == kCodecRaw) return result;
  if (options.codec != kCodecNative) {
    result.ok = false;
    result.error = "unsupported codec for native execution: " + options.codec;
    return result;
  }
  const double budget = options.fidelity_error_budget;
  if (!(budget > 0.0 && budget < 1.0)) {
    result.ok = false;
    result.error =
        "native compression requires fidelity_error_budget in (0,1); use codec=raw for exact storage";
    return result;
  }
  const std::uint32_t b = config.block_qubits;
  if (b < 1 || b > 27) {
    result.ok = false;
    result.error = "native compression requires block_qubits in [1,27]";
    return result;
  }
  if (b > num_qubits) {
    result.ok = false;
    result.error = "native compression requires block_qubits <= num_qubits";
    return result;
  }
  if (num_qubits > 32) {
    result.ok = false;
    result.error = "native compression requires num_qubits <= 32";
    return result;
  }
  if (blocks == 0 || blocks > 65536) {
    result.ok = false;
    result.error = "native compression requires num_blocks in [1,65536]";
    return result;
  }
  return result;
}

}  // namespace compqsim::compression
