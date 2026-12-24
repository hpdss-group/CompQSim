// Final Native capability matrix shared by startup and direct execution.
// HIP/MPI-free; returns a stable error for collective startup aggregation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "compqsim/options.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"

namespace compqsim::compression {

// Matches StateLayout's byte-size limit (2^59 * 8 = 2^62); block width stays
// in [1, 28] for the u32 block amplitude/payload formats.
inline constexpr std::size_t kMaxNativeQubits = 59;

struct NativeMatrixCheck {
  bool ok = true;
  std::string error;
};

inline NativeMatrixCheck validate_native_matrix(const Options& options,
                                                std::size_t num_qubits,
                                                std::uint32_t block_qubits,
                                                std::uint64_t blocks) {
  NativeMatrixCheck result;
  if (options.codec != "raw" && options.codec != "native") {
    result.ok = false;
    result.error = "unsupported codec for native execution: " + options.codec;
    return result;
  }
  const std::uint32_t b = block_qubits;
  if (b < 1 || b > 28) {
    result.ok = false;
    result.error = "native compression requires block_qubits in [1,28]";
    return result;
  }
  if (b > num_qubits) {
    result.ok = false;
    result.error = "native compression requires block_qubits <= num_qubits";
    return result;
  }
  if (options.codec == "raw") {
    if (num_qubits == 0 || num_qubits > kMaxQubits) {
      result.ok = false;
      result.error = "raw execution requires num_qubits in [1,63]";
      return result;
    }
  } else {
    const double budget = options.fidelity_error_budget;
    if (!(budget > 0.0 && budget < 1.0)) {
      result.ok = false;
      result.error =
          "native compression requires fidelity_error_budget in (0,1); use codec=raw for exact storage";
      return result;
    }
    if (num_qubits == 0 || num_qubits > kMaxNativeQubits) {
      result.ok = false;
      result.error = "native compression requires num_qubits in [1,59]";
      return result;
    }
  }
  if (blocks == 0) {
    result.ok = false;
    result.error = "native compression requires num_blocks >= 1";
    return result;
  }
  return result;
}

}  // namespace compqsim::compression
