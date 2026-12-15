// Benchmark-scale FP64 reference: thin policy wrapper over the audited
// test oracle in tests/support/reference_sim.hpp (single implementation of
// the gate formulas and index arithmetic). This namespace only pins the
// large-state policy: up to 32 qubits and an explicit byte budget, with
// OpenMP-parallel loops already in the shared implementation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../../tests/support/reference_sim.hpp"

namespace compqsim::large_reference {

inline constexpr unsigned kRefMaxQubits = test::kLargeRefMaxQubits;
inline constexpr std::uint64_t kDefaultMaxStateBytes = test::kDefaultMaxStateBytes;

using test::checked_state_bytes;

namespace ref_detail {
using test::ref_detail::bit_set;
}  // namespace ref_detail

inline std::vector<std::complex<double>> reference_statevector(
    const Circuit& circuit, std::uint64_t max_state_bytes = kDefaultMaxStateBytes) {
  return test::reference_statevector(circuit, max_state_bytes, kRefMaxQubits);
}

}  // namespace compqsim::large_reference
