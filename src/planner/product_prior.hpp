// Per-stage product priors derived from the simplified circuit alone.
//
// For each qubit j the propagation keeps one record (a_j, b_j, M_j):
// for every global index i with bit j clear,
//
//   a_j * x_{i | 2^j} = (-1)^popcount(M_j & i) * b_j * x_i
//
// in the ideal (infinite precision) state obtained by applying the gates
// processed so far to |0...0>. A record becomes invalid whenever a gate
// mixes amplitudes its ratio depends on; invalid records never regain
// validity (SWAP only moves records). At each stage boundary the low
// block bits are frozen into a StageProductPrior when every low bit is
// known and no free bit depends on another free bit. These records only
// nominate Product fits; exactness is always judged on the actual FP32
// block amplitudes at encode time.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "compqsim/circuit.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

struct ProductBitPrior {
  bool valid = false;
  std::complex<double> a{1.0, 0.0};
  std::complex<double> b{0.0, 0.0};
  std::uint64_t mask = 0;  // M_j over global qubit indices
};

// Frozen low-block-width record for one stage. `bits` holds exactly
// block_qubits entries when present; support_mask/support_value mark the
// globally fixed low bits and free_mask the remaining low bits.
struct StageProductPrior {
  bool present = false;
  std::uint32_t block_qubits = 0;
  std::uint64_t support_mask = 0;
  std::uint64_t support_value = 0;
  std::uint64_t free_mask = 0;
  std::vector<ProductBitPrior> bits;
};

// Propagates the records through effective_circuit.ops and freezes one
// prior per plan stage at stage.last_op. Stages whose low bits are not
// fully known, have a doubly-zero or non-finite branch, or have a free
// bit depending on another free bit get a non-present prior. The result
// always has plan.stages.size() entries (empty when there are no stages).
std::vector<StageProductPrior> build_stage_product_priors(const Circuit& effective_circuit,
                                                          const ExecutionPlan& plan);

// Deterministic host-memory accounting for the frozen stage table: one
// upper-bound record per stage regardless of which stages are present,
// so estimates and allocations agree by construction.
inline std::uint64_t stage_product_prior_accounting_bytes(std::size_t stage_count,
                                                          std::uint32_t block_qubits) {
  return std::uint64_t(stage_count) *
         (sizeof(StageProductPrior) +
          std::uint64_t(block_qubits) * sizeof(ProductBitPrior));
}

}  // namespace compqsim
