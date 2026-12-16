// FP32 gate dispatch for AoS and split real/imaginary workspaces.
// Each prepared gate runs in order on the caller's stream.
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/hip_error.hpp"
#include "backend/hip/gate/cross_program.hpp"
#include "backend/hip/gate/reflected_program.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {
namespace {

static_assert(sizeof(float2) == 8, "float2 must be 8 bytes (re + im floats)");
static_assert(offsetof(float2, y) == sizeof(float), "float2.y must follow float2.x");

constexpr unsigned kBlockThreads = 256;

#include "backend/hip/gate/executor_ops.inc"
#include "backend/hip/gate/executor_phase.inc"
#include "backend/hip/gate/executor_exchange.inc"
#include "backend/hip/gate/executor_two_bit.inc"
#include "backend/hip/gate/executor_dispatch.inc"
#include "backend/hip/gate/executor_permutation.inc"
#include "backend/hip/gate/executor_programs.inc"
}  // namespace

std::uint64_t fused_gate_traffic(const PreparedGate* gates, std::size_t count, unsigned width) {
  return apply_gates_impl<false, WorkspaceLayout::kAoS, true>(
      {}, std::size_t{1} << width, gates, count, nullptr, nullptr);
}

void scale_state(ComplexView amps, std::uint64_t dim, std::complex<double> factor,
                 hipStream_t stream, WorkspaceLayout layout) {
  if (layout != WorkspaceLayout::kAoS && layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unknown gate workspace layout");
  const auto f = make_float2(static_cast<float>(factor.real()), static_cast<float>(factor.imag()));
  const auto blocks = dim3(full_blocks(dim));
  if (layout == WorkspaceLayout::kSoA)
    scale_state_kernel<WorkspaceLayout::kSoA><<<blocks, dim3(kBlockThreads), 0, stream>>>(amps, dim, f);
  else
    scale_state_kernel<WorkspaceLayout::kAoS><<<blocks, dim3(kBlockThreads), 0, stream>>>(amps, dim, f);
  hip_check(hipGetLastError(), "scale kernel launch");
  return;
}

void apply_gates(ComplexView amps, std::size_t dim, const PreparedGate* gates, std::size_t count,
                 hipStream_t stream, WorkspaceLayout layout,
                 GatePlanHitCounters* plan_hits) {
  if (layout != WorkspaceLayout::kAoS && layout != WorkspaceLayout::kSoA)
    throw std::invalid_argument("compqsim: unknown gate workspace layout");
  check_apply_args(layout == WorkspaceLayout::kAoS ? static_cast<const void*>(amps.aos)
                                                : static_cast<const void*>(amps.real),
                   dim, gates, count);
  if (count == 0) return;
  if (layout == WorkspaceLayout::kSoA && (!amps.imaginary || amps.real == amps.imaginary))
    throw std::invalid_argument("compqsim: SoA gates require distinct real and imaginary planes");
  // Select once per gate sequence. Smaller states benefit from cached access.
  if (layout == WorkspaceLayout::kSoA)
    apply_gates_impl<false, WorkspaceLayout::kSoA>(amps, dim, gates, count, stream, plan_hits);
  else if (dim >= (std::uint64_t{1} << 24))
    apply_gates_impl<true, WorkspaceLayout::kAoS>(amps, dim, gates, count, stream, plan_hits);
  else
    apply_gates_impl<false, WorkspaceLayout::kAoS>(amps, dim, gates, count, stream, plan_hits);
  return;
}

void apply_gates(float2* amps, std::size_t dim, const PreparedGate* gates, std::size_t count,
                 hipStream_t stream, GatePlanHitCounters* plan_hits) {
  apply_gates({amps, nullptr, nullptr}, dim, gates, count, stream, WorkspaceLayout::kAoS,
              plan_hits);
  return;
}

}  // namespace compqsim::backend::hip
