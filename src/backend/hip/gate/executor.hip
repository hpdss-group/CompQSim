// FP32 gate dispatch for AoS and split real/imaginary workspaces.
// Each prepared gate runs in order on the caller's stream.
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/gate/executor_internal.hpp"
#include "backend/hip/hip_error.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {
namespace {

constexpr unsigned kBlockThreads = 256;

unsigned full_blocks(std::uint64_t dim) {
  const std::uint64_t grid = (dim + kBlockThreads - 1) / kBlockThreads;
  return static_cast<unsigned>(std::min<std::uint64_t>(grid, 65535u));
}

template <WorkspaceLayout Layout>
__global__ void scale_state_kernel(ComplexView amps, std::uint64_t dim, float2 factor) {
  const std::uint64_t step = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += step) {
    const float2 a = load<Layout>(amps, i);
    store<Layout>(amps, i, make_float2(a.x * factor.x - a.y * factor.y,
                                       a.x * factor.y + a.y * factor.x));
  }
}


}  // namespace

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
    executor_detail::apply_gates_soa(amps, dim, gates, count, stream, plan_hits);
  else if (dim >= (std::uint64_t{1} << 24))
    executor_detail::apply_gates_aos_streaming(amps, dim, gates, count, stream, plan_hits);
  else
    executor_detail::apply_gates_aos_cached(amps, dim, gates, count, stream, plan_hits);
}

void apply_gates(float2* amps, std::size_t dim, const PreparedGate* gates, std::size_t count,
                 hipStream_t stream, GatePlanHitCounters* plan_hits) {
  apply_gates({amps, nullptr, nullptr}, dim, gates, count, stream, WorkspaceLayout::kAoS,
              plan_hits);
}

}  // namespace compqsim::backend::hip
