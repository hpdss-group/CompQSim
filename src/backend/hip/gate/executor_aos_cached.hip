#include "backend/hip/gate/executor_internal.hpp"
#include "backend/hip/gate/executor_kernels.hpp"

namespace compqsim::backend::hip {

std::uint64_t fused_gate_traffic(const PreparedGate* gates, std::size_t count, unsigned width) {
  return executor_detail::apply_gates_impl<false, WorkspaceLayout::kAoS, true>(
      {}, std::size_t{1} << width, gates, count, nullptr, nullptr);
}

namespace executor_detail {
void apply_gates_aos_cached(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                            std::size_t count, hipStream_t stream,
                            GatePlanHitCounters* plan_hits) {
  apply_gates_impl<false, WorkspaceLayout::kAoS>(amps, dim, gates, count, stream, plan_hits);
}
}  // namespace executor_detail

}  // namespace compqsim::backend::hip
