#include "backend/hip/gate/executor_internal.hpp"
#include "backend/hip/gate/executor_kernels.hpp"

namespace compqsim::backend::hip::executor_detail {

void apply_gates_aos_streaming(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                               std::size_t count, hipStream_t stream,
                               GatePlanHitCounters* plan_hits) {
  apply_gates_impl<true, WorkspaceLayout::kAoS>(amps, dim, gates, count, stream, plan_hits);
}

}  // namespace compqsim::backend::hip::executor_detail
