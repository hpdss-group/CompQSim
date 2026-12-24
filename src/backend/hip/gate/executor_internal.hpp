#pragma once

#include "backend/hip/gate/executor.hpp"

#include <cstddef>
#include <cstdint>

namespace compqsim::backend::hip::executor_detail {

void apply_gates_aos_cached(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                            std::size_t count, hipStream_t stream,
                            GatePlanHitCounters* plan_hits);
void apply_gates_aos_streaming(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                               std::size_t count, hipStream_t stream,
                               GatePlanHitCounters* plan_hits);
void apply_gates_soa(ComplexView amps, std::size_t dim, const PreparedGate* gates,
                     std::size_t count, hipStream_t stream,
                     GatePlanHitCounters* plan_hits);

}  // namespace compqsim::backend::hip::executor_detail
