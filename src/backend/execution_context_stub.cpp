// 链接期工厂的 CPU 构建实现:生产执行路径唯一 = HIP,
// 未编入 HIP 后端时明确报错,不提供替代执行路径。
#include "backend/execution_context.hpp"

#include <stdexcept>
#include <string>

namespace compqsim {

std::unique_ptr<ExecutionContext> create_execution_context(
    const Options&, const ExecutionPlan&,
    const std::vector<compression::TemplateHintRecipe>&,
    const compression::RuntimeSwitches&, std::size_t,
    const std::vector<pauli_orbit::Mask>*) {
  throw std::runtime_error(
      "compqsim: HIP backend not built; production execution requires "
      "COMPQSIM_BUILD_HIP=ON and linking compqsim_hip");
}

std::unique_ptr<QueryContext> create_query_context(const Options&,
                                                        const StateLayout&) {
  throw std::runtime_error(
      "compqsim: HIP backend not built; query decode requires "
      "COMPQSIM_BUILD_HIP=ON and linking compqsim_hip");
}

ContextMemoryEstimate estimate_context_memory(
    const Options&, const ExecutionPlan&, const ContextMemorySnapshot&, bool,
    const std::vector<pauli_orbit::Mask>*) {
  throw std::runtime_error(
      "compqsim: HIP backend not built; context memory estimate unavailable");
}

int available_device_count() { return 0; }

std::string device_physical_id(int) {
  throw std::runtime_error("compqsim: HIP backend not built; no device physical id");
}

NativePlanLimits native_plan_limits(const Options&, bool) {
  throw std::runtime_error("compqsim: HIP backend not built; native plan limits unavailable");
}

std::uint64_t native_stage_traffic(const Stage&, const StateLayout&, std::uint64_t) {
  throw std::runtime_error("compqsim: HIP backend not built; native stage traffic unavailable");
}

}  // namespace compqsim
