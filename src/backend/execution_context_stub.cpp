// 链接期工厂的 CPU 构建实现:生产执行路径唯一 = HIP,
// 未编入 HIP 后端时明确报错,不提供替代执行路径。
#include "backend/execution_context.hpp"
#include "backend/backend_info.hpp"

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

// 与 query_devices 同口径(Phase 4 统一):计数 = 可查询设备数。
// CPU 构建为单个宿主伪设备(1);HIP 构建由 context_devices.hip 提供
// 真实计数。绑定解析放行后由上方工厂以运行期错误拒绝执行(同一
// 执行类错误边界),不再在解析层产生第二套"无设备"口径。
int available_device_count() {
  return static_cast<int>(backend::query_devices().size());
}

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
