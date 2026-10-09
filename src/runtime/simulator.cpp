// simulate():公共执行入口。主流程(先规划后分配,单上下文贯穿):
//   校验并解析配置 → 规划(生成期验证;单门不可容纳此时报错)
//   → 创建上下文并检查预算(按计划最大工作集位宽)
//   → 流式初始化 → 执行 → 构造结果(结果拥有最终编码状态)。
#include "compqsim/simulator.hpp"

#include <utility>

#include "backend/execution_context.hpp"
#include "compqsim/circuit_validation.hpp"
#include "planner/planner.hpp"
#include "runtime/result_factory.hpp"
#include "runtime/runtime.hpp"

namespace compqsim {

SimulationResult simulate(const Circuit& circuit, const Options& options) {
  options.validate();
  validate_circuit(circuit);

  const ExecutionPlan execution_plan = plan(circuit, options);  // 容量错误先于分配
  auto context = create_execution_context(options, execution_plan);
  CompressedState state = initialize_state(execution_plan.layout, options, *context);
  execute(execution_plan, state, options, *context);

  return make_simulation_result(std::move(state), circuit.global_phase,
                               context->stats(), options);
}

}  // namespace compqsim
