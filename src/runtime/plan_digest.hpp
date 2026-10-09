// 计划指纹(ADR 0008 §5):对“影响数值结果的语义”做稳定哈希(FNV-1a),
// 各 rank 独立 plan 后 Allreduce MIN==MAX 校验。覆盖:电路摘要(含
// global_phase 与全部操作)、layout、全部 Stage 边界/inner/模板、数值相关
// Options(codec、abs_error_bound、block/group_qubits)。排除 rank 本地属性
// (device_id)与纯性能参数(聚合阈值、窗口预算)。纯函数,可单测。
#pragma once

#include <cstdint>

#include "compqsim/circuit.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

std::uint64_t plan_fingerprint(const Circuit& circuit, const ExecutionPlan& plan,
                               const Options& options);

}  // namespace compqsim
