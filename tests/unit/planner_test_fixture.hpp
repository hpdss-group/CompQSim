#pragma once
// 保守 Planner / 门语义 / 两层验证契约测试(HIP-free)。
// 覆盖:语义表逐门断言、planner 属性(区间覆盖/保序/I 跳过/容量/CX 角色/
// 映射)、不可变与可追踪、多配置反复规划、单门超容量报错、
// 执行前验证与生成期验证对损坏计划的拒绝。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>

#include <utility>
#include <vector>

#include "compqsim/circuit_builder.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"
#include "planner/gate_semantics.hpp"
#include "planner/plan_validation.hpp"
#include "planner/planner.hpp"
#include "support/circuit_compare.hpp"
#include "runtime/schedule_cost.hpp"
#include "runtime/parity_selection.hpp"

using compqsim::Circuit;
using compqsim::CircuitBuilder;
using compqsim::ExecutionPlan;
using compqsim::GateOp;
using compqsim::GateType;
using compqsim::Options;
using compqsim::PlanConfig;
using compqsim::Stage;
using compqsim::StageOp;
using compqsim::mixing_qubits;
using compqsim::condition_qubits;
using compqsim::plan;
using compqsim::resolve_plan_config;
using compqsim::validate_plan_against_circuit;
using compqsim::validate_plan_for_execute;


inline void check_semantics(GateType type, std::vector<std::uint32_t> qubits,
                            std::vector<double> params, std::vector<std::uint32_t> want_mix,
                            std::vector<std::uint32_t> want_cond) {
  GateOp op;
  op.type = type;
  op.qubits = std::move(qubits);
  for (std::size_t i = 0; i < params.size() && i < 3; ++i) {
    op.params[i] = params[i];
  }
  CHECK(mixing_qubits(op) == want_mix);
  CHECK(condition_qubits(op) == want_cond);
}
