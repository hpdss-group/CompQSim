// 运行时档 GroupOperation 测试共享脚手架:组输入收集与"构造→轮询推进
// →取输出"样板。此前三处逐字重复(runtime_raw 的 run_group、
// memory_device 的两段 bind/advance 循环),漂移风险已在 device_id 上
// 发生过一次。误用路径(在途 take_outputs 抛出)需要裸 GroupOperation,
// 由用例自行构造,只用 group_inputs。
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "compression/block_format.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/runtime.hpp"
#include "state/compressed_state.hpp"

namespace compqsim::test {

// 组 g 的输入块指针视图(块持有者仍是 state)。
inline std::vector<const compqsim::compression::CompressedBlock*> group_inputs(
    const compqsim::CompressedState& state, const compqsim::BlockGroupIterator& it,
    std::uint64_t g) {
  std::vector<const compqsim::compression::CompressedBlock*> inputs;
  for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
    inputs.push_back(&state.read_held(it.block_id(g, r)));
  }
  return inputs;
}

// 构造组 g 的 GroupOperation 并轮询推进至完成,返回其输出块。
inline std::vector<compqsim::compression::CompressedBlock> run_group_to_completion(
    const compqsim::Stage& stage, const compqsim::StagePreparation& prep,
    const compqsim::BlockGroupIterator& it, std::uint64_t g,
    const compqsim::Options& options, compqsim::ExecutionContext& context,
    const compqsim::CompressedState& state) {
  const auto capacity_bound =
      compression::max_encoded_bytes(options.codec, it.layout().block_qubits);
  compqsim::GroupOperation op(stage, prep, it, g, options, context, capacity_bound,
                              group_inputs(state, it, g), false);
  while (!op.advance()) {
  }
  return op.take_outputs();
}

}  // namespace compqsim::test
