// 运行时档 GroupStream 测试共享脚手架:组输入收集与"接纳→六步推进
// →逐块输出收集"样板。误用路径(在途 take_output 抛出)需要裸
// GroupOperation 状态机,由用例自行按槽序驱动,只用 group_inputs。
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/group_stream.hpp"
#include "runtime/runtime.hpp"
#include "state/compressed_state.hpp"

namespace compqsim::test {

// 组 g 的输入块指针视图(块持有者仍是 state)。
inline std::vector<const compqsim::codec::CompressedBlock*> group_inputs(
    const compqsim::CompressedState& state, const compqsim::BlockGroupIterator& it,
    std::uint64_t g) {
  std::vector<const compqsim::codec::CompressedBlock*> inputs;
  for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
    inputs.push_back(&state.read_held(it.block_id(g, r)));
  }
  return inputs;
}

// 单组顺序流:接纳组 g → 推进至完成 → 返回逐块收集的输出(槽位序)。
// max_active=1(组末完成;与 P0 同一引擎)。结束时 drain 保证设备收尾。
inline std::vector<compqsim::codec::CompressedBlock> run_group_to_completion(
    const compqsim::Stage& stage, const compqsim::StagePreparation& prep,
    const compqsim::BlockGroupIterator& it, std::uint64_t g,
    const compqsim::Options& options, compqsim::ExecutionContext& context,
    const compqsim::CompressedState& state) {
  std::vector<compqsim::codec::CompressedBlock> outputs;
  struct CollectSink final : compqsim::GroupStreamSink {
    explicit CollectSink(std::vector<compqsim::codec::CompressedBlock>& sink,
                         std::vector<compqsim::Ticket>& leases)
        : out(&sink), leases(&leases) {}
    void on_output(compqsim::codec::CompressedBlock&& block,
                   compqsim::Ticket lease) override {
      out->push_back(std::move(block));
      if (lease.valid()) {
        leases->push_back(lease);  // 设备源读取票据:drain 后销毁
      }
    }
    void on_group_complete(std::uint64_t) override {}

    std::vector<compqsim::codec::CompressedBlock>* out;
    std::vector<compqsim::Ticket>* leases;
  };
  std::vector<compqsim::Ticket> leases;
  CollectSink sink(outputs, leases);
  compqsim::GroupStream stream(stage, prep, it, options, context,
                               state.storage_set(), 1, sink);
  // 测试默认 Host 输出(与旧脚手架语义一致:设备输出偏好由生产驱动
  // 路径单独覆盖)。
  if (!stream.try_admit(g, group_inputs(state, it, g), {})) {
    FAIL("run_group_to_completion: group inadmissible (engine budget)");
  }
  while (!stream.empty()) {
    stream.advance();
  }
  stream.finish();
  context.drain();
  for (const compqsim::Ticket lease : leases) {
    context.ticket_destroy(lease);
  }
  leases.clear();
  return outputs;
}

}  // namespace compqsim::test
