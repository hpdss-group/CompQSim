// SimulationResult 内部部件包的完整定义(仅 src/runtime 内部 TU
// 共用;公开头 result.hpp 只前向声明 detail::SimulationResultParts)。
#pragma once

#include <cstdint>

#include "compqsim/options.hpp"
#include "compqsim/result.hpp"
#include "runtime/distribution.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {
namespace detail {

struct SimulationResultParts {
  CompressedState state;
  StageDistribution distribution;
  double global_phase = 0.0;
  RunStats stats;
  Options options;
  std::uint64_t run_id = 0;
  // 查询路径 ensure transport 用(计划 C7/C9):已解析设备 + 最小估算参数。
  int device_id = -1;
  std::uint64_t transport_fixed_context_bytes = 0;
  std::uint64_t transport_min_workspace_bytes = 0;
};

}  // namespace detail
}  // namespace compqsim
