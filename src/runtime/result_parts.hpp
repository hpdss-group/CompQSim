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
};

}  // namespace detail
}  // namespace compqsim
