// SimulationResult 的内部构造入口(simulate 专用;公共头不暴露内部状态类型)。
// run_id = 会话内集体分配的结果身份。
#pragma once

#include "compqsim/result.hpp"
#include "runtime/distribution.hpp"
#include "state/compressed_state.hpp"

#include <cstdint>

namespace compqsim {

SimulationResult make_simulation_result(CompressedState&& state,
                                        StageDistribution final_distribution,
                                        double global_phase, const RunStats& stats,
                                        const Options& options, std::uint64_t run_id);

}  // namespace compqsim
