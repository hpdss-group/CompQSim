// SimulationResult 的内部构造入口(simulate 专用;公共头不暴露内部状态类型)。
#pragma once

#include "compqsim/result.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

SimulationResult make_simulation_result(CompressedState&& state, double global_phase,
                                        const RunStats& stats, const Options& options);

}  // namespace compqsim
