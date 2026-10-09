// simulate() stub(COMPQSIM_WITH_MPI=OFF 时编入 compqsim):唯一执行路径
// 是分布式引擎(ADR 0008),无 MPI 构建没有执行路径,调用即抛错 —— 与
// execution_context_stub 同语义,编译期互斥(真实现位于 compqsim_dist)。
#include "compqsim/simulator.hpp"

#include <stdexcept>

namespace compqsim {

SimulationResult simulate(const Circuit&, const Options&) {
  throw std::runtime_error(
      "compqsim: execution engine not built (requires COMPQSIM_BUILD_HIP=ON and "
      "COMPQSIM_WITH_MPI=ON)");
}

}  // namespace compqsim
