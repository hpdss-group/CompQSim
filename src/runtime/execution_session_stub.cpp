// 执行会话 stub(COMPQSIM_WITH_MPI=OFF 时编入 compqsim):CPU 无 MPI 构建
// 没有分布式执行路径,会话 API 调用即抛错 —— 与 simulate stub 同语义,
// 编译期互斥(真实现位于 compqsim_dist,见 CMakeLists 条件源)。
#include "compqsim/execution_session.hpp"

#include <stdexcept>

namespace compqsim {
namespace {

[[noreturn]] void throw_stub() {
  throw std::runtime_error(
      "compqsim: execution session requires a build with COMPQSIM_WITH_MPI=ON");
}

}  // namespace

ExecutionSessionInfo initialize_execution_session(int& /*argc*/, char**& /*argv*/) {
  throw_stub();
}

ExecutionSessionInfo execution_session_info() { throw_stub(); }

bool execution_session_active() noexcept { return false; }

void finalize_execution_session() {}

}  // namespace compqsim
