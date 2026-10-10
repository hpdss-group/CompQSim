// 挂起驱动(独立可执行,仅验收脚本以短超时调用):rank 0 初始化后永久
// 睡眠,不参与任何集合;其余 rank 阻塞在集合调用 —— 作业整体悬挂,由
// 启动层的 timeout 终止。用于验收"运行超时可诊断、不永久等待"以及
// 超时后远端进程清理检查。刻意不做任何清理:清理是启动层的被测对象。
#include <chrono>
#include <cstdio>
#include <thread>

#include <compqsim/execution_session.hpp>
#include "communication/mpi_session.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  if (info.rank == 0) {
    std::printf("HANG rank=0 sleeping forever (by design)\n");
    std::fflush(stdout);
    for (;;) {
      std::this_thread::sleep_for(std::chrono::hours(24));
    }
  }
  // 其余 rank:进入集合等待 rank 0(永不到达)→ 悬挂。
  compqsim::communication::session_barrier();
  std::printf("HANG rank=%d unreachable\n", info.rank);
  compqsim::finalize_execution_session();
  return 0;
}
