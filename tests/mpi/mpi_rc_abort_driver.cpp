// MPI 返回码回归驱动:借用会话装 MPI_ERRORS_RETURN 后以无效 root 调用
// broadcast_bytes。旧实现吞掉 MPI_Bcast 返回码并静默返回(缓冲区保持
// 原样);新实现必须在失败点经作业级中止终止。验收脚本断言进程未正常
// 返回且 stderr 带 "MPI call failed" 标记。
#include <cstdio>
#include <vector>

#include <mpi.h>

#include <compqsim/execution_session.hpp>
#include "communication/mpi_internal.hpp"
#include "communication/mpi_session.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  compqsim::initialize_execution_session(argc_ref, argv_ref);
  MPI_Comm_set_errhandler(compqsim::communication::detail::session_comm(),
                          MPI_ERRORS_RETURN);
  std::vector<std::byte> buffer = {std::byte{1}, std::byte{2}, std::byte{3}};
  compqsim::communication::broadcast_bytes(buffer, 999);
  std::printf("mpi_rc_abort_driver: broadcast_bytes returned (rc swallowed)\n");
  std::fflush(stdout);
  compqsim::finalize_execution_session();
  return 0;
}
