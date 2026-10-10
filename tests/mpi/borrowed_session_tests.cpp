// 借用模式契约(独立可执行):调用者先 MPI_Init → initialize 借用
// (kBorrowed)→ finalize 只清理本库资源、不调用 MPI_Finalize —— 证据:
// finalize 之后本进程仍能成功执行 MPI_Barrier 并自行 MPI_Finalize。
#include <cstdio>

#include <mpi.h>

#include <compqsim/execution_session.hpp>

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (info.mode != compqsim::ExecutionSessionMode::kBorrowed || info.rank != rank ||
      info.size != size) {
    std::fprintf(stderr, "[rank %d] borrowed mode mismatch\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 2);
  }
  compqsim::finalize_execution_session();

  // 借用 finalize 后 MPI 仍可用(未被动 finalize),且调用者通信域完好:
  // WORLD 上实际收发一次数据(root 广播),载荷不被库的资源释放破坏。
  int payload = rank;
  MPI_Bcast(&payload, 1, MPI_INT, 0, MPI_COMM_WORLD);
  if (payload != 0) {
    std::fprintf(stderr, "[rank %d] caller Bcast corrupted after library finalize\n", rank);
    MPI_Abort(MPI_COMM_WORLD, 3);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
  std::printf("[rank %d] borrowed session OK\n", rank);
  return 0;
}
