// hip runtime 测试的 session main:simulate() 为 SPMD 集体(ADR 0008),
// 本目标经 run_mpi.sh 以 singleton(np=1)运行;多 rank 场景由 dist 测试
// 目标覆盖(tests/dist)。
#include <catch2/catch_session.hpp>

#include <cstdio>

#include <compqsim/execution_session.hpp>

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  std::printf("[rank %d/%d] hip runtime tests starting\n", info.rank, info.size);
  std::fflush(stdout);
  const int result = Catch::Session().run(argc, argv);
  compqsim::finalize_execution_session();
  return result;
}
