// dist 执行测试的 session main:整可执行一集体场景(qsim-test 规范),
// 经 run_mpi.sh 以 np∈{1,2,4,8} 注册。
#include <catch2/catch_session.hpp>

#include <cstdio>

#include <compqsim/execution_session.hpp>

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  std::printf("[rank %d/%d] dist exec tests starting\n", info.rank, info.size);
  std::fflush(stdout);
  const int result = Catch::Session().run(argc, argv);
  compqsim::finalize_execution_session();
  return result;
}
