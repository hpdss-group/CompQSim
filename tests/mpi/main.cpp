// compqsim_mpi_tests 自定义 main:会话初始化贯穿全部测试用例(单次
// init/finalize;用例内不得自行 finalize)。MPI 程序一可执行一集体场景。
#include <catch2/catch_session.hpp>

#include <cstdio>

#include <compqsim/execution_session.hpp>

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  compqsim::initialize_execution_session(argc_ref, argv_ref);
  const compqsim::ExecutionSessionInfo info = compqsim::execution_session_info();
  std::printf("[rank %d/%d] compqsim_mpi_tests starting\n", info.rank, info.size);
  std::fflush(stdout);
  const int result = Catch::Session().run(argc, argv);
  compqsim::finalize_execution_session();
  return result;
}
