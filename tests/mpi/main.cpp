// compqsim_mpi_tests 自定义 main:会话初始化贯穿全部测试用例(单次
// init/finalize;用例内不得自行 finalize)。MPI 程序一可执行一集体场景。
#include "support/session_main.hpp"

int main(int argc, char** argv) {
  return compqsim::test::run_catch_with_session("compqsim_mpi_tests", argc, argv);
}
