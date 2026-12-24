// dist 执行测试的 session main:整可执行一集体场景(qsim-test 规范),
// 经 run_mpi.sh 以 np∈{1,2,4,8} 注册。
#include "support/session_main.hpp"

int main(int argc, char** argv) {
  return compqsim::test::run_catch_with_session("dist exec tests", argc, argv);
}
