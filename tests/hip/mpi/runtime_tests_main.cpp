// hip runtime 测试的 session main:simulate() 为 SPMD 集体,
// 本目标经 run_mpi.sh 以 singleton(np=1)运行;多 rank 场景由 dist 测试
// 目标覆盖(tests/dist)。
#include "support/session_main.hpp"

int main(int argc, char** argv) {
  return compqsim::test::run_catch_with_session("hip runtime tests", argc, argv);
}
