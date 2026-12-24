// session 类测试可执行体的共用 main 实现(唯一定义):整可执行一集体场景,
// 会话初始化贯穿全部用例(单次 init/finalize)。各目标的 main.cpp 仅保留
// 一行调用(tests/dist、tests/mpi、tests/hip/mpi 三份原近逐字复制合一)。
#pragma once

#include <catch2/catch_session.hpp>

#include <cstdio>

#include <compqsim/execution_session.hpp>

namespace compqsim::test {

inline int run_catch_with_session(const char* label, int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const ExecutionSessionInfo info = initialize_execution_session(argc_ref, argv_ref);
  std::printf("[rank %d/%d] %s starting\n", info.rank, info.size, label);
  std::fflush(stdout);
  const int result = Catch::Session().run(argc, argv);
  finalize_execution_session();
  return result;
}

}  // namespace compqsim::test
