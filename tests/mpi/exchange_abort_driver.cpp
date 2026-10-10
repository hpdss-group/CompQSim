// 交换中止路径驱动(独立可执行,仅验收脚本调用,Release 腿):以与
// simulate() 执行区相同的异常边界(本 rank 诊断 + session_abort(42),
// ADR 0009 §6)处理交换 begin 的本地失败(dst 越界,Release 构建在
// begin 内直接抛出)。预期:作业非零退出、两 rank 均被终止、输出含
// 失败标记行。用于验收"穿真实交换实现的失败 → 作业级退出"。
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <compqsim/execution_session.hpp>
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "communication/mpi_session.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);

  compqsim::communication::ExchangeConfig cfg;
  compqsim::communication::MpiBlockExchange exchange(cfg);
  std::vector<compqsim::communication::OutboundBlocks> bad;
  compqsim::communication::OutboundBlocks out;
  out.dst = -1;  // 越界:Release 构建在 begin 内本地抛出(单 rank 失败)
  bad.push_back(std::move(out));

  try {
    auto op = exchange.begin(std::move(bad));
    (void)op;
    std::fprintf(stderr, "[rank %d] ABORT-DRIVER begin unexpectedly succeeded\n", info.rank);
    return 1;
  } catch (const std::exception& e) {
    // 与 simulate 执行区一致的中止边界:本 rank 诊断 + 作业级 Abort。
    std::fprintf(stderr, "[rank %d] ABORT-MARKER unrecoverable failure: %s\n", info.rank,
                 e.what());
    std::fflush(stderr);
    compqsim::communication::session_abort(42);
  }
  return 0;  // 不可达(session_abort 不返回)
}
