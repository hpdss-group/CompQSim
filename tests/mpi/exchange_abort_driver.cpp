// 交换中止路径驱动(独立可执行,仅验收脚本调用,Release 腿):以与
// simulate() 执行区相同的异常边界(本 rank 诊断 + session_abort(42))
// 处理交换 begin 的本地失败(dst 越界,Release 构建在
// begin 内直接抛出)。预期:作业非零退出、输出含失败标记行且无残留
// 进程 —— 验收口径为 marker ≥ 1(Abort 时序下 stderr 不保证逐 rank
// 可达,不要求两 rank 标记齐备)。
// 注意:仅 Release 腿调用 —— 契约构建的本地失败延迟到 complete() 的
// 就绪确认,begin 不抛,本驱动会误报 "unexpectedly succeeded"。
#include <cstdio>

#include <vector>

#include <compqsim/execution_session.hpp>
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "runtime/memory_payload_port.hpp"
#include "communication/mpi_session.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);

  compqsim::communication::ExchangeConfig cfg;
  compqsim::runtime::MemoryPayloadPort payload_port;
  compqsim::communication::MpiBlockExchange exchange(cfg, payload_port);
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
