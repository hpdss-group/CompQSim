// finalize 前置守卫契约(独立可执行,np=1 经 wrapper):存在未完成交换轮
//(begin 后未 complete)时 finalize 抛 std::invalid_argument、会话保持活跃且
// 通信域未释放;完成该轮后 finalize 正常,重复 finalize 为 no-op。
// 证据链:抛错 → active() 仍真 → complete() 仍能集体完成 → finalize 成功。
#include <cstdio>
#include <stdexcept>


#include <compqsim/execution_session.hpp>
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "runtime/memory_payload_port.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);

  compqsim::communication::ExchangeConfig cfg;
  compqsim::runtime::MemoryPayloadPort payload_port;
  compqsim::communication::MpiBlockExchange exchange(cfg, payload_port);
  compqsim::communication::ExchangeOperation op = exchange.begin({});  // 空意图:合法开启一轮

  bool threw = false;
  try {
    compqsim::finalize_execution_session();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  if (!threw) {
    std::fprintf(stderr, "[rank %d] finalize with open round did not throw\n", info.rank);
    return 1;
  }
  if (!compqsim::execution_session_active()) {
    std::fprintf(stderr, "[rank %d] session inactive after rejected finalize\n", info.rank);
    return 1;
  }
  if (!op.complete().empty()) {  // 集体完成该轮;空意图 → 空结果
    std::fprintf(stderr, "[rank %d] unexpected blocks in empty exchange\n", info.rank);
    return 1;
  }
  compqsim::finalize_execution_session();  // 计数归零后正常关闭
  compqsim::finalize_execution_session();  // no-op,不得抛
  std::printf("[rank %d] finalize open-round guard OK\n", info.rank);
  return 0;
}
