// finalize 前置守卫契约(独立可执行,np=1/2):存在未完成交换轮
//(begin 后未 complete)时 finalize 抛 std::invalid_argument、会话保持活跃且
// 通信域未释放;完成该轮后 finalize 正常,重复 finalize 为 no-op。
// 证据链:抛错 → active() 仍真 → complete() 仍能集体完成 → finalize 成功。
#include <cstdio>
#include <stdexcept>

#include <compqsim/execution_session.hpp>
#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_session.hpp"
#include "communication/rccl_exchange.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/memory_payload_port.hpp"
#include "runtime/transport_setup.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);

  int device_id = -1;
  compqsim::bulk::DeviceBulkTransport* transport = nullptr;
  if (info.size > 1) {
    const int visible = compqsim::available_device_count();
    if (visible < 1) {
      std::printf("[rank %d] SKIP: no visible device for RCCL round\n", info.rank);
      compqsim::finalize_execution_session();
      return 77;
    }
    device_id = compqsim::resolve_device_id(-1, visible, info.local_rank);
    compqsim::runtime::SessionTransportRequest request;
    request.device_id = device_id;
    compqsim::runtime::ensure_session_transport(request);
    transport = compqsim::communication::detail::session_bulk_slot().transport.get();
  }

  compqsim::communication::RcclExchangeConfig cfg;
  cfg.device_id = device_id;
  compqsim::runtime::MemoryPayloadPort payload_port;
  compqsim::communication::RcclBlockExchange exchange(transport, &payload_port, cfg);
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
