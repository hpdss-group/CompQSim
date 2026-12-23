// 通信域隔离测试(np=2 经 wrapper):调用者在 MPI_COMM_WORLD 上以与库
// 目录协议相同的 tag(稀疏基 20)互相收发,期间穿插一轮真实库交换 ——
// 借用模式下库 finalize 后调用者通信的存活只证明"不错误 finalize",本测试
// 进一步证明 dup 通信域的上下文隔离:同 tag 双向流量互不串扰、载荷完好。
// 库侧经 RcclBlockExchange(MPI 目录同 tag、会话 dup 通信域;载荷走 RCCL)。
#include <cstdio>
#include <vector>

#include <mpi.h>

#include <compqsim/execution_session.hpp>
#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_session.hpp"
#include "communication/rccl_exchange.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/memory_payload_port.hpp"
#include "runtime/transport_setup.hpp"
#include "memory/memory_manager.hpp"
#include "support/block_fixture.hpp"

namespace {

constexpr int kCallerTag = 20;  // 与库目录稀疏 tag 基相同 —— 刻意制造潜在串扰条件

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0, size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (size != 2) {
    if (rank == 0) {
      std::fprintf(stderr, "comm isolation test requires np=2 (got %d)\n", size);
    }
    MPI_Finalize();
    return 2;
  }
  const int peer = 1 - rank;

  int& argc_ref = argc;
  char**& argv_ref = argv;
  compqsim::initialize_execution_session(argc_ref, argv_ref);

  // 两个进程一起决定是否跳过，避免退出时仍有未接收的 WORLD 消息。
  const int visible = compqsim::available_device_count();
  int min_visible = 0;
  MPI_Allreduce(&visible, &min_visible, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
  if (min_visible < 1) {
    std::printf("[rank %d] SKIP: missing device on at least one RCCL rank\n", rank);
    compqsim::finalize_execution_session();
    MPI_Finalize();
    return 77;
  }

  // 先发出 WORLD 消息，在同 tag 的库交换完成后再接收它。
  const int caller_send = 0xC0FFEE + rank;
  int caller_got = 0;
  MPI_Request send_req;
  MPI_Isend(&caller_send, 1, MPI_INT, peer, kCallerTag, MPI_COMM_WORLD, &send_req);

  const int device_id = compqsim::resolve_device_id(
      -1, visible, compqsim::execution_session_info().local_rank);
  {
    compqsim::runtime::SessionTransportRequest request;
    request.device_id = device_id;
    compqsim::runtime::ensure_session_transport(request);
  }
  compqsim::communication::RcclExchangeConfig cfg;
  cfg.device_id = device_id;
  compqsim::runtime::MemoryPayloadPort payload_port;
  compqsim::communication::RcclBlockExchange exchange(
      compqsim::communication::detail::session_bulk_slot().transport.get(), &payload_port, cfg);
  std::vector<compqsim::communication::OutboundBlocks> outbound;
  compqsim::communication::OutboundBlocks out;
  out.dst = peer;
  auto block = compqsim::test::raw_block(
      static_cast<std::uint64_t>(100 + rank),
      std::byte{static_cast<std::uint8_t>(0x40 + rank)}, 16);
  out.blocks.push_back(&block);
  outbound.push_back(std::move(out));
  auto received = exchange.begin(std::move(outbound)).complete();

  // 调用者流量完成:载荷必须完好且不与库消息串扰。
  MPI_Recv(&caller_got, 1, MPI_INT, peer, kCallerTag, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  MPI_Wait(&send_req, MPI_STATUS_IGNORE);

  bool ok = true;
  if (caller_got != 0xC0FFEE + peer) {
    std::fprintf(stderr, "[rank %d] caller WORLD traffic corrupted: got %#x want %#x\n",
                 rank, caller_got, 0xC0FFEE + peer);
    ok = false;
  }
  bool payload_ok = received.size() == 1 &&
                    received[0].id == static_cast<std::uint64_t>(100 + peer) &&
                    received[0].meta.payload_len == 16;
  if (payload_ok) {
    const std::byte want = std::byte{static_cast<std::uint8_t>(0x40 + peer)};
    if (received[0].payload.tier == compqsim::MemoryTier::kDevice) {
      char got = 0;
      compqsim::memory::MemoryManager::instance().device_allocator(device_id)->copy_d2h(
          compqsim::memory::MemoryManager::instance().device_read(received[0].payload),
          &got, 1);
      payload_ok = static_cast<std::byte>(got) == want;
    } else {
      payload_ok = compqsim::memory::block_payload_read(received[0])[0] == want;
    }
  }
  if (!payload_ok) {
    std::fprintf(stderr, "[rank %d] library exchange payload corrupted\n", rank);
    ok = false;
  }

  compqsim::finalize_execution_session();
  // 库 finalize 后调用者 WORLD 通信仍然可用(借用语义)。
  MPI_Barrier(MPI_COMM_WORLD);
  MPI_Finalize();
  if (!ok) {
    return 1;
  }
  std::printf("[rank %d] communicator isolation OK (tag %d shared, no crosstalk)\n", rank,
              kCallerTag);
  return 0;
}
