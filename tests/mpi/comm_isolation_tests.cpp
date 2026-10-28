// 通信域隔离测试(np=2 经 wrapper):调用者在 MPI_COMM_WORLD 上以与库
// wire 协议相同的 tag(7)互相收发,期间穿插一轮真实库交换 —— 借用
// 模式下库 finalize 后调用者通信的存活只证明"不错误 finalize",本测试
// 进一步证明 dup 通信域的上下文隔离:同 tag 双向流量互不串扰、载荷
// 完好。库侧经 MpiBlockExchange(tag 7,会话 dup 通信域)。
#include <cstdio>
#include <vector>

#include <mpi.h>

#include <compqsim/execution_session.hpp>
#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "memory/memory_manager.hpp"

namespace {

constexpr int kCallerTag = 7;  // 与库 wire tag 相同 —— 刻意制造潜在串扰条件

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
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);

  // 调用者先在 WORLD 上以 tag 7 挂起接收(阻塞接收将在库交换进行期间
  // 保持就绪)。
  const int caller_send = 0xC0FFEE + rank;
  int caller_got = 0;
  MPI_Request send_req;
  MPI_Isend(&caller_send, 1, MPI_INT, peer, kCallerTag, MPI_COMM_WORLD, &send_req);

  // 穿插一轮真实库交换(库内同样使用 tag 7,但作用于会话 dup 通信域)。
  compqsim::communication::ExchangeConfig cfg;
  compqsim::communication::MpiBlockExchange exchange(cfg);
  std::vector<compqsim::communication::OutboundBlocks> outbound;
  compqsim::communication::OutboundBlocks out;
  out.dst = peer;
  compqsim::compression::CompressedBlock block;
  block.id = 100 + rank;
  block.meta.amplitude_count = 2;
  block.meta.payload_len = 16;
  block = compqsim::memory::make_block(
      block.id, block.meta, std::byte{static_cast<std::uint8_t>(0x40 + rank)}, 16);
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
  if (received.size() != 1 || received[0].id != static_cast<std::uint64_t>(100 + peer) ||
      received[0].meta.payload_len != 16 ||
      compqsim::memory::block_payload_read(received[0])[0] !=
          std::byte{static_cast<std::uint8_t>(0x40 + peer)}) {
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
