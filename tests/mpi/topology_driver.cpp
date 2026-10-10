// 多节点拓扑驱动(独立可执行,仅验收脚本调用):打印每 rank 的会话拓扑
// 身份并做全体一致性核对,供启动层断言块/交错两种映射下的节点划分。
// 输出(每 rank 一行,stdout):
//   TOPO rank=%d node=%d local=%d/%d size=%d mode=%d
// 退出码 0 = 本 rank 自检通过(界内、local 域一致、node_id 全体统计吻合)。
#include <cstdio>
#include <vector>

#include <compqsim/execution_session.hpp>
#include "communication/mpi_session.hpp"

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);

  // 全体一致性:node_id 的 min 恒 0、max < node_count;node_count 的
  // 全体 max 与本 rank 一致(拓扑快照为集合一致快照)。
  const std::uint64_t min_node =
      compqsim::communication::allreduce_min_u64(static_cast<std::uint64_t>(info.node_id));
  const std::uint64_t max_node =
      compqsim::communication::allreduce_max_u64(static_cast<std::uint64_t>(info.node_id));
  const std::uint64_t max_count =
      compqsim::communication::allreduce_max_u64(static_cast<std::uint64_t>(info.node_count));
  const bool ok = min_node == 0 && max_node < info.node_count &&
                  max_count == static_cast<std::uint64_t>(info.node_count) &&
                  info.local_rank >= 0 && info.local_rank < info.local_size &&
                  info.local_size >= 1 && info.local_size <= info.size;

  std::printf("TOPO rank=%d node=%d local=%d/%d size=%d mode=%d\n", info.rank,
              info.node_id, info.local_rank, info.local_size, info.size,
              static_cast<int>(info.mode));
  std::fflush(stdout);
  compqsim::finalize_execution_session();
  if (!ok) {
    std::fprintf(stderr, "[rank %d] topology consistency check failed\n", info.rank);
    return 1;
  }
  return 0;
}
