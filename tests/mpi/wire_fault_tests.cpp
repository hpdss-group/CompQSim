// 可检测故障注入(np=2,独立可执行)。
// 本可执行只承载"真实线路"增量:corrupt-transfer —— rank0 改坏
// payload_len 后经真实 MPI_Send 传输,rank1 接收并解码必须抛错。
// 四类本地解码变异(bad-length/unknown-codec/truncated/bad-magic)与
// tests/unit/wire_format_tests 的恶意报文逐字节相同,已回归单元层,不再
// 经 MPI 二进制重跑(删除-替代关系见 tests/COVERAGE.md)。
// 生产 exchange 的协同失败/就绪拒绝路径由 mpi/exchange_tests 覆盖。
// 每 rank 检查后经 AND 汇聚,双端一致判定,退出码非零即失败。
#include <cstdio>
#include <string>
#include <vector>

#include <mpi.h>

#include <compqsim/execution_session.hpp>
#include "build_config.hpp"
#include "communication/mpi_session.hpp"
#include "communication/wire_format.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;

namespace {

cf::CompressedBlock sample_block(std::uint64_t id) {
  cf::CompressedBlock block;
  block.id = id;
  block.meta.codec = cf::kCodecRaw;
  block.meta.amplitude_count = 8;
  block.meta.payload_len = 64;
  block = compqsim::memory::make_block(block.id, block.meta, std::byte{0x5A}, 64);
  return block;
}

bool expect_decode_throw(const std::vector<std::byte>& bytes, const char* marker,
                         int rank) {
  try {
    static_cast<void>(comm::decode_message(bytes.data(), bytes.size()));
    std::fprintf(stderr, "[rank %d] fault: scenario '%s' did NOT throw\n", rank, marker);
    return false;
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    if (what.find(marker) == std::string::npos) {
      std::fprintf(stderr, "[rank %d] fault: threw without marker '%s': %s\n", rank,
                   marker, what.c_str());
      return false;
    }
    return true;
  }
}

}  // namespace

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  static_cast<void>(argc > 1 ? argv[1] : "all");  // 场景参数保留兼容入口
  bool ok = true;

  const cf::CompressedBlock sample = sample_block(7);
  const std::vector<std::byte> good =
      comm::encode_message(comm::MessageType::kBlockBatch, {&sample});
  if (good.size() != 13 + 19 + 64) {
    std::fprintf(stderr, "[rank %d] fault: unexpected sample size %zu\n", info.rank,
                 good.size());
    ok = false;
  }

#if COMPQSIM_CONTRACT_CHECKS
  {
    // 真实传输后损坏:rank0 改坏 payload_len 再发送;rank1 接收并解码,
    // 必须抛错(描述协商长度的契约由 Get_count 防御另行覆盖)。
    std::vector<std::byte> bytes = good;
    bytes[9] = std::byte{0x40};
    if (info.rank == 0) {
      MPI_Send(bytes.data(), static_cast<int>(bytes.size()), MPI_BYTE, 1, 99,
               MPI_COMM_WORLD);
    } else {
      std::vector<std::byte> recv(bytes.size());
      MPI_Recv(recv.data(), static_cast<int>(recv.size()), MPI_BYTE, 0, 99,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      ok = expect_decode_throw(recv, "inconsistent", info.rank) && ok;
    }
  }
#else
  // 非契约构建:头部一致性检查未编译,本可执行无可执行增量 —— 明确报
  // NOT_RUN 而非假绿(契约场景由 Debug 构建的 ctest 注册承载)。
  if (info.rank == 0) {
    std::printf("wire fault tests: NOT_RUN (contract checks off; see debug build)\n");
  }
  compqsim::finalize_execution_session();
  return 0;
#endif

  const bool all_ok = comm::allreduce_and(ok);
  if (info.rank == 0) {
    std::printf("wire fault tests [corrupt-transfer]: %s\n",
                all_ok ? "OK (real-wire corruption rejected)" : "FAIL");
  }
  compqsim::finalize_execution_session();
  return all_ok ? 0 : 1;
}
