// 可检测故障注入(np=2,独立可执行)。
// 场景(argv[1]):bad-length / unknown-codec / truncated / bad-magic /
// corrupt-transfer(真实传输后损坏)。位翻转静默损坏不在 v1 声称范围
//(无校验和,后移项)—— 此处只验证可检测类全部失败得响亮。
// 门控:bad-length/bad-magic/corrupt-transfer 验证的头部一致性
// 与 magic 检查为契约检查(仅契约构建编译);unknown-codec(解析必需)
// 与 truncated(保留的 need 守卫)两构建都拒绝。
// 每 rank 检查后经 AND 汇聚,保证双端一致判定,退出码非零即失败。
#include <cstdio>
#include <cstring>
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
  block.meta.amplitude_count = 4;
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
  const std::string scenario = argc > 1 ? argv[1] : "all";
  bool ok = true;

  const cf::CompressedBlock sample = sample_block(7);
  const std::vector<std::byte> good =
      comm::encode_message(comm::MessageType::kBlockBatch, {&sample});
  if (good.size() != 13 + 19 + 64) {
    std::fprintf(stderr, "[rank %d] fault: unexpected sample size %zu\n", info.rank,
                 good.size());
    ok = false;
  }

  const bool want = scenario == "all";
#if COMPQSIM_CONTRACT_CHECKS
  if (ok && (want || scenario == "bad-length")) {
    std::vector<std::byte> bytes = good;
    bytes[9] = std::byte{0x7F};  // payload_len 低字节放大
    ok = expect_decode_throw(bytes, "inconsistent", info.rank) && ok;
  }
#endif
  if (ok && (want || scenario == "unknown-codec")) {
    std::vector<std::byte> bytes = good;
    bytes[21] = std::byte{9};  // 信封 codec 码
    ok = expect_decode_throw(bytes, "unknown codec", info.rank) && ok;
  }
  if (ok && (want || scenario == "truncated")) {
    // 声明 2 个信封但只含 1 个 → 第二信封解析在中途耗尽(Reader 截断路径;
    // 头部一致性检查不被触发)。
    std::vector<std::byte> bytes = good;
    bytes[7] = std::byte{2};
    ok = expect_decode_throw(bytes, "truncated", info.rank) && ok;
  }
#if COMPQSIM_CONTRACT_CHECKS
  if (ok && (want || scenario == "bad-magic")) {
    std::vector<std::byte> bytes = good;
    bytes[0] = std::byte{0x00};
    ok = expect_decode_throw(bytes, "magic", info.rank) && ok;
  }
  if (ok && (want || scenario == "corrupt-transfer")) {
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
#endif

  const bool all_ok = comm::allreduce_and(ok);
  if (info.rank == 0) {
    std::printf("wire fault tests [%s]: %s\n", scenario.c_str(),
                all_ok ? "OK (all detectable corruptions rejected)" : "FAIL");
  }
  compqsim::finalize_execution_session();
  return all_ok ? 0 : 1;
}
