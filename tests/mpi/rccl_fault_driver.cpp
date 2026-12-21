// RCCL 故障注入驱动(计划 Step 4):各场景独立进程,期望行为经 argv 选择。
//   bad-directory   非法元数据块 → 目录校验失败 → 全体一致清理失败(可复用)
//   staging-budget  Host 预算耗尽 staging → 预留失败一致清理(可复用)
//   async-error     注入异步错误 → 作业级 Abort(期望非零退出,由 wrapper 断言)
//   abandon         提交后放弃操作 → 作业级 Abort(期望非零退出)
//   rebuild         占用中重建被拒 → 完成后重建成功并继续交换
// 正常返回(0)= 期望行为成立;async-error/abandon 场景正常返回 = 故障未触发(返回 1)。
#include <cstdio>
#include <cstring>
#include <deque>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <compqsim/execution_session.hpp>
#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_session.hpp"
#include "communication/rccl_exchange.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/memory_payload_port.hpp"
#include "runtime/transport_setup.hpp"
#include "support/block_fixture.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;

namespace {

compqsim::runtime::MemoryPayloadPort g_port;

int g_rank = 0;
int g_size = 1;
int g_device = -1;

[[noreturn]] void die(const char* what) {
  std::fprintf(stderr, "[rank %d] fault driver: %s\n", g_rank, what);
  std::fflush(stderr);
  std::exit(1);
}

compqsim::bulk::DeviceBulkTransport* ensure_dev(int device_id) {
  compqsim::runtime::SessionTransportRequest request;
  request.device_id = device_id;
  if (g_size > 1) {
    compqsim::runtime::ensure_session_transport(request);
  }
  return comm::detail::session_bulk_transport();
}

cf::CompressedBlock make_host_block(std::uint64_t id, std::uint32_t len) {
  return compqsim::test::raw_block(id, std::byte{0xAB}, len);
}

std::vector<comm::OutboundBlocks> ring_outbound(std::deque<cf::CompressedBlock>& storage,
                                                const cf::CompressedBlock* block) {
  comm::OutboundBlocks out;
  out.dst = (g_rank + 1) % g_size;
  out.blocks.push_back(block);
  return {std::move(out)};
}

int run_bad_directory() {
  auto* transport = ensure_dev(g_device);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport, &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  // 非法 Raw 元数据(payload_len 与幅数不一致):目录编码校验必拒。
  cf::CompressedBlock bad;
  bad.id = 42;
  bad.meta = compqsim::test::raw_meta(16, 999);  // 16*8=128 != 999
  storage.push_back(std::move(bad));
  bool threw = false;
  try {
    auto op = exchange.begin(ring_outbound(storage, &storage.back()));
    (void)op.complete();
  } catch (const std::exception& e) {
    threw = true;
    std::fprintf(stderr, "[rank %d] bad-directory prepare rejected: %s\n", g_rank, e.what());
  }
  if (!threw) die("bad directory was not rejected");
  // Failed-clean 复用:下一轮合法交换须成功(无挂起/残留)。
  storage.clear();
  storage.push_back(make_host_block(100 + g_rank, 128));
  auto received = exchange.begin(ring_outbound(storage, &storage.back())).complete();
  const int pred = (g_rank + g_size - 1) % g_size;
  if (received.size() != 1 || received[0].id != static_cast<std::uint64_t>(100 + pred)) {
    die("reuse round after bad directory returned wrong blocks");
  }
  std::printf("[rank %d] bad-directory OK (collective clean failure + reuse)\n", g_rank);
  return 0;
}

int run_staging_budget() {
  auto* transport = ensure_dev(g_device);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  cfg.host_memory_budget_mb = 1;  // 2MiB Host 源块在途 staging 无余量
  comm::RcclBlockExchange exchange(transport, &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(200 + g_rank, std::uint32_t{2} << 20));
  bool threw = false;
  try {
    auto op = exchange.begin(ring_outbound(storage, &storage.back()));
    (void)op.complete();
  } catch (const std::exception& e) {
    threw = true;
    std::fprintf(stderr, "[rank %d] staging-budget prepare rejected: %s\n", g_rank, e.what());
  }
  if (!threw) die("staging budget exhaustion was not rejected at prepare");
  // 同一交换器复用:先释放失败轮源块并回收 Host 空闲保留(生产准入重试
  // 同路径),小块在预算内可完成。
  storage.clear();
  mem::MemoryManager::instance().reclaim_idle(false);
  storage.push_back(make_host_block(300 + g_rank, 128));
  auto received = exchange.begin(ring_outbound(storage, &storage.back())).complete();
  if (received.size() != 1) die("reuse round after staging rejection failed");
  std::printf("[rank %d] staging-budget OK (prepare rejection + reuse)\n", g_rank);
  return 0;
}

int run_async_error() {
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = g_rank;
  cfg.size = g_size;
  cfg.device_id = g_device;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity = std::uint64_t{8} << 20;
  cfg.tile_bytes = cfg.arena_capacity;
  cfg.async_error_after_submits_for_test = 0;  // 首波 poll 即注入异步错误
  std::array<std::byte, 128> uid{};
  if (g_rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  cfg.unique_id = uid;
  auto transport = compqsim::bulk::create_device_bulk_transport(cfg);
  comm::RcclExchangeConfig ecfg;
  ecfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport.get(), &g_port, ecfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(400 + g_rank, 4096));
  auto op = exchange.begin(ring_outbound(storage, &storage.back()));
  (void)op.complete();  // 期望:内部走作业级 Abort(42),不返回
  std::fprintf(stderr, "[rank %d] did not abort: async error missed\n", g_rank);
  return 1;
}

int run_abandon() {
  auto* transport = ensure_dev(g_device);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport, &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(500 + g_rank, 4096));
  std::optional<comm::ExchangeOperation> op;
  op.emplace(exchange.begin(ring_outbound(storage, &storage.back())));
  op.reset();  // 析构 pending 操作 = 异常展开语义(期望作业级 Abort)
  std::fprintf(stderr, "[rank %d] did not abort: abandoned operation missed\n", g_rank);
  return 1;
}

int run_rebuild() {
  const int visible = compqsim::available_device_count();
  if (visible < 2 || g_size < 2) {
    std::printf("[rank %d] SKIP rebuild: need >=2 visible devices\n", g_rank);
    return 77;
  }
  auto* transport_a = ensure_dev(g_device);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange_a(transport_a, &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(600 + g_rank, 1024));
  auto op = exchange_a.begin(ring_outbound(storage, &storage.back()));
  // 占用令牌计数 >0:换设备重建须被拒(本地前置条件)。
  const int other = g_device == 0 ? 1 : 0;
  bool refused = false;
  try {
    compqsim::runtime::SessionTransportRequest request;
    request.device_id = other;
    compqsim::runtime::ensure_session_transport(request);
  } catch (const std::exception& e) {
    refused = true;
    std::fprintf(stderr, "[rank %d] rebuild while in use refused: %s\n", g_rank, e.what());
  }
  if (!refused) die("rebuild during active transport use was not refused");
  (void)op.complete();
  // 完成后换设备重建成功并完成一轮交换。
  {
    compqsim::runtime::SessionTransportRequest request;
    request.device_id = other;
    compqsim::runtime::ensure_session_transport(request);
  }
  auto* transport_b = comm::detail::session_bulk_transport();
  if (transport_b == nullptr || transport_b->device_id() != other) {
    die("rebuild did not install the new device transport");
  }
  comm::RcclExchangeConfig cfg_b;
  cfg_b.device_id = other;
  comm::RcclBlockExchange exchange_b(transport_b, &g_port, cfg_b);
  storage.clear();
  storage.push_back(make_host_block(700 + g_rank, 1024));
  auto received = exchange_b.begin(ring_outbound(storage, &storage.back())).complete();
  if (received.size() != 1) die("post-rebuild exchange failed");
  std::printf("[rank %d] rebuild OK (refused in use, rebuilt after release)\n", g_rank);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const auto info = compqsim::initialize_execution_session(argc_ref, argv_ref);
  g_rank = info.rank;
  g_size = info.size;
  const char* scenario = argc > 1 ? argv[1] : "";
  int rc = 2;
  const int visible = compqsim::available_device_count();
  if (visible > 0) {
    g_device = compqsim::resolve_device_id(-1, visible, info.local_rank);
  }
  try {
    if (std::strcmp(scenario, "bad-directory") == 0) {
      rc = run_bad_directory();
    } else if (std::strcmp(scenario, "staging-budget") == 0) {
      rc = run_staging_budget();
    } else if (std::strcmp(scenario, "async-error") == 0) {
      rc = run_async_error();
    } else if (std::strcmp(scenario, "abandon") == 0) {
      rc = run_abandon();
    } else if (std::strcmp(scenario, "rebuild") == 0) {
      rc = run_rebuild();
    } else {
      std::fprintf(stderr, "usage: rccl_fault_driver <scenario>\n");
      rc = 2;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[rank %d] fault driver unexpected exception: %s\n", g_rank, e.what());
    rc = 1;
  }
  compqsim::finalize_execution_session();
  return rc;
}
