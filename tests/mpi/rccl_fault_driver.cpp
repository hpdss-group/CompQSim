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

#include <compqsim/circuit_builder.hpp>
#include <compqsim/execution_session.hpp>
#include <compqsim/simulator.hpp>
#include <cmath>
#include <limits>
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

int run_uid_failure() {
  // rank0 unique-id 生成失败注入:全体一致拒绝(不挂广播),随后正常 ensure 成功。
  compqsim::runtime::SessionTransportRequest bad;
  bad.device_id = g_device;
  bad.fail_unique_id_for_test = true;
  bool threw = false;
  try {
    compqsim::runtime::ensure_session_transport(bad);
  } catch (const compqsim::UniformConfigError&) {
    threw = true;
  }
  if (!threw) die("unique-id failure was not collectively rejected");
  auto* transport = ensure_dev(g_device);
  if (transport == nullptr) die("retry ensure after uid failure left no transport");
  std::printf("[rank %d] uid-failure OK (collective rejection, session reusable)\n", g_rank);
  return 0;
}

compqsim::bulk::DeviceBulkTransport* make_test_transport(bool fail_staging,
                                                         std::uint64_t error_on_check) {
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = g_rank;
  cfg.size = g_size;
  cfg.device_id = g_device;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity = std::uint64_t{8} << 20;
  cfg.tile_bytes = cfg.arena_capacity;
  cfg.fail_staging_alloc_for_test = fail_staging;
  cfg.async_error_on_check_for_test = error_on_check;
  std::array<std::byte, 128> uid{};
  if (g_rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  cfg.unique_id = uid;
  auto* t = compqsim::bulk::create_device_bulk_transport(cfg).release();
  return t;
}

int run_staging_alloc_fail() {
  // pinned staging 首次分配失败汇入准备错误票:全体一致清理失败且可复用。
  auto* raw = make_test_transport(true, std::numeric_limits<std::uint64_t>::max());
  std::unique_ptr<compqsim::bulk::DeviceBulkTransport> transport(raw);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport.get(), &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(800 + g_rank, 8192));
  bool threw = false;
  try {
    auto op = exchange.begin(ring_outbound(storage, &storage.back()));
    (void)op.complete();
  } catch (const std::exception& e) {
    threw = true;
    std::fprintf(stderr, "[rank %d] staging-alloc-fail rejected: %s\n", g_rank, e.what());
  }
  if (!threw) die("pinned staging allocation failure was not rejected at prepare");
  transport.reset();
  auto* good = ensure_dev(g_device);
  comm::RcclBlockExchange exchange2(good, &g_port, cfg);
  storage.clear();
  storage.push_back(make_host_block(900 + g_rank, 8192));
  auto received = exchange2.begin(ring_outbound(storage, &storage.back())).complete();
  if (received.size() != 1) die("reuse after staging alloc failure failed");
  std::printf("[rank %d] staging-alloc-fail OK (collective clean failure + reuse)\n", g_rank);
  return 0;
}

int run_overlap() {
  // 同一会话 transport 上第二个交换器 begin 必须被独占租约拒绝(不触碰在途数据)。
  auto* transport = ensure_dev(g_device);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange ex1(transport, &g_port, cfg);
  comm::RcclBlockExchange ex2(transport, &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(1000 + g_rank, 4096));
  auto op = ex1.begin(ring_outbound(storage, &storage.back()));
  bool refused = false;
  try {
    auto op2 = ex2.begin(ring_outbound(storage, &storage.back()));
    (void)op2.complete();
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  if (!refused) die("overlapping second begin was not refused by exclusive lease");
  auto received = op.complete();
  if (received.size() != 1) die("first exchange corrupted by refused overlap attempt");
  std::printf("[rank %d] overlap OK (second begin refused, first intact)\n", g_rank);
  return 0;
}

int run_async_error_late() {
  auto* raw = make_test_transport(false, 0);
  std::unique_ptr<compqsim::bulk::DeviceBulkTransport> transport(raw);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport.get(), &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(1100 + g_rank, 4096));
  auto op = exchange.begin(ring_outbound(storage, &storage.back()));
  (void)op.complete();  // 期望提交接受后在事件等待时命中异步错误并作业中止
  std::fprintf(stderr, "[rank %d] did not abort: late async error missed\n", g_rank);
  return 1;
}

int run_partial_rebuild_query() {
  // A→B(仅部分 rank 换卡)→回查 A 的未缓存块:代次失配须全体一致重建回
  // A 设备并返回正确载荷,不得死锁。至少三张可见卡,让 rank0 在两轮中
  // 保持同一设备,rank1 由 device 1 换到 device 2(审阅测试有效性)。
  const int visible = compqsim::available_device_count();
  if (visible < 3 || g_size < 2) {
    std::printf("[rank %d] SKIP partial-rebuild: need >=3 visible devices\n", g_rank);
    return 77;
  }
  const int dev_a = g_rank == 0 ? 0 : 1;
  const int dev_b = g_rank == 0 ? 0 : 2;  // 只有 rank1 换卡
  const auto circuit = compqsim::CircuitBuilder(2).h(0).cnot(0, 1).build();
  compqsim::Options opt_a;
  opt_a.codec = "raw";
  opt_a.block_qubits = 1;
  opt_a.group_qubits = 2;
  opt_a.device_id = dev_a;
  auto result_a = compqsim::simulate(circuit, opt_a);
  const std::uint64_t gen_a = comm::detail::session_bulk_generation();
  const double a0 = result_a.amplitude(0).real();  // block 0:0.707107(缓存块)
  if (std::abs(a0 - 0.70710678) > 1e-5) die("result A amplitude wrong before swap");
  if (comm::detail::session_bulk_generation() != gen_a) {
    die("result A first query unexpectedly rebuilt its transport");
  }
  compqsim::Options opt_b = opt_a;
  opt_b.device_id = dev_b;
  auto result_b = compqsim::simulate(circuit, opt_b);
  const std::uint64_t gen_b = comm::detail::session_bulk_generation();
  if (gen_b == gen_a) die("device swap did not advance the transport generation");
  if (std::abs(result_b.amplitude(0).real() - a0) > 1e-5) die("result B amplitude wrong");
  // 回查 A 的 block 1(index 3,未缓存且非零):必须重建回 A 并逐值正确。
  const double a3 = result_a.amplitude(3).real();
  const std::uint64_t gen_a2 = comm::detail::session_bulk_generation();
  if (gen_a2 == gen_b) die("uncached A query did not rebuild to device A");
  if (std::abs(a3 - a0) > 1e-5) die("result A uncached amplitude wrong after rebuild");
  // 再查 B 的未缓存块:重建回 B,证明两个结果各自的设备身份都被遵守。
  const double b3 = result_b.amplitude(3).real();
  const std::uint64_t gen_b2 = comm::detail::session_bulk_generation();
  if (gen_b2 == gen_a2) die("uncached B query did not rebuild to device B");
  if (std::abs(b3 - a0) > 1e-5) die("result B uncached amplitude wrong after rebuild");
  std::printf("[rank %d] partial-rebuild-query OK (A->B->A->B amplitudes stable, "
              "generation advances on each rebuild)\n", g_rank);
  return 0;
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
    } else if (std::strcmp(scenario, "uid-failure") == 0) {
      rc = run_uid_failure();
    } else if (std::strcmp(scenario, "staging-alloc-fail") == 0) {
      rc = run_staging_alloc_fail();
    } else if (std::strcmp(scenario, "overlap") == 0) {
      rc = run_overlap();
    } else if (std::strcmp(scenario, "async-error-late") == 0) {
      rc = run_async_error_late();
    } else if (std::strcmp(scenario, "partial-rebuild-query") == 0) {
      rc = run_partial_rebuild_query();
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
