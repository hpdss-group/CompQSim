// RCCL 故障注入驱动(计划 Step 4):各场景独立进程,期望行为经 argv 选择。
//   bad-directory   非法元数据块 → 目录校验失败 → 全体一致清理失败(可复用)
//   staging-budget  Host 预算耗尽 staging → 预留失败一致清理(可复用)
//   async-error     注入异步错误 → 作业级 Abort(期望非零退出,由 wrapper 断言)
//   abandon         提交后放弃操作 → 作业级 Abort(期望非零退出)
//   rebuild         占用中重建被拒 → 完成后重建成功并继续交换
// 正常返回(0)= 期望行为成立;async-error/abandon 场景正常返回 = 故障未触发(返回 1)。
#include <algorithm>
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
#include "support/fault_transport.hpp"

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
  return comm::detail::session_bulk_slot().transport.get();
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
  std::array<std::byte, 128> uid{};
  if (g_rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  cfg.unique_id = uid;
  auto transport = compqsim::bulk::create_device_bulk_transport(cfg);
  compqsim::test::FaultTransport faulted(transport.get());
  faulted.async_error_after_submits = 0;  // 首波 poll 即注入异步错误
  comm::RcclExchangeConfig ecfg;
  ecfg.device_id = g_device;
  comm::RcclBlockExchange exchange(&faulted, &g_port, ecfg);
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
  bool threw = false;
  try {
    compqsim::runtime::detail::ensure_session_transport_with_uid_gen(
        bad, []() -> std::array<std::byte, 128> {
          throw std::runtime_error("injected unique id failure (test seam)");
        });
  } catch (const compqsim::UniformConfigError& e) {
    threw = std::string(e.what()).find("injected unique id failure") != std::string::npos;
    std::fprintf(stderr, "[rank %d] uid-failure root cause preserved: %s\n", g_rank, e.what());
  }
  if (!threw) die("unique-id failure was not collectively rejected");
  auto* transport = ensure_dev(g_device);
  if (transport == nullptr) die("retry ensure after uid failure left no transport");
  std::printf("[rank %d] uid-failure OK (collective rejection, session reusable)\n", g_rank);
  return 0;
}

struct FaultyTransport {
  std::unique_ptr<compqsim::bulk::DeviceBulkTransport> inner;
  compqsim::test::FaultTransport wrap;
  explicit FaultyTransport(std::unique_ptr<compqsim::bulk::DeviceBulkTransport> t)
      : inner(std::move(t)), wrap(inner.get()) {}
  compqsim::bulk::DeviceBulkTransport* get() { return &wrap; }
};

FaultyTransport make_test_transport(bool fail_staging, std::uint64_t error_on_check) {
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = g_rank;
  cfg.size = g_size;
  cfg.device_id = g_device;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity = std::uint64_t{8} << 20;
  cfg.tile_bytes = cfg.arena_capacity;
  std::array<std::byte, 128> uid{};
  if (g_rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  cfg.unique_id = uid;
  FaultyTransport transport(compqsim::bulk::create_device_bulk_transport(cfg));
  transport.wrap.fail_staging_alloc = fail_staging;
  transport.wrap.async_error_on_check = error_on_check;
  return transport;
}

int run_staging_alloc_fail() {
  // pinned staging 首次分配失败汇入准备错误票:全体一致清理失败且可复用。
  auto transport = make_test_transport(true, std::numeric_limits<std::uint64_t>::max());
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
  transport.inner.reset();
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
  auto transport = make_test_transport(false, 0);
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

cf::CompressedBlock make_device_block(std::uint64_t id, std::uint32_t len, int device_id,
                                      std::byte fill) {
  auto& mgr = mem::MemoryManager::instance();
  auto handle = mgr.try_allocate_device(len, device_id, 0, 1);
  if (handle.null() || handle.tier != compqsim::MemoryTier::kDevice) {
    die("device block allocation failed");
  }
  const std::vector<std::byte> bytes(len, fill);
  mgr.device_allocator(device_id)->copy_h2d(bytes.data(), mgr.device_write(handle, len), len);
  cf::CompressedBlock block;
  block.id = id;
  block.meta = compqsim::test::raw_meta(len / 8, len);
  block.payload = handle;
  return block;
}

std::vector<std::byte> read_block_bytes(const cf::CompressedBlock& block) {
  auto& mgr = mem::MemoryManager::instance();
  std::vector<std::byte> out(block.meta.payload_len);
  if (block.payload.tier == compqsim::MemoryTier::kDevice) {
    mgr.device_allocator(mgr.device_id_of(block.payload))
        ->copy_d2h(mgr.device_read(block.payload), out.data(), out.size());
  } else if (block.meta.payload_len > 0) {
    const std::byte* src = mgr.host_read(block.payload, block.meta.payload_len);
    std::copy(src, src + out.size(), out.begin());
  }
  return out;
}

void expect_block(const cf::CompressedBlock& block, std::uint64_t id, std::uint32_t len,
                  std::byte fill) {
  const auto bytes = read_block_bytes(block);
  if (block.id != id || block.meta.payload_len != len ||
      !std::all_of(bytes.begin(), bytes.end(), [&](std::byte b) { return b == fill; })) {
    die("received block mismatch");
  }
}

int run_self_only() {
  auto* transport = ensure_dev(g_device);
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport, &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_device_block(7000 + g_rank, 4096, g_device, std::byte{0xD1}));
  storage.push_back(make_host_block(7100 + g_rank, 8192));
  // Device->Host(落点由设备余量决定,两向均覆盖)与 Host->Host 自边,waves==0 直达。
  {
    comm::OutboundBlocks out;
    out.dst = g_rank;
    out.blocks = {&storage[0], &storage[1]};
    auto received = exchange.begin({out}).complete();
    if (received.size() != 2) die("self-only round returned wrong count");
    expect_block(received[0], 7000 + g_rank, 4096, std::byte{0xD1});
    expect_block(received[1], 7100 + g_rank, 8192, std::byte{0xAB});
  }
  // 多波次含自边:小 arena 直建 transport,自边与远端环同时在途,自边只拷一次。
  compqsim::bulk::BulkTransportConfig tcfg;
  tcfg.rank = g_rank;
  tcfg.size = g_size;
  tcfg.device_id = g_device;
  tcfg.arena_capacity = std::uint64_t{64} << 10;
  tcfg.staging_capacity = std::uint64_t{8} << 20;
  tcfg.tile_bytes = tcfg.arena_capacity;
  std::array<std::byte, 128> uid{};
  if (g_rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  tcfg.unique_id = uid;
  auto transport2 = compqsim::bulk::create_device_bulk_transport(tcfg);
  comm::RcclBlockExchange exchange2(transport2.get(), &g_port, cfg);
  storage.clear();
  storage.push_back(make_device_block(7200 + g_rank, 4096, g_device, std::byte{0xD2}));
  storage.push_back(make_host_block(7300 + g_rank, 4096));
  storage.push_back(make_host_block(7400 + g_rank, 200000));
  comm::OutboundBlocks self_out;
  self_out.dst = g_rank;
  self_out.blocks = {&storage[0], &storage[1]};
  comm::OutboundBlocks ring_out;
  ring_out.dst = (g_rank + 1) % g_size;
  ring_out.blocks = {&storage[2]};
  const auto waves_before = transport2->counters().waves;
  auto received = exchange2.begin({self_out, ring_out}).complete();
  const auto waves_after = transport2->counters().waves;
  if (waves_after - waves_before < 2) die("multi-wave self+remote round did not multi-wave");
  if (received.size() != 3) die("multi-wave self+remote round returned wrong count");
  const int pred = (g_rank + g_size - 1) % g_size;
  bool saw_dev = false, saw_host = false, saw_remote = false;
  for (const auto& block : received) {
    if (block.id == 7200 + g_rank) { expect_block(block, block.id, 4096, std::byte{0xD2}); saw_dev = true; }
    if (block.id == 7300 + g_rank) { expect_block(block, block.id, 4096, std::byte{0xAB}); saw_host = true; }
    if (block.id == 7400 + pred) { expect_block(block, block.id, 200000, std::byte{0xAB}); saw_remote = true; }
  }
  if (!saw_dev || !saw_host || !saw_remote) die("multi-wave self+remote round missing blocks");
  std::printf("[rank %d] self-only OK (waves==0 self edges + multi-wave self dedup)\n", g_rank);
  return 0;
}

int run_staging_recovery() {
  auto* transport = ensure_dev(g_device);
  comm::RcclExchangeConfig tight;
  tight.device_id = g_device;
  tight.host_memory_budget_mb = 1;
  comm::RcclBlockExchange exchange_tight(transport, &g_port, tight);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(8000 + g_rank, std::uint32_t{2} << 20));
  bool threw = false;
  try {
    auto op = exchange_tight.begin(ring_outbound(storage, &storage.back()));
    (void)op.complete();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) die("tight-budget prepare was not rejected");
  // 恢复方向一:无预算再用同一 transport 完成大 Host 块并留足 staging。
  comm::RcclExchangeConfig free_cfg;
  free_cfg.device_id = g_device;
  comm::RcclBlockExchange exchange_free(transport, &g_port, free_cfg);
  storage.clear();
  mem::MemoryManager::instance().reclaim_idle(false);
  storage.push_back(make_host_block(8100 + g_rank, std::uint32_t{2} << 20));
  auto received = exchange_free.begin(ring_outbound(storage, &storage.back())).complete();
  if (received.size() != 1) die("unbounded round after tight rejection failed");
  expect_block(received[0], 8100 + (g_rank + g_size - 1) % g_size, std::uint32_t{2} << 20,
               std::byte{0xAB});
  if (transport->staging_in_use() < (std::uint64_t{2} << 20)) {
    die("unbounded round did not leave prepared staging");
  }
  // 恢复方向二:紧预算再次 ensure(keep 路径)不得无条件释放闲置 staging;
  // 真实压力下由安全预算门回收,容量足够则保持不变。
  compqsim::runtime::SessionTransportRequest tight_req;
  tight_req.device_id = g_device;
  compqsim::runtime::ensure_session_transport(tight_req);
  if (transport->staging_in_use() < (std::uint64_t{2} << 20)) {
    die("tight ensure released idle staging without budget pressure");
  }
  // 收缩后小块紧预算交换仍可成功。
  storage.clear();
  mem::MemoryManager::instance().reclaim_idle(false);
  storage.push_back(make_host_block(8200 + g_rank, 128));
  auto small = exchange_tight.begin(ring_outbound(storage, &storage.back())).complete();
  if (small.size() != 1) die("tight round after shrink-back failed");
  std::printf("[rank %d] staging-recovery OK (tight->free->tight bidirectional)\n", g_rank);
  return 0;
}

int run_rebuild_asym() {
  const int visible = compqsim::available_device_count();
  if (visible < 2 || g_size < 2) {
    std::printf("[rank %d] SKIP rebuild-asym: need >=2 visible devices\n", g_rank);
    return 77;
  }
  auto* transport = ensure_dev(g_device);
  const int other = g_device == 0 ? 1 : 0;
  {
    // 仅 rank 0 持独占租约:换设备重建须全体一致拒绝(不死锁、不半途释放)。
    std::optional<compqsim::bulk::ExclusiveTransportLease> lease;
    if (g_rank == 0) lease.emplace(*transport);
    bool refused = false;
    try {
      compqsim::runtime::SessionTransportRequest request;
      request.device_id = other;
      compqsim::runtime::ensure_session_transport(request);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    if (!refused) die("asymmetric rebuild was not refused");
    if (comm::detail::session_bulk_slot().transport.get() != transport ||
        transport->device_id() != g_device) {
      die("asymmetric refusal disturbed the installed transport");
    }
  }
  // 租约释放后换设备全体一致成功。
  compqsim::runtime::SessionTransportRequest request;
  request.device_id = other;
  compqsim::runtime::ensure_session_transport(request);
  auto* moved = comm::detail::session_bulk_slot().transport.get();
  if (moved == nullptr || moved->device_id() != other) die("post-release rebuild failed");
  std::printf("[rank %d] rebuild-asym OK (peer-held lease blocks rebuild collectively)\n",
              g_rank);
  return 0;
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
  const std::uint64_t gen_a = comm::detail::session_bulk_slot().generation;
  const double a0 = result_a.amplitude(0).real();  // block 0:0.707107(缓存块)
  if (std::abs(a0 - 0.70710678) > 1e-5) die("result A amplitude wrong before swap");
  if (comm::detail::session_bulk_slot().generation != gen_a) {
    die("result A first query unexpectedly rebuilt its transport");
  }
  compqsim::Options opt_b = opt_a;
  opt_b.device_id = dev_b;
  auto result_b = compqsim::simulate(circuit, opt_b);
  const std::uint64_t gen_b = comm::detail::session_bulk_slot().generation;
  if (gen_b == gen_a) die("device swap did not advance the transport generation");
  if (std::abs(result_b.amplitude(0).real() - a0) > 1e-5) die("result B amplitude wrong");
  // 回查 A 的 block 1(index 3,未缓存且非零):必须重建回 A 并逐值正确。
  const double a3 = result_a.amplitude(3).real();
  const std::uint64_t gen_a2 = comm::detail::session_bulk_slot().generation;
  if (gen_a2 == gen_b) die("uncached A query did not rebuild to device A");
  if (std::abs(a3 - a0) > 1e-5) die("result A uncached amplitude wrong after rebuild");
  // 再查 B 的未缓存块:重建回 B,证明两个结果各自的设备身份都被遵守。
  const double b3 = result_b.amplitude(3).real();
  const std::uint64_t gen_b2 = comm::detail::session_bulk_slot().generation;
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
  auto* transport_b = comm::detail::session_bulk_slot().transport.get();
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

std::byte offset_pattern(std::uint64_t seed, std::size_t i) {
  return static_cast<std::byte>(static_cast<unsigned char>(seed * 31u + i * 131u + (i >> 3)));
}

cf::CompressedBlock make_pattern_host_block(std::uint64_t id, std::uint32_t len,
                                            std::uint64_t seed) {
  auto block = compqsim::test::raw_block(id, std::byte{0}, len);
  if (len > 0) {
    std::byte* dst = mem::MemoryManager::instance().host_write(block.payload, len);
    for (std::uint32_t i = 0; i < len; ++i) dst[i] = offset_pattern(seed, i);
  }
  return block;
}

void expect_pattern_block(const cf::CompressedBlock& block, std::uint64_t seed) {
  const auto bytes = read_block_bytes(block);
  if (bytes.size() != block.meta.payload_len) die("pattern block size mismatch");
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    if (bytes[i] != offset_pattern(seed, i)) {
      die("pattern block byte mismatch (offset/ordering error)");
    }
  }
}

int run_h2d_partial() {
  // 确定性部分接受:五条非整除 entry,每笔 H2D 先截断至 100B 并模拟
  // 两次事件未就绪。非均匀 pattern 数据使源偏移重置、片段重叠或乱序均可检出;
  // 真实 inner 只收到截断后的请求。手工构造同一环目标的多块 outbound。
  auto transport = make_test_transport(false, std::numeric_limits<std::uint64_t>::max());
  transport.wrap.h2d_accept_limit = 100;
  transport.wrap.h2d_pending_calls = 2;
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport.get(), &g_port, cfg);
  const std::uint32_t sizes[] = {24, 104, 4096, 8, 8216};
  std::deque<cf::CompressedBlock> storage;
  comm::OutboundBlocks out;
  out.dst = (g_rank + 1) % g_size;
  for (int i = 0; i < 5; ++i) {
    storage.push_back(
        make_pattern_host_block(9100 + g_rank * 16 + i, sizes[i], 700 + g_rank * 100 + i));
    out.blocks.push_back(&storage.back());
  }
  auto received = exchange.begin({out}).complete();
  if (received.size() != 5) die("h2d-partial round returned wrong count");
  const int pred = (g_rank + g_size - 1) % g_size;
  for (const auto& block : received) {
    const std::uint64_t rel = block.id - (9100 + static_cast<std::uint64_t>(pred) * 16);
    if (rel >= 5) die("h2d-partial round returned unexpected block id");
    expect_pattern_block(block, 700 + pred * 100 + rel);
  }
  std::printf("[rank %d] h2d-partial OK (deterministic partial accept + pending)\n", g_rank);
  return 0;
}

// Rebuild-path device-pool reclaim: park a large idle device pool, tear
// down the transport, then re-ensure under a budget whose quota over the
// idle residue is below the fixed comm reserve. Without reclaiming the
// idle pool first, capacity folds to zero and ensure rejects although
// reclaiming the (unused) pool makes the same budget ample.
int run_budget_rebuild_reclaim() {
  auto* transport = ensure_dev(g_device);
  if (transport == nullptr) die("no transport installed");
  auto& mgr = mem::MemoryManager::instance();
  constexpr std::uint64_t kChunk = std::uint64_t{64} << 20;
  constexpr std::uint64_t kPark = std::uint64_t{768} << 20;
  std::vector<compqsim::BufferHandle> handles;
  std::uint64_t parked = 0;
  while (parked < kPark) {
    auto handle = mgr.try_allocate_device(kChunk, g_device, 0);
    if (handle.null()) break;
    handles.push_back(handle);
    parked += kChunk;
  }
  if (parked < kPark) die("could not park enough idle device pool");
  for (const auto& handle : handles) mgr.release_payload(handle);
  compqsim::runtime::release_session_transport();
  const std::uint64_t occupied = mgr.device_occupied_bytes(g_device);
  if (mgr.reclaimable_bytes(g_device) < kPark) die("parked pool not retained as idle");
  compqsim::runtime::SessionTransportRequest request;
  request.device_id = g_device;
  request.device_memory_budget_mb = (occupied >> 20) + 256;  // quota 256MiB pre-reclaim
  compqsim::runtime::SessionTransportStatus status;
  try {
    status = compqsim::runtime::ensure_session_transport(request);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[rank %d] tight-budget rebuild rejected: %s\n", g_rank, e.what());
    die("tight-budget rebuild rejected despite reclaimable idle pool");
  }
  if (!status.has_transport || status.arena_capacity == 0) {
    die("tight-budget rebuild did not install a usable transport");
  }
  std::printf("[rank %d] budget-rebuild-reclaim OK (parked=%lluMiB arena=%llu)\n", g_rank,
              static_cast<unsigned long long>(parked >> 20),
              static_cast<unsigned long long>(status.arena_capacity));
  return 0;
}

int run_hetero_budget() {
  // 异构 Host 预算:两 rank 准入参与相同、预算数值不同。任一结局(全体成功
  // 且振幅正确,或全体 UniformConfigError 一致拒绝)可接受;混合结局或
  // 挂死(超时)是回归失败。覆盖窗口集体重试条件分歧的错序路径。
  const auto circuit = compqsim::CircuitBuilder(2).h(0).cnot(0, 1).build();
  compqsim::Options options;
  options.codec = "raw";
  options.block_qubits = 1;
  options.group_qubits = 2;
  options.device_id = g_device;
  options.window_host_budget_mb = 1;
  options.host_memory_budget_mb = g_rank == 0 ? 64 : 0;
  bool rejected = false;
  double amp = 0.0;
  try {
    auto result = compqsim::simulate(circuit, options);
    amp = result.amplitude(0).real();
  } catch (const compqsim::UniformConfigError&) {
    rejected = true;
  }
  const bool all_rejected = comm::allreduce_and(rejected);
  const bool all_ok = comm::allreduce_and(!rejected);
  if (!all_rejected && !all_ok) die("heterogeneous outcomes across ranks");
  if (all_ok && std::abs(amp - 0.70710678) > 1e-5) die("hetero-budget amplitude wrong");
  std::printf("[rank %d] hetero-budget OK (rejected=%d)\n", g_rank, rejected ? 1 : 0);
  return 0;
}

int run_hetero_zero() {
  // 异构预算零宽度:窗口瞬态足迹(单块 1MiB 输入+输出容量)超过 1MiB 窗口
  // 预算,首次准入全局宽度为零。rank0 Host 有限、rank1 不限但同参与准入:
  // 全体必须一致拒绝(旧 collective 后重试路径会在此挂死并超时)。
  const auto circuit = compqsim::CircuitBuilder(18).h(17).build();
  compqsim::Options options;
  options.codec = "raw";
  options.block_qubits = 17;
  options.group_qubits = 18;
  options.device_id = g_device;
  options.window_host_budget_mb = 1;
  options.host_memory_budget_mb = g_rank == 0 ? 64 : 0;
  bool rejected = false;
  try {
    auto result = compqsim::simulate(circuit, options);
    (void)result.amplitude(0);
  } catch (const compqsim::UniformConfigError& e) {
    // 必须以窗口零宽度拒绝收尾,其他配置拒绝不构成目标覆盖。
    if (std::string(e.what()).find("window admission") == std::string::npos) {
      die("hetero-zero rejected for a reason other than zero-width admission");
    }
    rejected = true;
    std::fprintf(stderr, "[rank %d] hetero-zero rejected: %s\n", g_rank, e.what());
  }
  if (!comm::allreduce_and(rejected)) {
    die("hetero-zero scenario did not consistently reject at zero width");
  }
  std::printf("[rank %d] hetero-zero OK (consistent zero-width rejection)\n", g_rank);
  return 0;
}

// 把 FaultTransport 包裹的直建 transport 安装为会话 transport 并预置 staging。
compqsim::bulk::DeviceBulkTransport* install_fault_session_transport() {
  // holder 故意泄漏堆托管:wrapper 需与 inner 同寿至进程中止。
  auto* holder = new FaultyTransport(
      make_test_transport(false, std::numeric_limits<std::uint64_t>::max()));
  auto* raw = holder->inner.get();
  auto wrapper = std::make_unique<compqsim::test::FaultTransport>(raw);
  wrapper->fail_staging_release = true;
  compqsim::bulk::DeviceBulkTransport* installed = wrapper.get();
  comm::detail::session_bulk_slot().install(
      std::move(wrapper), g_size, g_device, 0,
      std::uint64_t{64} << 10, [] {});
  installed->prepare_staging(std::uint64_t{4} << 10,
                             std::numeric_limits<std::uint64_t>::max());
  return installed;
}

int run_release_fail_reclaim() {
  (void)install_fault_session_transport();
  compqsim::Options options;
  options.host_memory_budget_mb = 1;
  // 以大额待分配需求形成真实压力:回收路径的单 rank 释放失败必须作业中止。
  (void)compqsim::runtime::reclaim_host_pressure(options, std::uint64_t{8} << 20);
  std::fprintf(stderr, "[rank %d] did not abort: release failure missed\n", g_rank);
  return 1;
}

int run_release_fail_reset() {
  (void)install_fault_session_transport();
  // 受控销毁路径:reset 内的显式释放失败必须作业中止,不得继续集体调用。
  compqsim::runtime::release_session_transport();
  std::fprintf(stderr, "[rank %d] did not abort: reset release failure missed\n", g_rank);
  return 1;
}

int run_ledger_fail() {
  // staging 登记回调失败:hipHostMalloc 成功后账本登记抛错 -> 致命作业中止,
  // 不得被降级为可恢复的 StagingUnavailable 票。
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = g_rank;
  cfg.size = g_size;
  cfg.device_id = g_device;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity = std::uint64_t{8} << 20;
  cfg.tile_bytes = cfg.arena_capacity;
  std::array<std::byte, 128> uid{};
  if (g_rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  cfg.unique_id = uid;
  cfg.on_staging_changed = [](std::uint64_t total) {
    if (total > 0) throw std::runtime_error("injected staging ledger failure");
  };
  auto transport = compqsim::bulk::create_device_bulk_transport(cfg);
  comm::RcclExchangeConfig ecfg;
  ecfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport.get(), &g_port, ecfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(9200 + g_rank, 8192));
  auto op = exchange.begin(ring_outbound(storage, &storage.back()));
  (void)op.complete();
  std::fprintf(stderr, "[rank %d] did not abort: ledger failure missed\n", g_rank);
  return 1;
}

int run_abandon_gather_pause() {
  // 首波 gather 暂停后 abandon:W 已成功(committed),不得本地清理返回。
  auto transport = make_test_transport(false, std::numeric_limits<std::uint64_t>::max());
  transport.wrap.h2d_accept_limit = 100;
  transport.wrap.h2d_pending_calls = 1000000;
  comm::RcclExchangeConfig cfg;
  cfg.device_id = g_device;
  comm::RcclBlockExchange exchange(transport.get(), &g_port, cfg);
  std::deque<cf::CompressedBlock> storage;
  storage.push_back(make_host_block(9300 + g_rank, 8192));
  std::optional<comm::ExchangeOperation> op;
  op.emplace(exchange.begin(ring_outbound(storage, &storage.back())));
  op.reset();  // 期望 committed abandon 走作业级 Abort
  std::fprintf(stderr, "[rank %d] did not abort: gather-pause abandon missed\n", g_rank);
  return 1;
}

// 单 rank 异步入队中途失败的生命周期探针:第一笔 D2D 保持在途,第二笔抛错。
// drain_ok=true 时期望:先排干再释放且本地重抛;drain_ok=false 时期望作业中止。
struct DrainPort final : comm::PayloadTransferPort {
  unsigned calls = 0;
  unsigned slots = 10;
  bool pending = false;
  bool drained = false;
  bool released_while_pending = false;
  bool fail_drain = false;
  const std::byte* block_payload_read(const cf::CompressedBlock&) const override {
    return nullptr;
  }
  const std::byte* host_read(const compqsim::BufferHandle&, std::uint64_t) const override {
    return nullptr;
  }
  std::byte* host_write(const compqsim::BufferHandle&, std::uint64_t) override { return nullptr; }
  const void* device_read(const compqsim::BufferHandle&) const override { return this; }
  void* device_write(const compqsim::BufferHandle&, std::uint64_t) override { return this; }
  int device_id_of(const compqsim::BufferHandle&) const override { return 0; }
  void acquire_read_leases(const compqsim::BufferHandle*, std::size_t) override {}
  void release_read_leases(const compqsim::BufferHandle*, std::size_t) override {
    if (pending) released_while_pending = true;
  }
  std::uint64_t active_read_leases() const override { return 0; }
  compqsim::BufferHandle allocate_host_payload(std::uint64_t) override { return {}; }
  void release_payload_handle(const compqsim::BufferHandle&) override {
    if (pending) released_while_pending = true;
  }
  std::uint64_t host_occupied_bytes() const override { return 0; }
  compqsim::BufferHandle try_allocate_device_payload(std::uint64_t n, int, std::uint64_t,
                                                      std::size_t) override {
    return {slots++, 1, n, compqsim::MemoryTier::kDevice};
  }
  bool device_attached(int) const override { return true; }
  void sync_copy_stream(int) override {
    if (fail_drain) throw std::runtime_error("injected drain failure");
    pending = false;
    drained = true;
  }
  void gather_d2h_batch(int, void*, const compqsim::GatherItem*, std::size_t,
                        const compqsim::ScratchBudget&) override {}
  void scatter_h2d_batch(int, const void*, const compqsim::ScatterItem*, std::size_t,
                         const compqsim::ScratchBudget&) override {}
  void scatter_d2d(int, const void*, const compqsim::ScatterItem*, std::size_t, bool,
                   const compqsim::ScratchBudget&) override {
    if (++calls == 2) throw std::runtime_error("injected second D2D failure");
    pending = true;
  }
};

int run_single_drain(bool fail_drain) {
  if (g_size != 1) die("single-drain scenarios require np=1");
  DrainPort port;
  port.fail_drain = fail_drain;
  comm::RcclExchangeConfig cfg;
  cfg.device_id = 0;
  comm::RcclBlockExchange exchange(nullptr, &port, cfg);
  cf::CompressedBlock a, b;
  a.id = 1;
  b.id = 2;
  a.meta = b.meta = compqsim::test::raw_meta(16, 128);
  a.payload = {1, 1, 128, compqsim::MemoryTier::kDevice};
  b.payload = {2, 1, 128, compqsim::MemoryTier::kDevice};
  bool threw = false;
  try {
    auto op = exchange.begin({{0, {&a, &b}}});
    (void)op.complete();
  } catch (const std::exception&) {
    threw = true;
  }
  if (fail_drain) {
    std::fprintf(stderr, "[rank %d] did not abort: drain failure missed\n", g_rank);
    return 1;
  }
  if (!threw) die("injected second D2D failure was not propagated locally");
  if (!port.drained) die("copy stream was not drained before local rethrow");
  if (port.released_while_pending) {
    die("read leases/landings released while D2D still pending");
  }
  a.payload = b.payload = compqsim::kNullBuffer;  // 假句柄不得经真实账本析构
  std::printf("[rank %d] single-drain OK (drained before release, local rethrow)\n", g_rank);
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
    } else if (std::strcmp(scenario, "self-only") == 0) {
      rc = run_self_only();
    } else if (std::strcmp(scenario, "staging-recovery") == 0) {
      rc = run_staging_recovery();
    } else if (std::strcmp(scenario, "rebuild-asym") == 0) {
      rc = run_rebuild_asym();
    } else if (std::strcmp(scenario, "partial-rebuild-query") == 0) {
      rc = run_partial_rebuild_query();
    } else if (std::strcmp(scenario, "h2d-partial") == 0) {
      rc = run_h2d_partial();
    } else if (std::strcmp(scenario, "budget-rebuild-reclaim") == 0) {
      rc = run_budget_rebuild_reclaim();
    } else if (std::strcmp(scenario, "hetero-budget") == 0) {
      rc = run_hetero_budget();
    } else if (std::strcmp(scenario, "hetero-zero") == 0) {
      rc = run_hetero_zero();
    } else if (std::strcmp(scenario, "release-fail-reclaim") == 0) {
      rc = run_release_fail_reclaim();
    } else if (std::strcmp(scenario, "release-fail-reset") == 0) {
      rc = run_release_fail_reset();
    } else if (std::strcmp(scenario, "ledger-fail") == 0) {
      rc = run_ledger_fail();
    } else if (std::strcmp(scenario, "abandon-gather-pause") == 0) {
      rc = run_abandon_gather_pause();
    } else if (std::strcmp(scenario, "single-drain") == 0) {
      rc = run_single_drain(false);
    } else if (std::strcmp(scenario, "single-drain-fail") == 0) {
      rc = run_single_drain(true);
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
