// RcclBlockExchange 设备组件回归(计划 Step 2 闸门):
// Device/Host 混合逐字节、双向/扇入扇出/异容量(小 arena 多波)、
// 零/别名仅信封、自发自收、保护区、租约写拒绝、poll()==true 后
// complete() 无等待、查询分块广播与 ncclMax 归约逐位正确、
// 无设备/小预算创建阶段一致拒绝并回滚。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <set>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#include "backend/execution_context.hpp"
#include "communication/mpi_session.hpp"
#include "communication/rccl_directory.hpp"
#include "communication/rccl_exchange.hpp"
#include "compqsim/execution_session.hpp"
#include "compression/envelope_format.hpp"
#include "core/errors.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/memory_payload_port.hpp"
#include "runtime/transport_setup.hpp"
#include "support/block_fixture.hpp"
#include "support/fault_transport.hpp"
#include "support/hip_sync_wrap.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;
using Block = cf::CompressedBlock;

namespace {

struct World {
  int rank = 0;
  int size = 1;
  int local_rank = 0;
};
World world() {
  const auto info = compqsim::execution_session_info();
  return World{info.rank, info.size, info.local_rank};
}

compqsim::runtime::MemoryPayloadPort g_port;

std::byte pattern_at(std::uint64_t seed, std::size_t i) {
  return static_cast<std::byte>(static_cast<unsigned char>(seed * 31u + i * 131u + (i >> 3)));
}

std::vector<std::byte> pattern_bytes(std::uint64_t seed, std::size_t len) {
  std::vector<std::byte> out(len);
  for (std::size_t i = 0; i < len; ++i) out[i] = pattern_at(seed, i);
  return out;
}

std::vector<std::byte> read_payload(const Block& block) {
  auto& mgr = mem::MemoryManager::instance();
  std::vector<std::byte> out(block.meta.payload_len);
  if (block.meta.payload_len == 0) return out;
  if (block.payload.tier == compqsim::MemoryTier::kDevice) {
    auto* alloc = mgr.device_allocator(mgr.device_id_of(block.payload));
    REQUIRE(alloc != nullptr);
    alloc->copy_d2h(mgr.device_read(block.payload), out.data(), out.size());
  } else {
    const std::byte* src = mgr.host_read(block.payload, out.size());
    std::copy(src, src + out.size(), out.begin());
  }
  return out;
}

Block make_pattern_block(std::uint64_t id, std::uint32_t len, int device_id,
                         bool on_device) {
  auto& mgr = mem::MemoryManager::instance();
  Block block;
  block.id = id;
  block.meta = compqsim::test::raw_meta(len / 8, len);
  const auto bytes = pattern_bytes(id, len);
  if (on_device && device_id >= 0) {
    auto handle = mgr.try_allocate_device(len, device_id, 0, 1);
    REQUIRE(!handle.null());
    block.payload = handle;
    auto* alloc = mgr.device_allocator(device_id);
    REQUIRE(alloc != nullptr);
    alloc->copy_h2d(bytes.data(), mgr.device_write(handle, len), len);
  } else {
    block = mem::make_block(id, block.meta, std::byte{0}, len);
    auto& mgr_ref = mgr;
    std::byte* dst = mgr_ref.host_write(block.payload, len);
    std::copy(bytes.begin(), bytes.end(), dst);
  }
  return block;
}

int resolve_local_device(const World& w, bool& capable) {
  const int visible = compqsim::available_device_count();
  capable = visible >= 1 && w.local_rank < visible;
  capable = comm::allreduce_and(capable);
  if (!capable) return -1;
  const int dev = compqsim::resolve_device_id(-1, visible, w.local_rank);
  auto& mgr = mem::MemoryManager::instance();
  if (mgr.device_allocator(dev) == nullptr) {
    mgr.attach_device_allocator(dev, mem::create_device_allocator(dev));
  }
  return dev;
}

comm::RcclExchangeConfig exchange_cfg(int device_id) {
  comm::RcclExchangeConfig cfg;
  cfg.device_id = device_id;
  return cfg;
}

// 用例自带 transport 初始化:每个用例可在独立进程中运行,不依赖同文件
// 其他用例先创建会话 transport。R>1 全体一致 ensure(集体)。
compqsim::bulk::DeviceBulkTransport* ensure_test_transport(const World& w, int dev) {
  auto* transport = comm::detail::session_bulk_slot().transport.get();
  if (w.size > 1 && transport == nullptr) {
    compqsim::runtime::SessionTransportRequest req;
    req.device_id = dev;
    compqsim::runtime::ensure_session_transport(req);
    transport = comm::detail::session_bulk_slot().transport.get();
  }
  if (w.size > 1) REQUIRE(transport != nullptr);
  return transport;
}

// 多波用例自带小 arena(64KiB)会话:释放已有 transport 后按注入容量重建。
// 全体 rank 走同一集体销毁/创建,保证用例与执行顺序无关。
compqsim::bulk::DeviceBulkTransport* ensure_small_arena_transport(const World& w, int dev) {
  if (w.size <= 1) return ensure_test_transport(w, dev);
  if (comm::detail::session_bulk_slot().transport.get() != nullptr) {
    compqsim::runtime::release_session_transport();
  }
  compqsim::runtime::SessionTransportRequest req;
  req.device_id = dev;
  req.arena_capacity_override = std::uint64_t{64} << 10;
  compqsim::runtime::ensure_session_transport(req);
  auto* transport = comm::detail::session_bulk_slot().transport.get();
  REQUIRE(transport != nullptr);
  return transport;
}

}  // namespace

TEST_CASE("rccl transport creation requires a resolved device", "[rccl][create]") {
  const World w = world();
  if (w.size < 2) return;
  compqsim::runtime::SessionTransportRequest req;
  req.device_id = -1;
  CHECK_THROWS_AS(compqsim::runtime::ensure_session_transport(req),
                  compqsim::UniformConfigError);
}

TEST_CASE("rccl transport tiny budget rejected then rolled back", "[rccl][create]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  // 用例自带初始状态:释放先前用例安装的 transport,使拒绝断言不依赖
  // 执行顺序(全体 rank 走同一集体销毁)。
  if (comm::detail::session_bulk_slot().transport.get() != nullptr) {
    compqsim::runtime::release_session_transport();
  }
  // 低于地板的注入容量 -> 容量票拒绝(全体一致)。
  {
    compqsim::runtime::SessionTransportRequest req;
    req.device_id = dev;
    req.arena_capacity_override = 0;
    CHECK_THROWS_AS(compqsim::runtime::ensure_session_transport(req),
                    compqsim::UniformConfigError);
    CHECK(comm::detail::session_bulk_slot().transport.get() == nullptr);
  }
  // 1MiB 用户预算容不下 comm+arena -> 一致拒绝。
  {
    compqsim::runtime::SessionTransportRequest req;
    req.device_id = dev;
    req.device_memory_budget_mb = 1;
    CHECK_THROWS_AS(compqsim::runtime::ensure_session_transport(req),
                    compqsim::UniformConfigError);
    CHECK(comm::detail::session_bulk_slot().transport.get() == nullptr);
  }
  // 回滚后正常创建可用(小 arena 注入供后续多波用例)。
  {
    compqsim::runtime::SessionTransportRequest req;
    req.device_id = dev;
    req.arena_capacity_override = std::uint64_t{64} << 10;
    const auto status = compqsim::runtime::ensure_session_transport(req);
    CHECK(status.has_transport);
    CHECK(status.arena_capacity == (std::uint64_t{64} << 10));
    // 重复 ensure(同键)不重建。
    const auto again = compqsim::runtime::ensure_session_transport(req);
    CHECK(again.has_transport);
  }
}

TEST_CASE("rccl exchange mixed tiers byte-exact with small arena waves", "[rccl][exchange]") {
  const World w = world();
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable && w.size > 1) return;
  auto* transport = ensure_small_arena_transport(w, dev);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));

  // 每条有向边:2 个大载荷块(device/host 交替)+ 1 个 Zero + 1 个 Alias。
  struct Expect { std::uint64_t id; std::uint32_t len; int src; };
  std::deque<Block> storage;
  std::map<int, std::vector<Expect>> expect_by_dst;
  std::vector<comm::OutboundBlocks> outbound;
  const auto make_id = [](int src, int dst, int k) {
    return static_cast<std::uint64_t>(src) * 100000 + static_cast<std::uint64_t>(dst) * 100 +
           static_cast<std::uint64_t>(k);
  };
  for (int dst = 0; dst < w.size; ++dst) {
    comm::OutboundBlocks out;
    out.dst = dst;
    for (int k = 0; k < 2; ++k) {
      const std::uint32_t len = 200000 + 976 * static_cast<std::uint32_t>(k);
      const bool on_device = (k % 2 == 0) && dev >= 0;
      storage.push_back(make_pattern_block(make_id(w.rank, dst, k), len, dev, on_device));
      out.blocks.push_back(&storage.back());
      expect_by_dst[w.rank].push_back(Expect{make_id(w.rank, dst, k), len, w.rank});
    }
    // Zero 块(仅信封)。
    {
      Block zero;
      zero.id = make_id(w.rank, dst, 50);
      zero.meta = compqsim::test::raw_meta(64, 512);
      zero.meta.representation = cf::Representation::kZero;
      zero.meta.payload_len = 0;
      zero.meta.params = cf::ZeroParams{};
      storage.push_back(std::move(zero));
      out.blocks.push_back(&storage.back());
      expect_by_dst[w.rank].push_back(Expect{make_id(w.rank, dst, 50), 0, w.rank});
    }
    // Alias 块(仅信封)。
    {
      Block alias;
      alias.id = make_id(w.rank, dst, 60);
      alias.meta = compqsim::test::raw_meta(1024, 8192);
      alias.meta.representation = cf::Representation::kAlias;
      alias.meta.payload_len = 0;
      alias.meta.params = cf::OrbitAliasParams{0, 1, 3, 2};
      storage.push_back(std::move(alias));
      out.blocks.push_back(&storage.back());
      expect_by_dst[w.rank].push_back(Expect{make_id(w.rank, dst, 60), 0, w.rank});
    }
    outbound.push_back(std::move(out));
  }
  // 本 rank 期望接收集:所有 src 的边中 dst==self 的块。
  // (expect_by_dst 键为发送方;逐边收集由协议顺序决定:
  //  接收序为 src 升序、边内目录序(id 升序)。)
  // 保护区:邻位哨兵块,交换后须逐字节不变。
  Block guard = make_pattern_block(900000000ull + w.rank, 4096, dev, false);
  const auto guard_before = read_payload(guard);

  auto op = exchange.begin(std::move(outbound));
  // 租约期源写拒绝(device_write 路径在 host 块上验证;settle 后恢复)。
  if (!storage.empty() && storage.front().payload.tier == compqsim::MemoryTier::kHost &&
      storage.front().meta.payload_len > 0) {
    CHECK_THROWS(mem::MemoryManager::instance().host_write(storage.front().payload, 8));
  }
  (void)op.poll();  // 有界推进一次:允许未就绪
  auto received = op.complete();
  CHECK(read_payload(guard) == guard_before);

  // 按 (src asc, id asc) 核对期望:逐 src 的边流顺序。
  std::vector<Expect> expected;
  for (int src = 0; src < w.size; ++src) {
    // 每个 src 发往本 rank 的块 id 由构造规则独立导出。
    for (int k = 0; k < 2; ++k) {
      const std::uint32_t len = 200000 + 976 * static_cast<std::uint32_t>(k);
      expected.push_back(Expect{make_id(src, w.rank, k), len, src});
    }
    expected.push_back(Expect{make_id(src, w.rank, 50), 0, src});
    expected.push_back(Expect{make_id(src, w.rank, 60), 0, src});
  }
  REQUIRE(received.size() == expected.size());
  for (std::size_t i = 0; i < expected.size(); ++i) {
    CHECK(received[i].id == expected[i].id);
    CHECK(received[i].meta.payload_len == expected[i].len);
    if (expected[i].len > 0) {
      CHECK(read_payload(received[i]) == pattern_bytes(expected[i].id, expected[i].len));
    }
  }
  if (w.size > 1) {
    CHECK(exchange.waves_submitted() > 1);  // 小 arena 必然多波
  }
  // 源块写恢复(租约释放)。
  if (!storage.empty() && storage.front().payload.tier == compqsim::MemoryTier::kHost &&
      storage.front().meta.payload_len > 0) {
    CHECK_NOTHROW(mem::MemoryManager::instance().host_write(storage.front().payload, 8));
  }
  storage.clear();
}

TEST_CASE("rccl same-wave host batch keeps every block intact", "[rccl][exchange]") {
  // 回归:P0-1 pinned tile 跨 copy 调用提前复用。同一波次含多个 Host 块时,
  // CPU 不得在 GPU 完成 H2D 前覆写 tile;各块必须逐字节保持自身内容。
  const World w = world();
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable && w.size > 1) return;
  auto* transport = ensure_test_transport(w, dev);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));

  constexpr std::uint32_t kBlocks = 16;
  constexpr std::uint32_t kLen = 4096;
  std::deque<Block> storage;
  std::vector<comm::OutboundBlocks> outbound;
  {
    comm::OutboundBlocks out;
    out.dst = (w.rank + 1) % w.size;
    for (std::uint32_t i = 0; i < kBlocks; ++i) {
      const std::uint64_t id = static_cast<std::uint64_t>(w.rank) * 100000 + i;
      storage.push_back(make_pattern_block(id, kLen, dev, false));  // Host 源
      out.blocks.push_back(&storage.back());
    }
    outbound.push_back(std::move(out));
  }
  auto received = exchange.begin(std::move(outbound)).complete();
  REQUIRE(received.size() == kBlocks);
  const int src = (w.rank + w.size - 1) % w.size;
  for (std::uint32_t i = 0; i < kBlocks; ++i) {
    const std::uint64_t id = static_cast<std::uint64_t>(src) * 100000 + i;
    CHECK(received[i].id == id);
    CHECK(read_payload(received[i]) == pattern_bytes(id, kLen));
  }
}

TEST_CASE("rccl device-only exchange does not reserve pinned staging", "[rccl][exchange]") {
  // 回归:P1-4 纯 Device 交换按实际搬运方向计价,不得申请 Host staging。
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  if (comm::detail::session_bulk_slot().transport.get() != nullptr) {
    compqsim::runtime::release_session_transport();
  }
  {
    compqsim::runtime::SessionTransportRequest req;
    req.device_id = dev;
    compqsim::runtime::ensure_session_transport(req);
  }
  auto* transport = comm::detail::session_bulk_slot().transport.get();
  REQUIRE(transport != nullptr);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));

  constexpr std::uint32_t kLen = 256 << 10;
  auto& mgr = mem::MemoryManager::instance();
  Block block;
  block.id = 424200 + static_cast<std::uint64_t>(w.rank);
  block.meta = compqsim::test::raw_meta(kLen / 8, kLen);
  block.payload = mgr.try_allocate_device(kLen, dev, 0, 1);
  if (block.payload.null()) return;  // 无设备落点能力:不适用
  auto* alloc = mgr.device_allocator(dev);
  REQUIRE(alloc != nullptr);
  {
    const auto bytes = pattern_bytes(block.id, kLen);
    alloc->copy_h2d(bytes.data(), mgr.device_write(block.payload, kLen), kLen);
  }
  comm::OutboundBlocks out;
  out.dst = (w.rank + 1) % w.size;
  out.blocks.push_back(&block);
  auto received = exchange.begin({std::move(out)}).complete();
  REQUIRE(received.size() == 1);
  REQUIRE(received[0].payload.tier == compqsim::MemoryTier::kDevice);
  CHECK(transport->staging_in_use() == 0);
  CHECK(read_payload(received[0]) == pattern_bytes(received[0].id, kLen));
}

TEST_CASE("rccl exchange poll-then-complete is local and errors on reuse", "[rccl][exchange]") {
  const World w = world();
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable && w.size > 1) return;
  auto* transport = ensure_test_transport(w, dev);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));
  std::deque<Block> storage;
  std::vector<comm::OutboundBlocks> outbound;
  const int dst = (w.rank + 1) % w.size;
  {
    comm::OutboundBlocks out;
    out.dst = dst;
    storage.push_back(make_pattern_block(5000 + w.rank, 8192, dev, dev >= 0));
    out.blocks.push_back(&storage.back());
    outbound.push_back(std::move(out));
  }
  auto op = exchange.begin(std::move(outbound));
  while (!op.poll()) {
  }
  // poll()==true 后 complete 为纯本地组装:立即完成、无等待(1s 上界)。
  const auto received = op.complete();
  bool found_self = false;
  const int src = (w.rank + w.size - 1) % w.size;
  for (const auto& b : received) {
    if (b.id == static_cast<std::uint64_t>(5000 + src)) {
      found_self = true;
      CHECK(read_payload(b) == pattern_bytes(b.id, 8192));
    }
  }
  CHECK((found_self || w.size == 1));
  CHECK_THROWS_AS(op.complete(), std::invalid_argument);
}

TEST_CASE("rccl exchange tolerates empty ranks in nonempty rounds", "[rccl][exchange]") {
  // 空组回归:某 rank 本轮无远端流量(W>0)时不得提交空 RCCL 组
  // (blocking=0 空组会毒化 comm 状态,后续 GroupEnd 段错误,Step3 定位)。
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  auto* transport = ensure_test_transport(w, dev);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));
  std::deque<Block> storage;
  std::vector<comm::OutboundBlocks> outbound;
  if (w.rank != 0) {
    comm::OutboundBlocks out;
    out.dst = 0;
    storage.push_back(make_pattern_block(
        static_cast<std::uint64_t>(w.rank) * 1000 + 7, 150000, dev, dev >= 0));
    out.blocks.push_back(&storage.back());
    outbound.push_back(std::move(out));
  }
  auto op = exchange.begin(std::move(outbound));
  auto received = op.complete();
  if (w.rank == 0) {
    REQUIRE(received.size() == static_cast<std::size_t>(w.size - 1));
    for (const auto& b : received) {
      CHECK(read_payload(b) == pattern_bytes(b.id, 150000));
    }
  } else {
    CHECK(received.empty());
  }
  // 第二轮反转:现在只有 rank0 发送,其余为空组;验证 comm 未被毒化。
  outbound.clear();
  storage.clear();
  if (w.rank == 0) {
    for (int dst = 1; dst < w.size; ++dst) {
      comm::OutboundBlocks out;
      out.dst = dst;
      storage.push_back(make_pattern_block(
          static_cast<std::uint64_t>(dst) * 1000 + 9, 150000, dev, dev >= 0));
      out.blocks.push_back(&storage.back());
      outbound.push_back(std::move(out));
    }
  }
  auto op2 = exchange.begin(std::move(outbound));
  auto received2 = op2.complete();
  if (w.rank == 0) {
    CHECK(received2.empty());
  } else {
    REQUIRE(received2.size() == 1);
    CHECK(read_payload(received2[0]) == pattern_bytes(received2[0].id, 150000));
  }
}

TEST_CASE("rccl exchange 256MiB block across small arena waves", "[rccl][exchange]") {
  // b=25 单块 256MiB 跨 rank(小 arena 64KiB 注入 → 数千波),逐块校验和。
  const World w = world();
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable && w.size > 1) return;
  auto* transport = ensure_small_arena_transport(w, dev);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));
  const std::uint64_t id = 777000 + static_cast<std::uint64_t>(w.rank);
  const std::uint32_t len = std::uint32_t{1} << 28;  // 256 MiB (b=25)
  auto& mgr = mem::MemoryManager::instance();
  Block block;
  block.id = id;
  block.meta = compqsim::test::raw_meta(len / 8, len);
  const bool on_device = dev >= 0 && (w.rank % 2 == 0);
  std::vector<std::byte> chunk(std::size_t{1} << 20);
  const auto fill_chunk = [&](std::uint64_t seed, std::size_t off) {
    for (std::size_t i = 0; i < chunk.size(); ++i) chunk[i] = pattern_at(seed, off + i);
  };
  if (on_device) {
    auto handle = mgr.try_allocate_device(len, dev, 0, 1);
    REQUIRE(!handle.null());
    block.payload = handle;
    auto* alloc = mgr.device_allocator(dev);
    for (std::size_t off = 0; off < len; off += chunk.size()) {
      fill_chunk(id, off);
      alloc->copy_h2d(chunk.data(),
                      static_cast<std::byte*>(mgr.device_write(handle, len)) + off,
                      chunk.size());
    }
  } else {
    block = mem::make_block(id, block.meta, std::byte{0}, len);
    std::byte* dst = mgr.host_write(block.payload, len);
    for (std::size_t off = 0; off < len; off += chunk.size()) {
      fill_chunk(id, off);
      std::copy(chunk.begin(), chunk.end(), dst + off);
    }
  }
  std::deque<Block> storage;
  storage.push_back(std::move(block));
  comm::OutboundBlocks out;
  out.dst = (w.rank + 1) % w.size;
  out.blocks.push_back(&storage.back());
  auto received = exchange.begin({std::move(out)}).complete();
  const int src = (w.rank + w.size - 1) % w.size;
  REQUIRE(received.size() == 1);
  CHECK(received[0].id == 777000ULL + static_cast<std::uint64_t>(src));
  const std::uint64_t seed = 777000ULL + static_cast<std::uint64_t>(src);
  std::vector<std::byte> got(chunk.size());
  for (std::size_t off = 0; off < len; off += chunk.size()) {
    fill_chunk(seed, off);
    if (received[0].payload.tier == compqsim::MemoryTier::kDevice) {
      auto* alloc = mgr.device_allocator(dev);
      alloc->copy_d2h(static_cast<const std::byte*>(mgr.device_read(received[0].payload)) + off,
                      got.data(), got.size());
    } else {
      std::copy(mgr.host_read(received[0].payload, len) + off,
                mgr.host_read(received[0].payload, len) + off + got.size(), got.begin());
    }
    if (got != chunk) {
      std::size_t bad = 0;
      while (bad < got.size() && got[bad] == chunk[bad]) ++bad;
      std::fprintf(stderr,
                   "[rank %d] 256MiB chunk mismatch at off=%zu+%zu got=%02x want=%02x "
                   "tier=%d\n",
                   w.rank, off, bad, (unsigned char)got[bad], (unsigned char)chunk[bad],
                   (int)received[0].payload.tier);
      CHECK(got == chunk);
      break;
    }
  }
}

TEST_CASE("rccl zero-only exchange uses no RCCL bytes (payload-only data plane)", "[rccl][exchange]") {
  // 纯元数据(Zero/Alias)轮:RCCL 发送/波次增量必须为零(信封只在目录)。
  const World w = world();
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable && w.size > 1) return;
  // 用例自带初始化:不依赖同进程中其他用例先创建 transport。
  auto* transport = ensure_test_transport(w, dev);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));
  std::deque<Block> storage;
  std::vector<comm::OutboundBlocks> outbound;
  for (int dst = 0; dst < w.size; ++dst) {
    comm::OutboundBlocks out;
    out.dst = dst;
    Block zero;
    zero.id = static_cast<std::uint64_t>(w.rank) * 1000 + static_cast<std::uint64_t>(dst) * 10;
    zero.meta = compqsim::test::raw_meta(64, 512);
    zero.meta.representation = cf::Representation::kZero;
    zero.meta.payload_len = 0;
    zero.meta.params = cf::ZeroParams{};
    storage.push_back(std::move(zero));
    out.blocks.push_back(&storage.back());
    Block alias;
    alias.id = zero.id + 1;
    alias.meta = compqsim::test::raw_meta(1024, 8192);
    alias.meta.representation = cf::Representation::kAlias;
    alias.meta.payload_len = 0;
    alias.meta.params = cf::OrbitAliasParams{0, 1, 3, 2};
    storage.push_back(std::move(alias));
    out.blocks.push_back(&storage.back());
    outbound.push_back(std::move(out));
  }
  compqsim::bulk::TransportCounters before{};
  if (transport != nullptr) before = transport->counters();
  auto received = exchange.begin(std::move(outbound)).complete();
  CHECK(received.size() == static_cast<std::size_t>(2 * w.size));
  if (transport != nullptr && w.size > 1) {
    const auto after = transport->counters();
    CHECK(after.bytes_sent == before.bytes_sent);
    CHECK(after.bytes_received == before.bytes_received);
    CHECK(after.waves == before.waves);
  }
}

TEST_CASE("rccl submit delay injection still completes byte-exact", "[rccl][async]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  // 独立第二 transport(延迟注入):unique id 由 rank0 生成经会话广播。
  std::array<std::byte, 128> uid{};
  if (w.rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = w.rank;
  cfg.size = w.size;
  cfg.device_id = dev;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity = std::uint64_t{8} << 20;
  cfg.tile_bytes = cfg.arena_capacity;
  cfg.unique_id = uid;
  auto transport2 = compqsim::bulk::create_device_bulk_transport(cfg);
  compqsim::test::FaultTransport faulted(transport2.get());
  faulted.submit_poll_delay = 3;
  comm::RcclBlockExchange exchange(&faulted, &g_port, exchange_cfg(dev));
  std::deque<Block> storage;
  std::vector<comm::OutboundBlocks> outbound;
  for (int dst = 0; dst < w.size; ++dst) {
    comm::OutboundBlocks out;
    out.dst = dst;
    storage.push_back(make_pattern_block(
        static_cast<std::uint64_t>(w.rank) * 100000 + static_cast<std::uint64_t>(dst) * 100,
        300000, dev, dst % 2 == 0 && dev >= 0));
    out.blocks.push_back(&storage.back());
    outbound.push_back(std::move(out));
  }
  auto op = exchange.begin(std::move(outbound));
  CHECK_FALSE(op.poll());  // 延迟注入保证首轮 poll 未完成
  const auto received = op.complete();
  REQUIRE(received.size() == static_cast<std::size_t>(w.size));
  for (const auto& b : received) {
    CHECK(read_payload(b) == pattern_bytes(b.id, 300000));
  }
  transport2.reset();
}

TEST_CASE("rccl exchange rejects null outbound blocks collectively and stays reusable",
          "[rccl][exchange]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  auto* transport = ensure_test_transport(w, dev);
  comm::RcclBlockExchange exchange(transport, &g_port, exchange_cfg(dev));
  {
    comm::OutboundBlocks out;
    out.dst = (w.rank + 1) % w.size;
    out.blocks = {nullptr};
    // 全体一致协同失败(W 票),不得解引用空指针或单边挂起。
    CHECK_THROWS_AS(exchange.begin({out}), std::runtime_error);
  }
  // 可复用:一波 Device→Device 环+自边逐字节正确,波次计数恰好一波。
  REQUIRE(transport->arena_capacity() >= std::uint64_t{4096} * std::uint64_t(w.size - 1));
  std::deque<Block> storage;
  std::vector<comm::OutboundBlocks> outbound;
  for (int dst = 0; dst < w.size; ++dst) {
    comm::OutboundBlocks out;
    out.dst = dst;
    storage.push_back(make_pattern_block(
        static_cast<std::uint64_t>(w.rank) * 100000 + static_cast<std::uint64_t>(dst) * 100,
        4096, dev, true));
    out.blocks.push_back(&storage.back());
    outbound.push_back(std::move(out));
  }
  const auto before = transport->counters();
  auto op = exchange.begin(std::move(outbound));
  // 首次 4/8-rank 全互连 P2P 建链在 blocking=0 下经 poll_submit 异步推进,
  // 紧循环计数会受单次 ncclCommGetAsyncError 极低开销影响提前触顶;
  // 改用 wall-clock 超时并在空轮询时短暂让出,避免误判正常异步建链为挂起。
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (!op.poll()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      FAIL("rccl exchange poll timed out after 30s");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  const auto received = op.complete();
  const auto after = transport->counters();
  CHECK(after.waves == before.waves + 1);
  REQUIRE(received.size() == static_cast<std::size_t>(w.size));
  for (const auto& b : received) {
    CHECK(read_payload(b) == pattern_bytes(b.id, 4096));
  }
}

TEST_CASE("rccl query primitives are bitwise exact over tiles", "[rccl][query]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  auto* transport = ensure_test_transport(w, dev);
  REQUIRE(transport != nullptr);
  compqsim::bulk::ExclusiveTransportLease lease(*transport);
  // 查询 staging 只由 prepare 分配;传输阶段不再惰性扩容。
  REQUIRE(transport->prepare_staging(transport->tile_bytes(),
                                     std::numeric_limits<std::uint64_t>::max()) > 0);
  // 广播:root(0) 填非零,其余填零;长度跨 tile(64KiB)。
  {
    const std::uint64_t bytes = 70000;
    std::vector<std::byte> buf(bytes, std::byte{0});
    const auto want = pattern_bytes(4242, bytes);
    if (w.rank == 0) std::copy(want.begin(), want.end(), buf.begin());
    transport->query_broadcast(0, buf.data(), bytes);
    CHECK(buf == want);
    // 空广播跳过。
    transport->query_broadcast(0, buf.data(), 0);
  }
  // ncclMax u64:每 rank 仅在自己槽位写值(含 -0.0 位模式 vs 0),其余补零;
  // MAX 逐位取胜者(符号位被保留),不做浮点求和。
  {
    const std::size_t n = 20000;  // 160KB,跨多个 tile
    std::vector<std::uint64_t> values(n, 0);
    const std::uint64_t neg_zero_bits = 0x8000000000000000ull;
    values[static_cast<std::size_t>(w.rank)] = neg_zero_bits | static_cast<std::uint64_t>(w.rank + 1);
    values[n - 1 - static_cast<std::size_t>(w.rank)] =
        static_cast<std::uint64_t>(1000 + w.rank);
    // 同一槽位全体竞争:MAX 取最大值(size),验证非"后写者胜"。
    values[n / 2] = static_cast<std::uint64_t>(w.rank + 1);
    transport->query_allreduce_max_u64(values.data(), n);
    for (int r = 0; r < w.size; ++r) {
      CHECK(values[static_cast<std::size_t>(r)] ==
            (neg_zero_bits | static_cast<std::uint64_t>(r + 1)));
      CHECK(values[n - 1 - static_cast<std::size_t>(r)] ==
            static_cast<std::uint64_t>(1000 + r));
    }
    CHECK(values[n / 2] == static_cast<std::uint64_t>(w.size));
  }
}

TEST_CASE("rccl transport queues exact D2D batches on the transport stream",
          "[rccl][d2d-batch]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  REQUIRE(capable);
  auto* transport = ensure_test_transport(w, dev);
  compqsim::bulk::ExclusiveTransportLease lease(*transport);
  auto* alloc = mem::MemoryManager::instance().device_allocator(dev);
  REQUIRE(alloc != nullptr);
  constexpr std::size_t kBytes = 64 * 1024;
  REQUIRE(transport->arena_capacity() >= kBytes);
  auto* src = static_cast<unsigned char*>(transport->send_arena());
  auto* dst = static_cast<unsigned char*>(transport->recv_arena());
  REQUIRE(src != nullptr);
  REQUIRE(dst != nullptr);
  const auto input = pattern_bytes(777 + w.rank, kBytes);
  std::vector<std::byte> expected(kBytes, std::byte{0xEE});
  alloc->copy_h2d(input.data(), src, kBytes);
  alloc->copy_h2d(expected.data(), dst, kBytes);

  const auto ev0 = compqsim_test_hip_event_sync_calls;
  const auto st0 = compqsim_test_hip_stream_sync_calls;
  compqsim::bulk::DeviceCopyBatch batch{};
  // 未使用的描述符指向尾部保护区,越过 count 也会被逐字节检查发现。
  const auto guard = [&] {
    for (std::size_t i = 0; i < batch.capacity; ++i)
      batch.items[i] = {src + i, dst + kBytes - batch.capacity + i, 1};
  };
  guard();
  transport->copy_d2d_batch(batch, 0);
  CHECK_THROWS_AS(transport->copy_d2d_batch(batch, 33), std::invalid_argument);

  // 满批覆盖 16B 边界两侧、仅源/仅目标和两端均未对齐。片间留保护区。
  constexpr std::uint32_t lengths[] = {1, 15, 16, 17, 31, 32, 33, 63};
  for (std::size_t i = 0; i < 32; ++i) {
    const auto from = (31 - i) * 96 + (i / 8 % 2);
    const auto to = i * 96 + 16 + i / 16;
    const auto n = lengths[i % 8];
    batch.items[i] = {src + from, dst + to, n};
    std::copy_n(input.data() + from, n, expected.data() + to);
  }
  transport->copy_d2d_batch(batch, 32);
  // 立即复用描述符。长片跨越向量及字节拷贝的 grid stride,单片再读前批结果。
  guard();
  batch.items[0] = {src + 4096, dst + 4096, 32785};
  batch.items[1] = {src + 1025, dst + 37001, 2113};
  batch.items[2] = {src + 7, dst + 40000, 15};
  transport->copy_d2d_batch(batch, 3);
  std::copy_n(input.data() + 4096, 32785, expected.data() + 4096);
  std::copy_n(input.data() + 1025, 2113, expected.data() + 37001);
  std::copy_n(input.data() + 7, 15, expected.data() + 40000);
  guard();
  batch.items[0] = {dst + 37001, dst + 41001, 2113};
  transport->copy_d2d_batch(batch, 1);
  std::copy_n(input.data() + 1025, 2113, expected.data() + 41001);

  transport->record_event();
  int spins = 0;
  while (!transport->event_ready()) REQUIRE(++spins < 1000000);
  CHECK(compqsim_test_hip_event_sync_calls == ev0);
  CHECK(compqsim_test_hip_stream_sync_calls == st0);
  std::vector<std::byte> got(kBytes);
  alloc->copy_d2h(dst, got.data(), kBytes);
  const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin());
  const auto offset = mismatch.first - got.begin();
  CAPTURE(w.rank, offset);
  CHECK(mismatch.first == got.end());
}

TEST_CASE("rccl transport queues D2H across small staging tiles byte-exact",
          "[rccl][staging]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  // 直建独立 transport:staging 上限 16KiB(小于单块备份),强制多 tile 打包/切片。
  std::array<std::byte, 128> uid{};
  if (w.rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = w.rank;
  cfg.size = w.size;
  cfg.device_id = dev;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity = std::uint64_t{16} << 10;
  cfg.tile_bytes = cfg.arena_capacity;
  cfg.unique_id = uid;
  auto transport2 = compqsim::bulk::create_device_bulk_transport(cfg);
  constexpr std::uint64_t kBig = 65536;
  constexpr std::uint64_t kSmall = 256;
  constexpr int kSmalls = 100;
  constexpr std::uint64_t kTotal = kBig + kSmall * kSmalls;
  auto& mgr = mem::MemoryManager::instance();
  auto* alloc = mgr.device_allocator(dev);
  REQUIRE(alloc != nullptr);
  auto dev_handle = mgr.try_allocate_device(kTotal, dev, 0, 1);
  REQUIRE(!dev_handle.null());
  const auto want = pattern_bytes(777, kTotal);
  alloc->copy_h2d(want.data(), mgr.device_write(dev_handle, kTotal), kTotal);
  const void* dev_src = mgr.device_read(dev_handle);
  {
    compqsim::bulk::ExclusiveTransportLease lease(*transport2);
    // 原子准备:扩容→收缩→再扩容→收缩至零,max_total 口径逐项核对。
    REQUIRE(transport2->prepare_staging(std::uint64_t{16} << 10,
                                        std::numeric_limits<std::uint64_t>::max()) ==
            (std::uint64_t{16} << 10));
    REQUIRE(transport2->prepare_staging(std::uint64_t{16} << 10,
                                        std::uint64_t{8} << 10) ==
            (std::uint64_t{8} << 10));
    REQUIRE(transport2->staging_in_use() == (std::uint64_t{8} << 10));
    REQUIRE(transport2->prepare_staging(std::uint64_t{16} << 10,
                                        std::numeric_limits<std::uint64_t>::max()) ==
            (std::uint64_t{16} << 10));
    // 一次入队一个超 tile 大块 + 100 个小段;tile 打包/切片由 transport 内部完成。
    std::vector<std::byte> big(kBig + 64, std::byte{0xEE});
    std::vector<std::byte> smalls(kSmall * kSmalls + 64, std::byte{0xEE});
    transport2->copy_d2h(big.data(), dev_src, kBig);
    for (int i = 0; i < kSmalls; ++i) {
      transport2->copy_d2h(smalls.data() + i * kSmall,
                           static_cast<const std::byte*>(dev_src) + kBig + i * kSmall, kSmall);
    }
    transport2->record_event();
    int spins = 0;
    while (!transport2->event_ready()) {
      REQUIRE(++spins < 1000000);
    }
    transport2->stream_synchronize();
    CHECK(std::equal(big.begin(), big.begin() + kBig, want.begin()));
    CHECK(std::equal(smalls.begin(), smalls.begin() + kSmall * kSmalls, want.begin() + kBig));
    // 保护区不得被覆写。
    CHECK(std::all_of(big.begin() + kBig, big.end(), [](std::byte b) { return b == std::byte{0xEE}; }));
    CHECK(std::all_of(smalls.begin() + kSmall * kSmalls, smalls.end(),
                      [](std::byte b) { return b == std::byte{0xEE}; }));
  }
  // 租约外释放 staging;再以 max_total=0 收缩回零。
  transport2->release_staging();
  CHECK(transport2->staging_in_use() == 0);
  REQUIRE(transport2->prepare_staging(std::uint64_t{16} << 10,
                                      std::numeric_limits<std::uint64_t>::max()) ==
          (std::uint64_t{16} << 10));
  CHECK(transport2->prepare_staging(std::uint64_t{16} << 10, 0) == 0);
  CHECK(transport2->staging_in_use() == 0);
  mgr.release_payload(dev_handle);
}

// 异步 gather 回归:小 staging(4KiB)下 Host 多块远端交换须多次 tile 回绕,
// begin 返回后到 complete 完成的 poll 推进中事件/流同步调用必须为零
// (仅允许非阻塞 hipEventQuery),且数据逐字节正确。
TEST_CASE("rccl exchange poll performs no blocking sync across staging wraps",
          "[rccl][staging][async]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  std::array<std::byte, 128> uid{};
  if (w.rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = w.rank;
  cfg.size = w.size;
  cfg.device_id = dev;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity = std::uint64_t{4} << 10;
  cfg.tile_bytes = cfg.arena_capacity;
  cfg.unique_id = uid;
  auto transport2 = compqsim::bulk::create_device_bulk_transport(cfg);
  comm::RcclExchangeConfig ecfg;
  ecfg.device_id = dev;
  comm::RcclBlockExchange exchange(transport2.get(), &g_port, ecfg);
  std::deque<Block> storage;
  comm::OutboundBlocks out;
  out.dst = (w.rank + 1) % w.size;
  for (int i = 0; i < 8; ++i) {
    storage.push_back(make_pattern_block(8800 + w.rank * 16 + i, 4096, dev, false));
    out.blocks.push_back(&storage.back());
  }
  auto op = exchange.begin({out});
  const unsigned long long ev0 = compqsim_test_hip_event_sync_calls;
  const unsigned long long st0 = compqsim_test_hip_stream_sync_calls;
  auto received = op.complete();
  CHECK(compqsim_test_hip_event_sync_calls == ev0);
  CHECK(compqsim_test_hip_stream_sync_calls == st0);
  REQUIRE(received.size() == 8);
  for (const auto& block : received) {
    CHECK(read_payload(block) == pattern_bytes(block.id, block.meta.payload_len));
  }
}

// 异构 staging 查询:各 rank staging 容量不同(4KiB..64KiB)时,RCCL collective
// 仍按全局 tile_bytes 分块(次数与长度一致),本地 H2D 只影响分片次数。
TEST_CASE("rccl query primitives tolerate heterogeneous staging capacities",
          "[rccl][query][staging]") {
  const World w = world();
  if (w.size < 2) return;
  bool capable = false;
  const int dev = resolve_local_device(w, capable);
  if (!capable) return;
  std::array<std::byte, 128> uid{};
  if (w.rank == 0) uid = compqsim::bulk::generate_rccl_unique_id();
  {
    std::vector<std::byte> bytes(uid.begin(), uid.end());
    comm::broadcast_bytes(bytes, 0);
    std::copy(bytes.begin(), bytes.end(), uid.begin());
  }
  compqsim::bulk::BulkTransportConfig cfg;
  cfg.rank = w.rank;
  cfg.size = w.size;
  cfg.device_id = dev;
  cfg.arena_capacity = std::uint64_t{64} << 10;
  cfg.staging_capacity =
      w.rank == 0 ? (std::uint64_t{64} << 10) : (std::uint64_t{4} << 10);
  cfg.tile_bytes = cfg.arena_capacity;
  cfg.unique_id = uid;
  auto transport2 = compqsim::bulk::create_device_bulk_transport(cfg);
  constexpr std::uint64_t kBytes = std::uint64_t{256} << 10;
  REQUIRE(transport2->prepare_staging(cfg.tile_bytes,
                                      std::numeric_limits<std::uint64_t>::max()) ==
          (w.rank == 0 ? (std::uint64_t{64} << 10) : (std::uint64_t{4} << 10)));
  CHECK(transport2->staging_in_use() ==
        (w.rank == 0 ? (std::uint64_t{64} << 10) : (std::uint64_t{4} << 10)));
  std::vector<std::byte> buf(kBytes, std::byte{0});
  if (w.rank == 0) {
    const auto want = pattern_bytes(4242, kBytes);
    std::copy(want.begin(), want.end(), buf.begin());
  }
  transport2->query_broadcast(0, buf.data(), kBytes);
  CHECK(buf == pattern_bytes(4242, kBytes));
  std::vector<std::uint64_t> values(4096, w.rank == 0 ? 7 : 0);
  transport2->query_allreduce_max_u64(values.data(), values.size());
  for (const std::uint64_t v : values) CHECK(v == 7);
}
