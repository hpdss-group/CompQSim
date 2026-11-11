// MpiBlockExchange 契约测试(np∈{1,2,3,5}):全互联收发、聚合分包、
// 自发/空发、就绪确认两分支(预算不足共同退出、超界协同失败)、
// 操作对象生命周期(单槽/重复 complete/移动/放弃毒化/协同失败后复用)。
// 用例全体以“每个 rank 都执行同一集体调用序”书写 —— SPMD 集体语义。
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <thread>
#include <vector>

#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "communication/mpi_session.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"

namespace comm = compqsim::communication;
using comm::BlockExchange;
using comm::ExchangeConfig;
using comm::ExchangeOperation;
using comm::MpiBlockExchange;
using comm::OutboundBlocks;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;

namespace {

cf::CompressedBlock make_block(std::uint64_t id, std::byte fill, std::uint32_t len) {
  cf::BlockMeta meta;
  meta.amplitude_count = len / 8;
  meta.payload_len = len;
  return mem::make_block(id, meta, fill, len);
}

// 发送意图的块存储:deque 保证跨 push 的指针稳定(发送意图持非拥有
// 指针,须存活至 begin() 返回)。
using BlockStore = std::deque<cf::CompressedBlock>;

ExchangeConfig permissive_config() {
  ExchangeConfig cfg;
  cfg.message_bound = 0;   // 不限(用例自行收紧)
  cfg.receive_budget = 0;  // 不限
  return cfg;
}

}  // namespace

TEST_CASE("all-to-all exchange preserves ids and payloads", "[mpi][exchange]") {
  MpiBlockExchange ex(permissive_config());
  const int R = ex.size();
  const int me = ex.rank();

  // 每 rank 向每个目标发 1 块:id = me*R + dst,payload 首字节 = me。
  BlockStore store;
  std::vector<OutboundBlocks> outbound;
  for (int dst = 0; dst < R; ++dst) {
    OutboundBlocks out;
    out.dst = dst;
    store.push_back(make_block(static_cast<std::uint64_t>(me) * R + dst,
                               std::byte{static_cast<std::uint8_t>(me)}, 64));
    out.blocks.push_back(&store.back());
    outbound.push_back(std::move(out));
  }
  std::vector<cf::CompressedBlock> received = ex.begin(std::move(outbound)).complete();

  REQUIRE(received.size() == static_cast<std::size_t>(R));
  // 按源端点升序、源内发送序:第 src 个收到的块 id = src*R + me。
  for (int src = 0; src < R; ++src) {
    const cf::CompressedBlock& block = received[static_cast<std::size_t>(src)];
    CHECK(block.id == static_cast<std::uint64_t>(src) * R + me);
    REQUIRE(block.meta.payload_len != 0);
    CHECK(mem::block_payload_read(block)[0] == std::byte{static_cast<std::uint8_t>(src)});
    CHECK(block.meta.payload_len == 64);
  }
}

TEST_CASE("aggregation splits by blocks-per-message and keeps order", "[mpi][exchange]") {
  ExchangeConfig cfg = permissive_config();
  cfg.packing.max_blocks_per_message = 2;  // 5 块 → ≥3 包
  MpiBlockExchange ex(cfg);

  // 全部发给 rank (me+1)%R:id 递增,payload 首字节随 id 变化。
  const int dst = (ex.rank() + 1) % ex.size();
  BlockStore store;
  std::vector<OutboundBlocks> outbound;
  OutboundBlocks out;
  out.dst = dst;
  for (std::uint64_t i = 0; i < 5; ++i) {
    store.push_back(make_block(100 + i, std::byte{static_cast<std::uint8_t>(i)}, 32));
    out.blocks.push_back(&store.back());
  }
  outbound.push_back(std::move(out));
  std::vector<cf::CompressedBlock> received = ex.begin(std::move(outbound)).complete();

  REQUIRE(received.size() == 5);
  for (std::size_t i = 0; i < received.size(); ++i) {
    CHECK(received[i].id == 100 + i);
    CHECK(mem::block_payload_read(received[i])[0] ==
          std::byte{static_cast<std::uint8_t>(i)});
  }
}

TEST_CASE("empty and self-only submissions complete", "[mpi][exchange]") {
  MpiBlockExchange ex(permissive_config());

  SECTION("empty outbound round-trips empty") {
    CHECK(ex.begin({}).complete().empty());
  }
  SECTION("self-only delivery in singleton runs the fast path") {
    if (ex.size() == 1) {
      cf::CompressedBlock block = make_block(7, std::byte{0x5A}, 48);
      std::vector<OutboundBlocks> outbound;
      OutboundBlocks out;
      out.dst = 0;
      out.blocks.push_back(&block);
      outbound.push_back(std::move(out));
      std::vector<cf::CompressedBlock> received = ex.begin(std::move(outbound)).complete();
      REQUIRE(received.size() == 1);
      CHECK(received[0].id == 7);
      CHECK(mem::block_payload_read(received[0])[0] == std::byte{0x5A});
    }
  }
}

TEST_CASE("operation lifecycle: single slot, repeat, move, abandon", "[mpi][exchange]") {
  MpiBlockExchange ex(permissive_config());
  cf::CompressedBlock block = make_block(1, std::byte{1}, 16);
  std::vector<OutboundBlocks> outbound;
  OutboundBlocks out;
  out.dst = ex.rank() % ex.size();
  out.blocks.push_back(&block);
  outbound.push_back(std::move(out));

  ExchangeOperation op = ex.begin(std::move(outbound));
  // 单槽:操作在途时不得再 begin。
  std::vector<OutboundBlocks> second;
  REQUIRE_THROWS_AS(ex.begin(std::move(second)), std::runtime_error);
  // 移动转移所有权;moved-from 上 complete = invalid_argument。
  ExchangeOperation moved = std::move(op);
  REQUIRE_THROWS_AS(op.complete(), std::invalid_argument);
  REQUIRE(moved.complete().size() == 1);
  // 重复 complete = invalid_argument(编程误用)。
  REQUIRE_THROWS_AS(moved.complete(), std::invalid_argument);
  // 完成后槽位已释放:新一轮合法。
  CHECK(ex.begin({}).complete().empty());

  // 放弃 pending 操作(异常展开语义)→ 毒化:后续 begin 拒绝。全体
  // rank 同序执行(放弃发生在协商集体完成之后,无悬挂集合通信)。
  {
    ExchangeOperation abandoned = ex.begin({});
  }
  REQUIRE_THROWS_AS(ex.begin({}), std::runtime_error);
}

TEST_CASE("begin snapshots outbound blocks; caller storage is free after begin",
          "[mpi][exchange]") {
  // 发送意图持非拥有指针的生命周期契约(零拷贝发送的根据):begin()
  // 在返回前完成打包,此后源块可修改/释放,交换内容不受影响。这防止
  // 未来实现退化为"延迟读调用者存储"(会破坏 MPI 发送缓冲有效性)。
  MpiBlockExchange ex(permissive_config());
  const int dst = (ex.rank() + 1) % ex.size();  // R==1 时走自发 fast path

  cf::CompressedBlock block = make_block(11, std::byte{0x11}, 64);
  std::vector<OutboundBlocks> outbound;
  OutboundBlocks out;
  out.dst = dst;
  out.blocks.push_back(&block);
  outbound.push_back(std::move(out));

  ExchangeOperation op = ex.begin(std::move(outbound));
  // begin 后改写源载荷(池填充)及元数据。
  std::byte* src = mem::MemoryManager::instance().host_write(block.payload, 64);
  std::fill(src, src + 64, std::byte{0xEE});
  block.meta.payload_len = 0;
  std::vector<cf::CompressedBlock> received = op.complete();

  REQUIRE(received.size() == 1);
  CHECK(received[0].id == 11);
  CHECK(received[0].meta.payload_len == 64);
  REQUIRE(received[0].meta.payload_len == 64);
  CHECK(mem::block_payload_read(received[0])[0] == std::byte{0x11});
}

TEST_CASE("early receive consumption preserves send ownership and unpacks once",
          "[mpi][exchange]") {
  auto cfg = permissive_config();
  cfg.packing.max_blocks_per_message = 1;
  MpiBlockExchange ex(cfg);
  BlockStore store;
  std::vector<OutboundBlocks> outbound;
  for (int dst = 0; dst < ex.size(); ++dst) {
    OutboundBlocks out;
    out.dst = dst;
    for (unsigned i = 0; i < 2; ++i) {
      store.push_back(make_block(ex.rank() * 1000 + dst * 10 + i,
          std::byte{static_cast<std::uint8_t>(ex.rank() + i)}, 64));
      out.blocks.push_back(&store.back());
    }
    outbound.push_back(std::move(out));
  }
  const auto host_before = mem::MemoryManager::instance().external_host_bytes();
  auto op = ex.begin(std::move(outbound));
  store.clear();  // Wire sends must own their snapshot independently of source blocks.
  ExchangeOperation moved = std::move(op);
  CHECK_THROWS_AS(op.receives_ready(), std::invalid_argument);
  CHECK_THROWS_AS(op.take_received(), std::invalid_argument);
  std::vector<cf::CompressedBlock> received;
  const bool early = !COMPQSIM_CONTRACT_CHECKS && ex.size() > 1;
  if (early) {
    while (!moved.receives_ready()) std::this_thread::yield();
    CHECK(moved.receives_ready());
    received = moved.take_received();
    CHECK_FALSE(moved.receives_ready());
    CHECK_THROWS_AS(moved.take_received(), std::invalid_argument);
    CHECK_THROWS_AS(ex.begin({}), std::runtime_error);
    // Even if MPI has already completed a send, its owning operation and
    // packed buffers must remain live until the caller explicitly completes it.
    CHECK(mem::MemoryManager::instance().external_host_bytes() >=
          host_before + 2 * std::uint64_t(ex.size()) * 64);
    CHECK(moved.complete().empty());
  } else {
    CHECK_FALSE(moved.receives_ready());
    CHECK_THROWS_AS(moved.take_received(), std::invalid_argument);
    received = moved.complete();
  }
  CHECK_FALSE(moved.receives_ready());
  CHECK_THROWS_AS(moved.take_received(), std::invalid_argument);
  CHECK_THROWS_AS(moved.complete(), std::invalid_argument);
  REQUIRE(comm::allreduce_and(received.size() == 2 * std::size_t(ex.size())));
  for (int src = 0; src < ex.size(); ++src) {
    for (unsigned i = 0; i < 2; ++i) {
      const auto& block = received[2 * src + i];
      CHECK(block.id == std::uint64_t(src * 1000 + ex.rank() * 10 + i));
      CHECK(block.meta.payload_len == 64);
      if (block.meta.payload_len == 64)
        CHECK(mem::block_payload_read(block)[0] ==
              std::byte{static_cast<std::uint8_t>(src + i)});
    }
  }
  // The old operation stays alive while the slot is reused. Empty receives
  // are also consumable exactly once in the supported implementation.
  auto next = ex.begin({});
  if (early) {
    CHECK(next.receives_ready());
    CHECK(next.take_received().empty());
    CHECK_THROWS_AS(next.take_received(), std::invalid_argument);
  }
  CHECK(next.complete().empty());
}

// 契约负例:接收预算与消息超界的检查(及就绪确认协同失败)
// 仅存在于契约检查构建;与被测行为同一步门控。
#if COMPQSIM_CONTRACT_CHECKS
TEST_CASE("receive budget shortfall fails the readiness barrier on all ranks",
          "[mpi][exchange]") {
  ExchangeConfig cfg = permissive_config();
  // 预算只容 1 块(64B);每 rank 发 R 块 → 必然超(单 rank 时也超)。
  cfg.receive_budget = 64;
  MpiBlockExchange ex(cfg);

  BlockStore store;
  std::vector<OutboundBlocks> outbound;
  for (int dst = 0; dst < ex.size(); ++dst) {
    OutboundBlocks out;
    out.dst = dst;
    store.push_back(make_block(1, std::byte{1}, 64));
    out.blocks.push_back(&store.back());
    store.push_back(make_block(2, std::byte{2}, 64));
    out.blocks.push_back(&store.back());
    outbound.push_back(std::move(out));
  }
  // 集体确认:所有 rank 协同抛出(不留未匹配请求);可清理失败 →
  // 槽位释放,交换器可复用。
  REQUIRE_THROWS_AS(ex.begin(std::move(outbound)).complete(), std::runtime_error);
  CHECK(ex.begin({}).complete().empty());
}

TEST_CASE("oversized declared packet fails readiness on all ranks", "[mpi][exchange]") {
  ExchangeConfig cfg = permissive_config();
  cfg.message_bound = 128;  // 一块 64B 载荷 + 信封 = 85B 可过;256B 超界
  MpiBlockExchange ex(cfg);
  const int R = ex.size();

  // 仅一个 rank(最高号)发超界包;其余发合规小包。所有 rank 的
  // complete 都必须在就绪确认点协同失败。
  cf::CompressedBlock block = ex.rank() == R - 1 ? make_block(9, std::byte{9}, 256)
                                                : make_block(9, std::byte{9}, 32);
  std::vector<OutboundBlocks> outbound;
  OutboundBlocks out;
  out.dst = 0;
  out.blocks.push_back(&block);
  outbound.push_back(std::move(out));
  // R==1 时唯一 rank 即最高号 rank,同样发超界包 → 同样在就绪确认失败。
  REQUIRE_THROWS_AS(ex.begin(std::move(outbound)).complete(), std::runtime_error);
  CHECK(ex.begin({}).complete().empty());
}
#endif  // COMPQSIM_CONTRACT_CHECKS
