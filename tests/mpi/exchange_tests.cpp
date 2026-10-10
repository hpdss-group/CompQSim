// MpiBlockExchange 契约测试(np∈{1,2,3,5}):全互联收发、聚合分包、
// 自发/空发、就绪确认两分支(预算不足共同退出、超界协同失败)。
// 用例全体以“每个 rank 都执行同一集体调用序”书写 —— SPMD 集体语义。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "communication/exchange.hpp"
#include "communication/mpi_exchange.hpp"
#include "compression/block_format.hpp"

namespace comm = compqsim::communication;
using comm::BlockExchange;
using comm::ExchangeConfig;
using comm::MpiBlockExchange;
using comm::OutboundBlocks;
namespace cf = compqsim::compression;

namespace {

cf::CompressedBlock make_block(std::uint64_t id, std::byte fill, std::uint32_t len) {
  cf::CompressedBlock block;
  block.id = id;
  block.meta.amplitude_count = 4;
  block.meta.payload_len = len;
  block.payload.assign(len, fill);
  return block;
}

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
  std::vector<OutboundBlocks> outbound;
  for (int dst = 0; dst < R; ++dst) {
    OutboundBlocks out;
    out.dst = dst;
    out.blocks.push_back(make_block(static_cast<std::uint64_t>(me) * R + dst,
                                    std::byte{static_cast<std::uint8_t>(me)}, 64));
    outbound.push_back(std::move(out));
  }
  ex.submit(std::move(outbound));
  std::vector<cf::CompressedBlock> received = ex.wait();

  REQUIRE(received.size() == static_cast<std::size_t>(R));
  // 按源端点升序、源内发送序:第 src 个收到的块 id = src*R + me。
  for (int src = 0; src < R; ++src) {
    const cf::CompressedBlock& block = received[static_cast<std::size_t>(src)];
    CHECK(block.id == static_cast<std::uint64_t>(src) * R + me);
    REQUIRE(!block.payload.empty());
    CHECK(block.payload.front() == std::byte{static_cast<std::uint8_t>(src)});
    CHECK(block.payload.size() == 64);
  }
}

TEST_CASE("aggregation splits by blocks-per-message and keeps order", "[mpi][exchange]") {
  ExchangeConfig cfg = permissive_config();
  cfg.packing.max_blocks_per_message = 2;  // 5 块 → ≥3 包
  MpiBlockExchange ex(cfg);
  const int R = ex.size();

  // 全部发给 rank (me+1)%R:id 递增,payload 首字节随 id 变化。
  const int dst = (ex.rank() + 1) % R;
  std::vector<OutboundBlocks> outbound;
  OutboundBlocks out;
  out.dst = dst;
  for (std::uint64_t i = 0; i < 5; ++i) {
    out.blocks.push_back(make_block(100 + i, std::byte{static_cast<std::uint8_t>(i)}, 32));
  }
  outbound.push_back(std::move(out));
  ex.submit(std::move(outbound));
  std::vector<cf::CompressedBlock> received = ex.wait();

  if (R == 1) {
    REQUIRE(received.size() == 5);
  } else {
    // 只有前驱发给我(rank (me+1)%R 是它的目标);其余方向的交换为空。
    REQUIRE(received.size() == 5);
  }
  for (std::size_t i = 0; i < received.size(); ++i) {
    CHECK(received[i].id == 100 + i);
    CHECK(received[i].payload.front() ==
          std::byte{static_cast<std::uint8_t>(i)});
  }
}

TEST_CASE("empty and self-only submissions complete", "[mpi][exchange]") {
  MpiBlockExchange ex(permissive_config());
  const int me = ex.rank();

  SECTION("empty outbound round-trips empty") {
    ex.submit({});
    std::vector<cf::CompressedBlock> received = ex.wait();
    CHECK(received.empty());
  }
  SECTION("self-only delivery in singleton runs the fast path") {
    if (ex.size() == 1) {
      std::vector<OutboundBlocks> outbound;
      OutboundBlocks out;
      out.dst = 0;
      out.blocks.push_back(make_block(7, std::byte{0x5A}, 48));
      outbound.push_back(std::move(out));
      ex.submit(std::move(outbound));
      std::vector<cf::CompressedBlock> received = ex.wait();
      REQUIRE(received.size() == 1);
      CHECK(received[0].id == 7);
      CHECK(received[0].payload.front() == std::byte{0x5A});
    }
    (void)me;
  }
}

// 契约负例(ADR 0009):接收预算与消息超界的检查(及就绪确认协同失败)
// 仅存在于契约检查构建;与被测行为同一步门控。
#if COMPQSIM_CONTRACT_CHECKS
TEST_CASE("receive budget shortfall fails the readiness barrier on all ranks",
          "[mpi][exchange]") {
  ExchangeConfig cfg = permissive_config();
  // 预算只容 1 块(64B);每 rank 发 R 块 → 必然超(单 rank 时也超)。
  cfg.receive_budget = 64;
  MpiBlockExchange ex(cfg);
  const int R = ex.size();

  std::vector<OutboundBlocks> outbound;
  for (int dst = 0; dst < R; ++dst) {
    OutboundBlocks out;
    out.dst = dst;
    out.blocks.push_back(make_block(1, std::byte{1}, 64));
    out.blocks.push_back(make_block(2, std::byte{2}, 64));
    outbound.push_back(std::move(out));
  }
  ex.submit(std::move(outbound));
  // 集体确认:所有 rank 协同抛出(不留未匹配请求)。
  REQUIRE_THROWS_AS(ex.wait(), std::runtime_error);
}

TEST_CASE("oversized declared packet fails readiness on all ranks", "[mpi][exchange]") {
  ExchangeConfig cfg = permissive_config();
  cfg.message_bound = 128;  // 一块 64B 载荷 + 信封 ≈ 83B 可过;256B 超界
  MpiBlockExchange ex(cfg);
  const int R = ex.size();

  // 仅一个 rank(最高号)发超界包;其余发合规小包。所有 rank 的 wait
  // 都必须在就绪确认点协同失败。
  std::vector<OutboundBlocks> outbound;
  OutboundBlocks out;
  out.dst = 0;
  if (ex.rank() == R - 1) {
    out.blocks.push_back(make_block(9, std::byte{9}, 256));
  } else {
    out.blocks.push_back(make_block(9, std::byte{9}, 32));
  }
  outbound.push_back(std::move(out));
  ex.submit(std::move(outbound));
  // R==1 时唯一 rank 即最高号 rank,同样发超界包 → 同样在就绪确认失败。
  REQUIRE_THROWS_AS(ex.wait(), std::runtime_error);
}

#endif  // COMPQSIM_CONTRACT_CHECKS

TEST_CASE("double submit or wait without submit is rejected", "[mpi][exchange]") {
  MpiBlockExchange ex(permissive_config());
  std::vector<OutboundBlocks> outbound;
  OutboundBlocks out;
  out.dst = ex.rank() % ex.size();
  out.blocks.push_back(make_block(1, std::byte{1}, 16));
  outbound.push_back(std::move(out));
  ex.submit(std::move(outbound));
  REQUIRE_THROWS_AS(ex.submit({}), std::runtime_error);  // 未 wait 不得再 submit
  (void)ex.wait();

  REQUIRE_THROWS_AS(ex.wait(), std::runtime_error);  // 无 pending submit
}
