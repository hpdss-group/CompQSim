// Loopback 回环端到端(HIP/MPI-free;R=16 端点覆盖 rank>卡数的逻辑边界):
// 按窗口协议的输入交换形态(owner→executor)收发、exactly-once 期望集合、
// 误用检测(未齐 submit 即 wait / 双 submit / 新一轮未消费)、就绪确认
// 协同失败(超界包)、R=1 自环。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>

#include "communication/exchange.hpp"
#include "communication/loopback_exchange.hpp"
#include "compression/block_format.hpp"
#include "state/compressed_state.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;
using comm::LoopbackNetwork;
using comm::OutboundBlocks;

namespace {

cf::CompressedBlock raw_block(std::uint64_t id, std::byte fill, std::uint32_t len) {
  cf::CompressedBlock block;
  block.id = id;
  block.meta.codec = cf::kCodecRaw;
  block.meta.amplitude_count = len / 16;
  block.meta.payload_len = len;
  block.payload.assign(len, fill);
  return block;
}

// 模拟一个 Stage 的输入交换形态:num_blocks 块按 owner=id%R 分片,
// 每组 blocks_per_group 块,executor=group%R;owner 把组内自己持有的块
// 发给该组 executor。返回每端点收到的块(executor 视角)。
std::vector<std::vector<cf::CompressedBlock>> run_input_exchange(
    int R, std::uint64_t num_blocks, std::uint64_t blocks_per_group,
    std::uint64_t block_len) {
  LoopbackNetwork net(R);
  std::vector<std::vector<OutboundBlocks>> outbound(static_cast<std::size_t>(R));
  const std::uint64_t group_count = num_blocks / blocks_per_group;
  for (std::uint64_t g = 0; g < group_count; ++g) {
    const int executor = static_cast<int>(g % static_cast<std::uint64_t>(R));
    for (std::uint64_t k = 0; k < blocks_per_group; ++k) {
      // 组内块 id 布局无关紧要,这里用连续段模拟。
      const std::uint64_t id = g * blocks_per_group + k;
      const int owner = static_cast<int>(id % static_cast<std::uint64_t>(R));
      bool found = false;
      for (auto& out : outbound[static_cast<std::size_t>(owner)]) {
        if (out.dst == executor) {
          out.blocks.push_back(raw_block(id, std::byte{static_cast<std::uint8_t>(g)}, block_len));
          found = true;
          break;
        }
      }
      if (!found) {
        OutboundBlocks out;
        out.dst = executor;
        out.blocks.push_back(
            raw_block(id, std::byte{static_cast<std::uint8_t>(g)}, block_len));
        outbound[static_cast<std::size_t>(owner)].push_back(std::move(out));
      }
    }
  }
  std::vector<std::vector<cf::CompressedBlock>> received(static_cast<std::size_t>(R));
  for (int r = 0; r < R; ++r) {
    net.endpoint(r).submit(std::move(outbound[static_cast<std::size_t>(r)]));
  }
  for (int r = 0; r < R; ++r) {
    received[static_cast<std::size_t>(r)] = net.endpoint(r).wait();
  }
  return received;
}

}  // namespace

TEST_CASE("loopback input exchange delivers exactly-once per executor", "[loopback]") {
  const int R = 16;             // rank > 卡数(逻辑覆盖)
  const std::uint64_t bpg = 4;  // blocks per group
  const std::uint64_t groups = 24;
  const std::uint64_t num_blocks = groups * bpg;

  std::vector<std::vector<cf::CompressedBlock>> received =
      run_input_exchange(R, num_blocks, bpg, 64);

  // exactly-once:全部块恰好到达各 executor 一次。
  std::map<std::uint64_t, int> arrivals;
  for (const auto& blocks : received) {
    for (const auto& block : blocks) {
      arrivals[block.id]++;
    }
  }
  REQUIRE(arrivals.size() == num_blocks);
  for (const auto& [id, count] : arrivals) {
    CHECK(count == 1);
    CHECK(id < num_blocks);
  }
  // executor=group%R:executor r 收到的块恰为 g≡r (mod R) 的组。
  for (std::uint64_t g = 0; g < groups; ++g) {
    const int executor = static_cast<int>(g % static_cast<std::uint64_t>(R));
    for (std::uint64_t k = 0; k < bpg; ++k) {
      const std::uint64_t id = g * bpg + k;
      const auto& blocks = received[static_cast<std::size_t>(executor)];
      bool found = false;
      for (const auto& block : blocks) {
        if (block.id == id) {
          found = true;
          CHECK(block.payload.front() == std::byte{static_cast<std::uint8_t>(g)});
        }
      }
      CHECK(found);
    }
  }
}

TEST_CASE("loopback sharding invariant: owner rule matches state container",
          "[loopback][state]") {
  const int R = 16;
  const compqsim::StateLayout layout(10, 4);  // 64 块
  for (int r = 0; r < R; ++r) {
    compqsim::CompressedState shard(layout, r, R);
    CHECK(shard.owned_block_count() == 4);  // 64 块 / R=16
    CHECK_FALSE(shard.complete());          // 期望 4 块尚未插入
    for (std::uint64_t k = 0; k < shard.owned_block_count(); ++k) {
      const std::uint64_t id =
          static_cast<std::uint64_t>(r) + k * static_cast<std::uint64_t>(R);
      shard.replace_block(raw_block(id, std::byte{1}, 64));
    }
    CHECK(shard.complete());
    CHECK(shard.storage_statistics().block_count == 4);
    // 分片规则:placement 归属与取模一致,owns 精确划分。
    const compqsim::BlockPlacement& placement = shard.placement();
    for (std::uint64_t id = 0; id < layout.num_blocks(); ++id) {
      CHECK(placement.owner(id) == static_cast<int>(id % 16));
      CHECK(shard.owns(id) == (id % 16 == static_cast<std::uint64_t>(r)));
    }
  }
  // 空分片:num_blocks(2)< R(16)时 rank 2..15 一块不持有,complete() 恒真。
  const compqsim::StateLayout small(5, 4);  // 2 块
  for (int r = 2; r < 16; ++r) {
    compqsim::CompressedState empty_shard(small, r, 16);
    CHECK(empty_shard.owned_block_count() == 0);
    CHECK(empty_shard.complete());  // 空分片合法
  }
}

TEST_CASE("loopback detects protocol misuse", "[loopback]") {
  LoopbackNetwork net(3);
  std::vector<OutboundBlocks> out;
  OutboundBlocks ob;
  ob.dst = (0 + 1) % 3;
  ob.blocks.push_back(raw_block(1, std::byte{1}, 32));
  out.push_back(std::move(ob));
  net.endpoint(0).submit(std::move(out));

  // 未全体 submit 即 wait → 死锁检测(抛错而非悬挂)。
  CHECK_THROWS_AS(net.endpoint(0).wait(), std::runtime_error);
  CHECK(net.unsubmitted() == 2);

  // 补齐其余端点后可推进。
  net.endpoint(1).submit({});
  net.endpoint(2).submit({});
  std::vector<cf::CompressedBlock> got = net.endpoint(0).wait();
  CHECK(got.empty());
  net.endpoint(1).wait();
  net.endpoint(2).wait();

  // 双 submit(未 wait)拒绝。
  net.endpoint(0).submit({});
  CHECK_THROWS_AS(net.endpoint(0).submit({}), std::runtime_error);
  net.endpoint(1).submit({});
  net.endpoint(2).submit({});
  (void)net.endpoint(0).wait();
  (void)net.endpoint(1).wait();
  (void)net.endpoint(2).wait();

  // 无 pending submit 的 wait 拒绝。
  CHECK_THROWS_AS(net.endpoint(0).wait(), std::runtime_error);
}

// 契约负例(ADR 0009):消息超界检查与就绪协同失败仅契约构建。
#if COMPQSIM_CONTRACT_CHECKS
TEST_CASE("loopback readiness fails collectively on oversized packets", "[loopback]") {
  comm::ExchangeConfig cfg;
  cfg.message_bound = 100;  // 13+19+32=64 可过;13+19+256=288 不可
  LoopbackNetwork net(3, cfg);
  net.endpoint(0).submit({});
  net.endpoint(1).submit({});
  std::vector<OutboundBlocks> bad;
  OutboundBlocks ob;
  ob.dst = 0;
  ob.blocks.push_back(raw_block(5, std::byte{5}, 256));
  bad.push_back(std::move(ob));
  net.endpoint(2).submit(std::move(bad));
  // 与 MPI 实现一致:本地失败延迟到就绪确认,全体端点在 wait 处协同失败。
  CHECK_THROWS_AS(net.endpoint(2).wait(), std::runtime_error);
  CHECK_THROWS_AS(net.endpoint(0).wait(), std::runtime_error);
  CHECK_THROWS_AS(net.endpoint(1).wait(), std::runtime_error);
}
#endif  // COMPQSIM_CONTRACT_CHECKS

TEST_CASE("singleton loopback round-trips through the wire format", "[loopback]") {
  LoopbackNetwork net(1);
  std::vector<OutboundBlocks> out;
  OutboundBlocks ob;
  ob.dst = 0;
  ob.blocks.push_back(raw_block(42, std::byte{0x5A}, 48));
  out.push_back(std::move(ob));
  net.endpoint(0).submit(std::move(out));
  std::vector<cf::CompressedBlock> got = net.endpoint(0).wait();
  REQUIRE(got.size() == 1);
  CHECK(got[0].id == 42);
  CHECK(got[0].payload.front() == std::byte{0x5A});
}
