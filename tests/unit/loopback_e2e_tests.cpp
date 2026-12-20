// Loopback 回环端到端(HIP/MPI-free;R=16 端点覆盖 rank>卡数的逻辑边界):
// 按窗口协议的输入交换形态(owner→executor)收发、exactly-once 期望集合、
// 误用检测(未齐 submit 即 wait / 双 submit / 新一轮未消费)、就绪确认
// 协同失败(超界包)、R=1 自环。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>

#include <vector>

#include "communication/exchange.hpp"
#include "communication/loopback_exchange.hpp"
#include "compression/block_format.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/memory_payload_port.hpp"
#include "support/block_fixture.hpp"
#include "state/compressed_state.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;
using comm::LoopbackNetwork;
using comm::OutboundBlocks;

namespace {

// ExchangeOperation 只能移动构造接管:移动赋值会绕过 abandon() 直接销毁
// 旧 Impl(pending 语义状态机被跳过),故编译期禁止。
static_assert(!std::is_move_assignable_v<comm::ExchangeOperation>,
              "ExchangeOperation must not be move-assignable");
static_assert(std::is_move_constructible_v<comm::ExchangeOperation>,
              "ExchangeOperation must stay move-constructible");

using compqsim::test::raw_block;

compqsim::runtime::MemoryPayloadPort loopback_port;

// 模拟一个 Stage 的输入交换形态:num_blocks 块按 owner=id%R 分片,
// 每组 blocks_per_group 块,executor=group%R;owner 把组内自己持有的块
// 发给该组 executor。返回每端点收到的块(executor 视角)。
std::vector<std::vector<cf::CompressedBlock>> run_input_exchange(
    int R, std::uint64_t num_blocks, std::uint64_t blocks_per_group,
    std::uint64_t block_len) {
  LoopbackNetwork net(R, {}, &loopback_port);
  // 发送意图持非拥有指针:块本体由本函数持有至 begin() 打包完成。
  std::vector<std::deque<cf::CompressedBlock>> storage(static_cast<std::size_t>(R));
  std::vector<std::vector<OutboundBlocks>> outbound(static_cast<std::size_t>(R));
  const std::uint64_t group_count = num_blocks / blocks_per_group;
  for (std::uint64_t g = 0; g < group_count; ++g) {
    const int executor = static_cast<int>(g % static_cast<std::uint64_t>(R));
    for (std::uint64_t k = 0; k < blocks_per_group; ++k) {
      // 组内块 id 布局无关紧要,这里用连续段模拟。
      const std::uint64_t id = g * blocks_per_group + k;
      const int owner = static_cast<int>(id % static_cast<std::uint64_t>(R));
      storage[static_cast<std::size_t>(owner)].push_back(
          raw_block(id, std::byte{static_cast<std::uint8_t>(g)}, block_len));
      const cf::CompressedBlock* block = &storage[static_cast<std::size_t>(owner)].back();
      bool found = false;
      for (auto& out : outbound[static_cast<std::size_t>(owner)]) {
        if (out.dst == executor) {
          out.blocks.push_back(block);
          found = true;
          break;
        }
      }
      if (!found) {
        OutboundBlocks out;
        out.dst = executor;
        out.blocks.push_back(block);
        outbound[static_cast<std::size_t>(owner)].push_back(std::move(out));
      }
    }
  }
  std::vector<std::vector<cf::CompressedBlock>> received(static_cast<std::size_t>(R));
  // 锁步的操作对象形态:全体 begin(未 complete 是合法中间态),再逐端点
  // complete 取回(complete 才推进全网传输)。
  std::vector<comm::ExchangeOperation> ops;
  ops.reserve(static_cast<std::size_t>(R));
  for (int r = 0; r < R; ++r) {
    ops.push_back(net.endpoint(r).begin(std::move(outbound[static_cast<std::size_t>(r)])));
  }
  for (int r = 0; r < R; ++r) {
    received[static_cast<std::size_t>(r)] = ops[static_cast<std::size_t>(r)].complete();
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
          CHECK(mem::block_payload_read(block)[0] == std::byte{static_cast<std::uint8_t>(g)});
        }
      }
      CHECK(found);
    }
  }
}

TEST_CASE("loopback duplicate outbound dst entries are all delivered in order", "[loopback]") {
  // 与 MpiBlockExchange 同一契约:同一 dst 的多个发送条目全体投递、保持发送序。
  LoopbackNetwork net(2, {}, &loopback_port);
  std::deque<cf::CompressedBlock> store;
  std::vector<OutboundBlocks> outbound0;
  std::uint64_t next_id = 200;
  for (const int n : {2, 1}) {
    OutboundBlocks out;
    out.dst = 1;
    for (int i = 0; i < n; ++i) {
      store.push_back(raw_block(next_id, std::byte{static_cast<std::uint8_t>(next_id - 200)}, 32));
      out.blocks.push_back(&store.back());
      ++next_id;
    }
    outbound0.push_back(std::move(out));
  }
  auto op0 = net.endpoint(0).begin(std::move(outbound0));
  auto op1 = net.endpoint(1).begin({});
  static_cast<void>(op0.complete());
  const std::vector<cf::CompressedBlock> received = op1.complete();
  REQUIRE(received.size() == 3);
  for (std::size_t i = 0; i < received.size(); ++i) {
    CHECK(received[i].id == 200 + i);
  }
}

TEST_CASE("loopback sharding invariant: shards exactly partition the block space",
          "[loopback][state]") {
  // 归属公式(holder(b) = b mod R)由 distribution_tests 权威断言;本用例
  // 只验证集成侧积分:R 个真实容器 shard 对全块空间构成精确划分
  //(每块恰属一个 shard,无重无漏),发布后 held 与 initial 计数一致。
  const int R = 16;
  const compqsim::StateLayout layout(10, 4);  // 64 块
  std::set<compqsim::BlockId> covered;
  for (int r = 0; r < R; ++r) {
    compqsim::CompressedState shard(layout, r, R);
    for (std::uint64_t k = 0; k < shard.initial_block_count(); ++k) {
      const compqsim::BlockId id = shard.initial_block_id(k);
      CHECK(covered.insert(id).second);  // 无重:跨 shard 恰出现一次
      shard.publish(raw_block(id, std::byte{1}, 128));
    }
    CHECK(shard.held_count() == shard.initial_block_count());
  }
  CHECK(covered.size() == layout.num_blocks());  // 无漏:全空间被划分
  // 空分片:num_blocks(2) < R(16) 时 rank 2..15 持有 0 块仍为合法状态。
  const compqsim::StateLayout small(5, 4);  // 2 块
  for (int r = 2; r < 16; ++r) {
    compqsim::CompressedState empty_shard(small, r, 16);
    CHECK(empty_shard.initial_block_count() == 0);
    CHECK(empty_shard.held_count() == 0);
  }
}

TEST_CASE("ExchangeOperation::completed is a local no-wire operation", "[loopback][exchange]") {
  comm::ExchangeOperation op = comm::ExchangeOperation::completed();
  CHECK(op.poll());
  CHECK_FALSE(op.complete_may_block());
  CHECK(op.complete().empty());
  CHECK_THROWS_AS(op.complete(), std::invalid_argument);
}

TEST_CASE("loopback detects protocol misuse", "[loopback]") {
  LoopbackNetwork net(3, {}, &loopback_port);
  cf::CompressedBlock block = raw_block(1, std::byte{1}, 32);
  std::vector<OutboundBlocks> out;
  OutboundBlocks ob;
  ob.dst = (0 + 1) % 3;
  ob.blocks.push_back(&block);
  out.push_back(std::move(ob));
  auto op0 = net.endpoint(0).begin(std::move(out));

  // 未全体 begin 即 complete → 死锁检测(抛错而非悬挂)。
  CHECK_THROWS_AS(op0.complete(), std::runtime_error);
  CHECK(net.unsubmitted() == 2);
  // 协同失败未发生、传输未推进:该操作对象仍可完成。
  auto op1 = net.endpoint(1).begin({});
  auto op2 = net.endpoint(2).begin({});
  std::vector<cf::CompressedBlock> got = op0.complete();
  CHECK(got.empty());
  (void)op1.complete();
  (void)op2.complete();

  // 单槽:操作在途时不得再 begin。
  auto again0 = net.endpoint(0).begin({});
  CHECK_THROWS_AS(net.endpoint(0).begin({}), std::runtime_error);
  auto again1 = net.endpoint(1).begin({});
  auto again2 = net.endpoint(2).begin({});
  (void)again0.complete();
  (void)again1.complete();
  (void)again2.complete();

  // 缺省/移动后对象上 complete = invalid_argument(无 pending 轮)。
  comm::ExchangeOperation absent;
  CHECK_THROWS_AS(absent.complete(), std::invalid_argument);
}

TEST_CASE("loopback abandoned operation poisons its endpoint", "[loopback]") {
  LoopbackNetwork net(2, {}, &loopback_port);
  {
    auto op = net.endpoint(0).begin({});
    auto op1 = net.endpoint(1).begin({});
    (void)op1.complete();
  }  // op 未 complete 即析构(异常展开语义)→ 端点 0 毒化
  CHECK_THROWS_AS(net.endpoint(0).begin({}), std::runtime_error);
  // 毒化是端点局部的:其他端点仍可开启新轮;但锁步推进要求全体参与,
  // 被毒化端点永远缺席 → 新轮不可推进(作业必须走失败路径,这正是
  // 毒化语义的用途)。
  {
    auto other = net.endpoint(1).begin({});
    CHECK_THROWS_AS(other.complete(), std::runtime_error);  // 等待缺席端点 = 死锁检测
  }
}

TEST_CASE("loopback injected post-transfer failure takes the job-failure entry",
          "[loopback]") {
  // "已贴出请求后失败"用例(评审要求):注入点在全网传输完成之后
  //(MPI 实现的 Irecv/Isend 贴出后等价时刻)。断言:经作业级失败入口
  // (不普通返回;测试桩以抛出模拟"不返回")、入口被调用时操作仍处
  // 在途(未进入可清理失败态)。
  struct JobAbortMarker : std::runtime_error {
    using std::runtime_error::runtime_error;
  };
  LoopbackNetwork net(2, {}, &loopback_port);
  bool hook_called = false;
  net.set_abort_hook([&hook_called] {
    hook_called = true;
    throw JobAbortMarker("injected job abort");
  });
  net.set_fail_after_post(true);

  std::optional<comm::ExchangeOperation> op0;
  op0.emplace(net.endpoint(0).begin({}));
  auto op1 = net.endpoint(1).begin({});
  REQUIRE_THROWS_AS(op0->complete(), JobAbortMarker);
  CHECK(hook_called);
  // op0 未完成也未进入可清理失败态;异常路径析构(毒化)是唯一后继。
  op0.reset();  // 析构 = 异常展开语义(移动赋值已被编译期禁止)
  CHECK_THROWS_AS(net.endpoint(0).begin({}), std::runtime_error);
  // 对端 op1 已"贴出"等待消费:其 complete 仍可推进(锁步投递已完成)。
  CHECK(op1.complete().empty());
}

// 契约负例:消息超界检查与就绪协同失败仅契约构建。
#if COMPQSIM_CONTRACT_CHECKS
TEST_CASE("loopback readiness fails collectively on oversized packets", "[loopback]") {
  comm::ExchangeConfig cfg;
  cfg.message_bound = 100;  // 13+21+32=66 可过;13+21+256=290 不可
  LoopbackNetwork net(3, cfg, &loopback_port);
  auto op0 = net.endpoint(0).begin({});
  auto op1 = net.endpoint(1).begin({});
  cf::CompressedBlock bad_block = raw_block(5, std::byte{5}, 256);
  std::vector<OutboundBlocks> bad;
  OutboundBlocks ob;
  ob.dst = 0;
  ob.blocks.push_back(&bad_block);
  bad.push_back(std::move(ob));
  auto op2 = net.endpoint(2).begin(std::move(bad));
  // 与 MPI 实现一致:本地失败延迟到就绪确认,全体端点在 complete 处
  // 协同失败(可清理失败:槽位释放,交换器可复用 —— 锁步网络中"复用"
  // = 各端点可开启并完成新一轮)。
  CHECK_THROWS_AS(op2.complete(), std::runtime_error);
  CHECK_THROWS_AS(op0.complete(), std::runtime_error);
  CHECK_THROWS_AS(op1.complete(), std::runtime_error);
  // Failed-clean consumption returns every endpoint to the not-yet-begun
  // state of the next round, including the endpoint that carried the error.
  CHECK(net.unsubmitted() == 3);
  auto r0 = net.endpoint(0).begin({});
  auto r1 = net.endpoint(1).begin({});
  auto r2 = net.endpoint(2).begin({});
  CHECK(r0.complete().empty());
  CHECK(r1.complete().empty());
  CHECK(r2.complete().empty());
}
#endif  // COMPQSIM_CONTRACT_CHECKS

TEST_CASE("singleton loopback round-trips through the wire format", "[loopback]") {
  LoopbackNetwork net(1, {}, &loopback_port);
  cf::CompressedBlock block = raw_block(42, std::byte{0x5A}, 48);
  std::vector<OutboundBlocks> out;
  OutboundBlocks ob;
  ob.dst = 0;
  ob.blocks.push_back(&block);
  out.push_back(std::move(ob));
  std::vector<cf::CompressedBlock> got = net.endpoint(0).begin(std::move(out)).complete();
  REQUIRE(got.size() == 1);
  CHECK(got[0].id == 42);
  CHECK(mem::block_payload_read(got[0])[0] == std::byte{0x5A});
}

TEST_CASE("loopback begin snapshots payloads; caller storage is free after begin",
          "[loopback]") {
  // 与 MPI 实现同一快照契约(exchange_tests 的无 MPI 对应):begin()
  // 返回前完成打包,此后源块修改不影响传输内容。
  LoopbackNetwork net(2, {}, &loopback_port);
  cf::CompressedBlock block = raw_block(9, std::byte{0x9}, 32);
  std::vector<OutboundBlocks> out;
  OutboundBlocks ob;
  ob.dst = 1;
  ob.blocks.push_back(&block);
  out.push_back(std::move(ob));

  auto op0 = net.endpoint(0).begin(std::move(out));
  auto op1 = net.endpoint(1).begin({});
  // begin 后改写源载荷(池填充,模拟修改)。
  std::byte* src = mem::MemoryManager::instance().host_write(block.payload, 32);
  std::fill(src, src + 32, std::byte{0xD0});

  CHECK(op0.complete().empty());  // 端点 1 未发块 → 端点 0 收空
  std::vector<cf::CompressedBlock> got = op1.complete();
  REQUIRE(got.size() == 1);
  CHECK(got[0].id == 9);
  REQUIRE(got[0].meta.payload_len == 32);
  CHECK(mem::block_payload_read(got[0])[0] == std::byte{0x9});
}
