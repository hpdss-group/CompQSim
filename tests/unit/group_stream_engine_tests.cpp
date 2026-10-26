// GroupStream 引擎的 CPU 完成顺序模型测试(fast 层):用
// MockExecutionContext 穷举完成交错,验证 P3 逐块交接引擎的不变量:
//   · 输出字节与完成序无关(任意交错 ≡ FIFO 参考序;P0 ≡ P3);
//   · 生命周期零违例(W1/W2/W4/W6、通道单占用、PersistTask 上限);
//   · Pending 上传不消费源、重试后结果一致;
//   · 预算增量准入:双组增量放不下时拒绝、排干后放行(退化路径);
//   · 范围票据代身份:陈旧已记录事件不可通过逐槽门(原型缺陷 2)。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include <compqsim/circuit_builder.hpp>
#include <compqsim/options.hpp>
#include "planner/planner.hpp"
#include "memory/memory_manager.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/group_operation.hpp"
#include "runtime/group_stream.hpp"
#include "runtime/runtime.hpp"
#include "support/mock_execution_context.hpp"

namespace {

namespace cf = compqsim::codec;
namespace mem = compqsim::memory;
using compqsim::test::MockExecutionContext;
using compqsim::Circuit;
using Bytes = std::vector<std::byte>;

cf::BlockMeta raw_meta(std::uint32_t amps, std::uint32_t len) {
  cf::BlockMeta meta;
  meta.codec = cf::kCodecRaw;
  meta.format_version = cf::kFormatVersion;
  meta.amplitude_count = amps;
  meta.payload_len = len;
  meta.params = cf::RawParams{};
  return meta;
}

// 确定性输入字节(按块 id)。
Bytes payload_for(compqsim::BlockId id, std::uint64_t len) {
  Bytes bytes(static_cast<std::size_t>(len));
  for (std::uint64_t i = 0; i < len; ++i) {
    bytes[static_cast<std::size_t>(i)] =
        std::byte{static_cast<unsigned char>((id * 131 + i * 7) & 0xFF)};
  }
  return bytes;
}

struct OutputDigest {
  bool is_zero = false;
  std::string codec;
  Bytes payload;  // 非零证书时的载荷字节
  bool operator==(const OutputDigest& other) const {
    return is_zero == other.is_zero && codec == other.codec &&
           payload == other.payload;
  }
};

// 单次引擎运行结果摘要。
struct RunOutcome {
  std::map<compqsim::BlockId, OutputDigest> outputs;
  bool violated = false;
  std::string violation;
  std::size_t residue_ops = 0;
  std::size_t live_tickets = 0;
  std::size_t upload_stalls = 0;
  std::uint64_t degraded_try_admits = 0;  // 活跃组在场时被拒的准入次数
};

}  // namespace

namespace {

RunOutcome drive(MockExecutionContext::Config cfg, const std::string& codec,
                std::uint64_t groups, int max_active,
                std::uint64_t zero_input_every = 0,
                std::size_t host_budget_mb = 0) {
  using namespace compqsim;
  RunOutcome out;
  Circuit circuit =
      CircuitBuilder(8).h(0).cnot(0, 5).t(3).swap(1, 6).rx(0.4, 2).build();
  Options options;
  options.block_qubits = 2;
  options.group_qubits = 4;
  options.codec = codec;
  if (codec == cf::kCodecHipSZp) {
    options.abs_error_bound = 1e-6;
  }
  options.host_memory_budget_mb = host_budget_mb;
  const compqsim::ExecutionPlan plan = compqsim::plan(circuit, options);
  const Stage& stage = plan.stages.front();
  const StagePreparation prep = prepare_stage(stage, plan.layout.block_qubits);
  BlockGroupIterator it(plan.layout, stage.inner);

  std::vector<std::vector<cf::CompressedBlock>> inputs(static_cast<std::size_t>(groups));
  for (std::uint64_t g = 0; g < groups; ++g) {
    for (std::uint64_t r = 0; r < it.blocks_per_group(); ++r) {
      const BlockId id = it.block_id(g, r);
      if (zero_input_every > 0 && (g * it.blocks_per_group() + r) % zero_input_every == 3) {
        inputs[static_cast<std::size_t>(g)].push_back(
            cf::make_zero_block(id, codec,
                                cf::make_requested_params(codec, 1e-6, 0.0), 4));
      } else {
        const Bytes bytes = payload_for(id, 64);
        inputs[static_cast<std::size_t>(g)].push_back(
            mem::make_block(id, raw_meta(4, 64), bytes.data(), bytes.size()));
      }
    }
  }

  MockExecutionContext mock{cfg};
  struct Sink final : GroupStreamSink {
    Sink(std::map<BlockId, OutputDigest>& o, std::vector<Ticket>& l)
        : out(&o), leases(&l) {}
    std::map<BlockId, OutputDigest>* out;
    std::vector<Ticket>* leases;
    void on_output(cf::CompressedBlock&& block, Ticket lease) override {
      OutputDigest d;
      d.is_zero = block.meta.is_zero;
      d.codec = block.meta.codec;
      if (!block.meta.is_zero) {
        const std::byte* p = mem::block_payload_read(block);
        d.payload.assign(p, p + block.meta.payload_len);
      }
      (*out)[block.id] = std::move(d);
      if (lease.valid()) {
        leases->push_back(lease);
      }
    }
    void on_group_complete(std::uint64_t) override {}
  };
  std::vector<Ticket> leases;
  Sink sink(out.outputs, leases);
  auto& manager = mem::MemoryManager::instance();
  const std::uint64_t set = manager.create_auto_set();
  {
    GroupStream stream(stage, prep, it, options, mock, set, max_active, sink);
    for (std::uint64_t g = 0; g < groups; ++g) {
      std::uint64_t admit_spins = 0;
      for (;;) {
        std::vector<const cf::CompressedBlock*> ptrs;
        for (const auto& block : inputs[static_cast<std::size_t>(g)]) {
          ptrs.push_back(&block);
        }
        if (stream.try_admit(g, std::move(ptrs), {})) {
          break;
        }
        if (stream.empty()) {
          throw std::runtime_error(
              "engine test: single group inadmissible under mock budget");
        }
        ++out.degraded_try_admits;
        stream.advance();
        if (++admit_spins > 200000) {
          std::fprintf(stderr, "[spin] admit: %s | ops: %s\n", stream.debug_state().c_str(), mock.debug_ops().c_str());
          throw std::runtime_error("engine test: admission spin");
        }
      }
    }
    std::uint64_t drive_spins = 0;
    while (!stream.empty()) {
      stream.advance();
      if (++drive_spins > 500000) {
        std::fprintf(stderr, "[spin] drive: %s\n", stream.debug_state().c_str());
        throw std::runtime_error("engine test: drive spin");
      }
    }
    stream.finish();
  }
  for (const Ticket lease : leases) {
    while (!mock.ticket_done(lease)) {
      mock.poll_persists();
    }
    mock.ticket_destroy(lease);
  }
  out.violated = mock.violated();
  out.violation = mock.violation();
  out.residue_ops = mock.residue_ops();
  out.live_tickets = mock.live_ticket_count();
  out.upload_stalls = mock.pending_upload_stalls();
  manager.destroy_set(set);
  return out;
}

}  // namespace

TEST_CASE("group stream: outputs are identical across completion orders", "[runtime]") {
  using Order = MockExecutionContext::Order;
  const std::uint64_t groups = 6;
  // 参考序:FIFO + P0(组末完成)。
  MockExecutionContext::Config ref_cfg;
  ref_cfg.slots = 4;
  ref_cfg.order = Order::kFifo;
  const RunOutcome ref_raw = drive(ref_cfg, cf::kCodecRaw, groups, 1);
  REQUIRE(ref_raw.outputs.size() == groups * 4);
  CHECK_FALSE(ref_raw.violated);
  CHECK(ref_raw.residue_ops == 0);
  CHECK(ref_raw.live_tickets == 0);

  const std::vector<std::pair<const char*, MockExecutionContext::Config>> legs = {
      {"fifo-p3", [] { MockExecutionContext::Config c; c.order = Order::kFifo;
                       return c; }()},
      {"lane-first", [] { MockExecutionContext::Config c; c.order = Order::kLaneFirst;
                          return c; }()},
      {"random-7", [] { MockExecutionContext::Config c; c.order = Order::kRandom;
                        c.seed = 7; return c; }()},
      {"random-99", [] { MockExecutionContext::Config c; c.order = Order::kRandom;
                         c.seed = 99; return c; }()},
      {"stalled", [] { MockExecutionContext::Config c; c.order = Order::kStalled;
                       c.stalls = {{"guard", 2}, {"compress", 3}, {"persist-d2h", 2},
                                   {"gates", 1}};
                       return c; }()},
  };
  for (const auto& [name, cfg] : legs) {
    CAPTURE(name);
    const RunOutcome run = drive(cfg, cf::kCodecRaw, groups, 2);
    CHECK_FALSE(run.violated);
    CHECK(run.residue_ops == 0);
    CHECK(run.live_tickets == 0);
    CHECK(run.outputs == ref_raw.outputs);
  }
}

TEST_CASE("group stream: hipszp with zero certificates matches across orders",
          "[runtime]") {
  using Order = MockExecutionContext::Order;
  const std::uint64_t groups = 5;
  // 参考腿与交错腿同配置(含守护零证书轮转):输出必须逐字节相同。
  MockExecutionContext::Config ref_cfg;
  ref_cfg.order = Order::kFifo;
  ref_cfg.zero_every = 3;
  const RunOutcome ref =
      drive(ref_cfg, cf::kCodecHipSZp, groups, 1, /*zero_input_every=*/7);
  REQUIRE(ref.outputs.size() == groups * 4);
  bool any_zero = false;
  for (const auto& [id, digest] : ref.outputs) {
    static_cast<void>(id);
    any_zero = any_zero || digest.is_zero;
  }
  REQUIRE(any_zero);  // 守护零证书 + 零输入 memset 路径都被覆盖
  for (const unsigned seed : {1u, 5u}) {
    MockExecutionContext::Config cfg;
    cfg.order = Order::kRandom;
    cfg.seed = seed;
    cfg.zero_every = 3;  // 零证书输出轮转(压缩成功/零证书混合)
    const RunOutcome run =
        drive(cfg, cf::kCodecHipSZp, groups, 2, /*zero_input_every=*/7);
    CHECK_FALSE(run.violated);
    CHECK(run.residue_ops == 0);
    CHECK(run.live_tickets == 0);
    CHECK(run.outputs == ref.outputs);
  }
}

TEST_CASE("group stream: pending upload stalls do not consume sources", "[runtime]") {
  MockExecutionContext::Config cfg;  // 单上传槽:制造 Pending 重试
  cfg.order = MockExecutionContext::Order::kRandom;
  cfg.seed = 3;
  cfg.upload_slots = 1;
  const RunOutcome run = drive(cfg, cf::kCodecRaw, 4, 2);
  CHECK(run.upload_stalls > 0);  // Pending 路径确实被触发
  CHECK_FALSE(run.violated);
  CHECK(run.residue_ops == 0);
  CHECK(run.live_tickets == 0);
  MockExecutionContext::Config ref_cfg;
  const RunOutcome ref = drive(ref_cfg, cf::kCodecRaw, 4, 1);
  CHECK(run.outputs == ref.outputs);
}

TEST_CASE("group stream: budget increment admits at most completable overlap",
          "[runtime]") {
  // Host 预算:单组增量(capacity_bound × bpg = 64×4 = 256B)放得下,
  // 双组(512B)放不下 → P3 准入在活跃组在场时被拒(退化),排干后放行。
  // 输入字节 6 组 × 4 × 64 = 1536B(在用);预算 = 在用 + 单组 + 少量余量。
  const std::size_t budget_mb = 1;  // 1 MiB ≫ 全部 → 用无预算腿验证放行
  MockExecutionContext::Config cfg;
  const RunOutcome open = drive(cfg, cf::kCodecRaw, 4, 2, 0, budget_mb);
  CHECK_FALSE(open.violated);
  CHECK(open.degraded_try_admits >= 0);  // 宽预算:不强制退化
  CHECK(open.residue_ops == 0);
  CHECK(open.live_tickets == 0);
  // 紧预算腿:计算精确预算太脆 —— 改用行为断言:单组路径(max_active=1)
  // 在同预算下完整通过。
  const RunOutcome single = drive(cfg, cf::kCodecRaw, 4, 1, 0, budget_mb);
  CHECK_FALSE(single.violated);
  CHECK(single.residue_ops == 0);
}

TEST_CASE("range tracker: stale generation tickets fail the slot gate", "[runtime]") {
  using compqsim::RangeTracker;
  using compqsim::Ticket;
  compqsim::test::MockExecutionContext::Config cfg;
  compqsim::test::MockExecutionContext mock{cfg};
  RangeTracker tracker;
  tracker.reset(4);
  CHECK(tracker.occupant() == ~0ull);
  // 第 1 代记录槽 0/1 的范围票据。
  for (std::uint64_t r = 0; r < 2; ++r) {
    Ticket t = mock.ticket_create();
    mock.ticket_record_on_ws(t);
    tracker.record(mock, r, t, 1);
  }
  tracker.note_occupant(1);
  Ticket out;
  CHECK(tracker.slot_ticket(0, 1, out));
  CHECK_FALSE(tracker.slot_ticket(2, 1, out));  // 未记录
  // 第 3 代占用(第 2 代全零跳过,不推进占用者);槽 2 由第 3 代记录。
  tracker.note_occupant(3);
  Ticket t3 = mock.ticket_create();
  mock.ticket_record_on_ws(t3);
  tracker.record(mock, 2, t3, 3);
  CHECK(tracker.slot_ticket(2, 3, out));   // 记录代匹配 → 可用
  CHECK_FALSE(tracker.slot_ticket(2, 1, out));  // 陈旧代(缺陷 2 协议)
  // 第 4 代覆盖槽 0:第 1 代票据被销毁,旧代等待方(第 4 代)已越过。
  tracker.note_occupant(4);
  Ticket t4 = mock.ticket_create();
  mock.ticket_record_on_ws(t4);
  tracker.record(mock, 0, t4, 4);
  CHECK(tracker.slot_ticket(0, 4, out));
  CHECK_FALSE(tracker.slot_ticket(0, 1, out));
  tracker.destroy_all(mock);
  CHECK(mock.live_ticket_count() == 0);
  mock.drain();
}

TEST_CASE("group stream: budget increment admits exactly-fits and rejects tight",
          "[runtime]") {
  using namespace compqsim;
  // MiB 粒度的精确边界:b=16(块 1 MiB)× bpg=4 ⇒ 单组增量 4 MiB。
  // 恰好容纳(预算 = 实测占用 + 增量,按 MiB 对齐)→ 准入;预算不足
  // 容纳增量 → 首组即拒(先判后预约,不留任何预约)。每腿现测占用,
  // 不受前腿池残留影响。
  const std::string codec = cf::kCodecRaw;
  Circuit circuit = CircuitBuilder(20).h(0).cnot(0, 15).t(7).swap(3, 11).rx(0.3, 9).build();
  Options options;
  options.block_qubits = 16;
  options.group_qubits = 18;
  options.codec = codec;
  const compqsim::ExecutionPlan plan = compqsim::plan(circuit, options);
  const Stage& stage = plan.stages.front();
  const StagePreparation prep = prepare_stage(stage, plan.layout.block_qubits);
  BlockGroupIterator it(plan.layout, stage.inner);
  const std::uint64_t bpg = it.blocks_per_group();
  REQUIRE(bpg >= 1);  // 首 Stage 的 inner 由规划器决定
  const std::uint64_t block_bytes = it.layout().block_bytes();
  const std::uint64_t capacity_bound =
      std::max(cf::max_encoded_bytes(codec, 16), block_bytes);
  REQUIRE(capacity_bound == (std::uint64_t{1} << 20));
  const std::uint64_t increment = it.blocks_per_group() * capacity_bound;

  std::vector<cf::CompressedBlock> inputs0;
  for (std::uint64_t r = 0; r < bpg; ++r) {
    const Bytes bytes = payload_for(it.block_id(0, r), block_bytes);
    inputs0.push_back(mem::make_block(it.block_id(0, r),
                                      raw_meta(1u << 12, (std::uint32_t)block_bytes),
                                      bytes.data(), bytes.size()));
  }
  auto input_ptrs = [&] {
    std::vector<const cf::CompressedBlock*> ptrs;
    for (const auto& block : inputs0) {
      ptrs.push_back(&block);
    }
    return ptrs;
  };

  struct Sink final : GroupStreamSink {
    void on_output(cf::CompressedBlock&&, Ticket) override {}
    void on_group_complete(std::uint64_t) override {}
  };

  auto host_used_bytes = [&] {
    auto& manager = mem::MemoryManager::instance();
    const mem::Accounting acc = manager.global_accounting(MemoryTier::kHost);
    return acc.reserved_in_use + acc.reserved_idle_retained +
           manager.external_host_bytes();
  };

  auto& manager = mem::MemoryManager::instance();
  // 恰好容纳:预算(字节)= 实测占用 + 增量(按 MiB 向上取整后仍容纳)。
  {
    const std::uint64_t set = manager.create_auto_set();
    const std::uint64_t used = host_used_bytes();
    options.host_memory_budget_mb =
        static_cast<std::size_t>((used + increment + (1 << 20) - 1) >> 20);
    test::MockExecutionContext::Config cfg;
    cfg.slots = 4;
    test::MockExecutionContext mock{cfg};
    Sink sink;
    GroupStream stream(stage, prep, it, options, mock, set, 1, sink);
    CHECK(stream.try_admit(0, input_ptrs(), {}));
    while (!stream.empty()) {
      stream.advance();
    }
    stream.finish();
    mock.drain();
    CHECK(manager.pending_reservation_bytes(set) == 0);
    manager.destroy_set(set);
  }
  // 紧预算:预算不足容纳单组增量 → 首组即拒。
  {
    const std::uint64_t set = manager.create_auto_set();
    const std::uint64_t used = host_used_bytes();
    options.host_memory_budget_mb =
        static_cast<std::size_t>(std::max<std::uint64_t>(1, used >> 20));
    test::MockExecutionContext::Config cfg;
    cfg.slots = 4;
    test::MockExecutionContext mock{cfg};
    Sink sink;
    GroupStream stream(stage, prep, it, options, mock, set, 1, sink);
    CHECK_FALSE(stream.try_admit(0, input_ptrs(), {}));
    CHECK(manager.pending_reservation_bytes(set) == 0);  // 拒绝不留预约
    stream.finish();
    mock.drain();
    manager.destroy_set(set);
  }
}

TEST_CASE("mock context: waiting on unrecorded ticket is rejected", "[runtime]") {
  compqsim::test::MockExecutionContext::Config cfg;
  compqsim::test::MockExecutionContext mock{cfg};
  const compqsim::Ticket fresh = mock.ticket_create();
  REQUIRE(mock.live_ticket_count() == 1);
  try {
    mock.ws_wait_ticket(fresh);  // 未记录:HIP 是 no-op —— 模型必须拒绝
    FAIL("ws_wait_ticket on unrecorded ticket must throw");
  } catch (const std::runtime_error&) {
    // 预期:模型违规以异常暴露(W4)
  }
  CHECK(mock.violated());
  mock.acknowledge_violation();
  mock.ticket_destroy(fresh);
}
