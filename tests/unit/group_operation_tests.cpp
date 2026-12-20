// GroupOperation 异步写回故障注入(源自独立实验 host.cpp):
// 首组编码批启动后继组门后,重复轮询首组不得再次结束审计。
// 故障签名(旧实现):第二组门前在 Bank 1,门后误读 Bank 0。
#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/gate_group.hpp"
#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/group_operation.hpp"

namespace {

using compqsim::BlockGroupIterator;
using CompressedBlock = compqsim::compression::CompressedBlock;
using compqsim::EncodedResult;
using compqsim::ExecutionContext;
using compqsim::Options;
using compqsim::RunStats;
using compqsim::Stage;
using compqsim::StateLayout;

struct FakeContext : ExecutionContext {
  RunStats stats_{};
  unsigned bank = 0;
  int pending = -1;
  int poll_waits = 0;
  int begin_groups = 0, end_groups = 0, cancel_groups = 0, synchronize_calls = 0;
  bool fail_end = false;
  bool fail_begin = false;
  std::vector<std::pair<int, int>> audit_pairs;  // (begin_bank, end_bank)

  void select_group_workspace(unsigned b) override { bank = b; }
  void begin_group(std::uint64_t) override {
    ++begin_groups;
    if (fail_begin) throw std::runtime_error("injected begin_group failure");
  }
  void end_group() override {
    ++end_groups;
    if (fail_end) throw std::logic_error("injected end_group validation failure");
  }
  void cancel_group() noexcept override { ++cancel_groups; }
  void audit_begin_gate_group() override {
    if (pending < 0) pending = static_cast<int>(bank);
  }
  void audit_end_gate_group() override {
    if (pending >= 0) {
      audit_pairs.emplace_back(pending, static_cast<int>(bank));
      pending = -1;
    }
  }
  std::uint64_t workspace_amplitudes() const override { return 1024; }
  void upload_block(std::uint64_t, const compqsim::compression::BlockMeta&, const std::byte*,
                    std::uint64_t) override {}
  void upload_block_device(std::uint64_t, const compqsim::compression::BlockMeta&, const void*,
                           std::uint64_t) override {}
  void decode_block(std::uint64_t, const compqsim::compression::BlockMeta&) override {}
  void apply_gates_ws(const compqsim::PreparedGate*, std::size_t, std::uint32_t) override {}
  void set_valid_range(std::uint64_t) override {}
  void scale_working_set(std::complex<double>) override {}
  EncodedResult encode_block(std::uint64_t, std::uint32_t) override {
    EncodedResult result;
    result.meta.representation = compqsim::compression::Representation::kRaw;
    result.meta.payload_len = 8192;
    return result;
  }
  void persist(const EncodedResult&, std::byte*, std::uint64_t) override {}
  void persist_to_device(const EncodedResult&, void*, std::uint64_t) override {}
  void persist_async(const EncodedResult&, std::byte*, std::uint64_t) override {}
  bool poll_persists() override { return poll_waits-- > 0; }
  void read_workspace(std::byte*, std::uint64_t) override {}
  void synchronize() override { ++synchronize_calls; }
  void begin_compression_stage(const compqsim::CompressionStageConfig&) override {}
  void write_zero_quality(std::uint64_t, std::size_t) override {}
  std::vector<compqsim::compression::BlockQuality> take_trial_quality() override { return {}; }
  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }
};

std::vector<std::pair<int, int>> run_scenario(int waits) {
  const StateLayout layout(11, 10);  // bpg=1、groups=2
  const BlockGroupIterator it(layout, {});
  const Options options;
  const Stage stage;
  const compqsim::PreparedGateGroup prep(stage, 10);
  CompressedBlock x, y;
  x.id = 0;
  y.id = 1;
  // submit_group_reload 经 block_payload_read 读取输入载荷:须给真实句柄。
  auto& manager = compqsim::memory::MemoryManager::instance();
  x.payload = manager.allocate_payload(8);
  x.meta.payload_len = 8;
  y.payload = manager.allocate_payload(8);
  y.meta.payload_len = 8;
  FakeContext fake;
  fake.poll_waits = waits;
  compqsim::GroupOperation a(prep, it, 0, options, fake, {&x}, false,
                             1.0f, 0);
  a.start_gates();
  compqsim::GroupOperation b(prep, it, 1, options, fake, {&y}, false,
                             1.0f, 1);
  while (!a.advance(&b)) {
  }
  (void)a.take_outputs();
  while (!b.advance()) {
  }
  (void)b.take_outputs();
  return fake.audit_pairs;
}

}  // namespace

TEST_CASE("GroupOperation audit pairing under delayed async writeback",
          "[group-operation]") {
  for (int waits : {0, 1, 3}) {
    INFO("pending polls = " << waits);
    const auto pairs = run_scenario(waits);
    // 每组审计恰 begin/end 各一次且 bank 自洽;旧实现在 waits>=1 时
    // 第二组被记为 (1,0)(门前 Bank 1、门后误读 Bank 0)。
    CHECK(pairs.size() == 2);
    if (pairs.size() == 2) {
      CHECK(pairs[0] == std::make_pair(0, 0));
      CHECK(pairs[1] == std::make_pair(1, 1));
    }
  }
}

TEST_CASE("GroupOperation commits exactly once and cancels on failed end_group",
          "[group-operation]") {
  const StateLayout layout(11, 10);  // bpg=1, two groups
  const BlockGroupIterator it(layout, {});
  const Options options;
  const Stage stage;
  const compqsim::PreparedGateGroup prep(stage, 10);
  CompressedBlock x;
  x.id = 0;
  auto& manager = compqsim::memory::MemoryManager::instance();
  x.payload = manager.allocate_payload(8);
  x.meta.payload_len = 8;

  FakeContext fake;
  compqsim::GroupOperation op(prep, it, 0, options, fake, {&x}, false, 1.0f, 0);
  while (!op.advance()) {
  }
  op.end_group();
  op.end_group();  // idempotent: committed once
  CHECK(fake.begin_groups == 1);
  CHECK(fake.end_groups == 1);
  CHECK(fake.cancel_groups == 0);
  (void)op.take_outputs();

  // Failed end_group validation leaves cancellation to destruction and never
  // reports a successful commit.
  FakeContext failing;
  failing.fail_end = true;
  {
    compqsim::GroupOperation bad(prep, it, 0, options, failing, {&x}, false, 1.0f, 0);
    while (!bad.advance()) {
    }
    CHECK_THROWS_AS(bad.end_group(), std::logic_error);
    CHECK(failing.end_groups == 1);
    CHECK(failing.cancel_groups == 0);
  }
  CHECK(failing.cancel_groups == 1);
  CHECK(failing.end_groups == 1);
  CHECK(failing.synchronize_calls == 1);  // normal completion sync; no extra drain
}

#if !COMPQSIM_CONTRACT_CHECKS
TEST_CASE("GroupOperation leaves begin_group rollback to the execution context",
          "[group-operation]") {
  const StateLayout layout(11, 10);
  const BlockGroupIterator it(layout, {});
  const Options options;
  const Stage stage;
  const compqsim::PreparedGateGroup prep(stage, 10);
  CompressedBlock x;
  x.id = 0;
  auto& manager = compqsim::memory::MemoryManager::instance();
  x.payload = manager.allocate_payload(8);
  x.meta.payload_len = 8;

  FakeContext fake;
  fake.fail_begin = true;
  {
    compqsim::GroupOperation op(prep, it, 0, options, fake, {&x}, false, 1.0f, 0);
    CHECK_THROWS_AS(op.advance(), std::runtime_error);
    CHECK(fake.begin_groups == 1);
    // begin_group owns failure rollback; GroupOperation did not establish a
    // binding and must neither commit nor cancel on the failed call.
    CHECK(fake.cancel_groups == 0);
    CHECK(fake.end_groups == 0);
  }
  CHECK(fake.cancel_groups == 0);
  CHECK(fake.synchronize_calls >= 1);  // Release drains before unwinding
}
#endif
