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
#include "runtime/reload_group.hpp"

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
  while (!a.advance([&]() -> compqsim::GroupOperation* { return &b; })) {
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

TEST_CASE("Mixed alias reload transforms only the decoded prefix", "[group-operation][alias]") {
  using compqsim::BlockId;
  using compqsim::compression::OrbitAliasParams;
  using compqsim::compression::Representation;
  struct Context : FakeContext {
    CompressedBlock owner;
    std::vector<std::size_t> offers;
    std::vector<BlockId> decoded;
    std::vector<std::pair<std::uint64_t, unsigned>> phases;
    std::size_t orbit_alias_batch_width() const override { return 5; }
    const CompressedBlock* remote_alias_owner(BlockId id) const override {
      return id == owner.id ? &owner : nullptr;
    }
    std::size_t reload_group_native(std::uint64_t rank, const CompressedBlock* const* blocks,
                                    std::size_t n) override {
      CHECK(rank == decoded.size());
      offers.push_back(n);
      const auto used = n > 2 ? 2u : n;
      for (std::size_t i = 0; i < used; ++i) decoded.push_back(blocks[i]->id);
      return used;
    }
    void apply_orbit_alias(std::uint64_t rank, const OrbitAliasParams& params) override {
      CHECK(rank < decoded.size());
      phases.emplace_back(rank, params.phase);
      if (params.phase == 0) {
        CHECK(params.local_xor == 0);
        CHECK(params.parity == 0);
      }
    }
  } ctx;
  ctx.owner.id = 7;
  ctx.owner.meta.representation = Representation::kQuantized;
  CompressedBlock a, b, c, d, e;
  for (auto* block : {&ctx.owner, &a, &b, &c, &d, &e}) block->meta.amplitude_count = 16;
  a.id = 0; b.id = 1; c.id = 2; d.id = 3; e.id = 4;
  a.meta.representation = c.meta.representation = Representation::kAlias;
  a.meta.params = OrbitAliasParams{7, 1, 3, 1};
  c.meta.params = OrbitAliasParams{7, 2, 4, 3};
  b.meta.representation = d.meta.representation = Representation::kQuantized;
  e.meta.representation = Representation::kReal;
  const auto ids = compqsim::submit_group_reload(ctx, {&a, &b, &c, &d, &e}, nullptr);
  CHECK(ids == std::vector<BlockId>{0, 1, 2, 3, 4});
  CHECK(ctx.offers == std::vector<std::size_t>{4, 2, 1});
  CHECK(ctx.decoded == std::vector<BlockId>{7, 1, 7, 3, 4});
  using Turns = std::vector<std::pair<std::uint64_t, unsigned>>;
  CHECK(ctx.phases == Turns{{0, 1}, {1, 0}, {2, 3}, {3, 0}});

  Context ordinary;
  ordinary.owner.meta.amplitude_count = ctx.owner.meta.amplitude_count;
  ordinary.owner.id = ctx.owner.id;
  ordinary.owner.meta.representation = ctx.owner.meta.representation;
  compqsim::submit_group_reload(ordinary, {&b, &a, &d, &c}, nullptr);
  CHECK(ordinary.offers == std::vector<std::size_t>{4, 2});
  CHECK(ordinary.decoded == std::vector<BlockId>{1, 7, 3, 7});
  CHECK(ordinary.phases == Turns{{1, 1}, {3, 3}});

  // The first accepted prefix ends immediately before the alias.
  Context deferred;
  deferred.owner.meta.amplitude_count = ctx.owner.meta.amplitude_count;
  deferred.owner.id = ctx.owner.id;
  deferred.owner.meta.representation = ctx.owner.meta.representation;
  compqsim::submit_group_reload(deferred, {&b, &d, &a, &b}, nullptr);
  CHECK(deferred.offers == std::vector<std::size_t>{4, 2});
  CHECK(deferred.decoded == std::vector<BlockId>{1, 3, 7, 1});
  CHECK(deferred.phases == Turns{{2, 1}, {3, 0}});

  // A cached owner in a mixed batch still has to match the logical block.
  ctx.owner.meta.amplitude_count = 8;
  CHECK_THROWS_AS(compqsim::submit_group_reload(ctx, {&b, &a}, nullptr), std::invalid_argument);
}
