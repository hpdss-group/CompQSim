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
#include "state/compressed_state.hpp"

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
  bool ready = true;
  int retired = 0;
  int screened = -1;
  void prefetch_screen() override {
    CHECK(screened == -1);
    screened = static_cast<int>(bank);
  }
  void prepare_group_encode_batch_for_ids(std::uint64_t, std::uint64_t, const compqsim::BlockId*,
                                          void (*submit)(void*), void* user) override {
    if (ready && submit) {
      submit(user);
      CHECK(retired == 1);
    }
  }
  bool successor_ready() const override { return ready; }
  std::vector<std::pair<int, int>> audit_pairs;  // (begin_bank, end_bank)

  void select_group_workspace(unsigned b) override { bank = b; }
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
    result.meta.codec = compqsim::compression::kCodecRaw;
    result.meta.payload_len = 8192;
    return result;
  }
  void persist(const EncodedResult&, std::byte*, std::uint64_t) override {}
  void persist_to_device(const EncodedResult&, void*, std::uint64_t) override {}
  void persist_async(const EncodedResult&, std::byte*, std::uint64_t) override {}
  bool poll_persists() override { return poll_waits-- > 0; }
  void read_workspace(std::byte*, std::uint64_t) override {}
  void synchronize() override {}
  void begin_compression_stage(const compqsim::CompressionStageConfig&) override {}
  void write_zero_quality(std::uint64_t, std::size_t) override {}
  std::vector<compqsim::compression::BlockQuality> take_trial_quality() override { return {}; }
  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }
};

std::vector<std::pair<int, int>> run_scenario(int waits, bool ready) {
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
  fake.ready = ready;
  compqsim::GroupOperation a(prep, it, 0, options, fake, {&x}, false,
                             1.0f, 0);
  a.start_gates();
  compqsim::GroupOperation b(prep, it, 1, options, fake, {&y}, false,
                             1.0f, 1);
  while (!a.advance(&b, [&] { ++fake.retired; })) {
    CHECK(fake.screened == -1);
  }
  CHECK(fake.retired == 1);
  CHECK(fake.screened == (ready ? 1 : -1));
  CHECK(fake.bank == 0);
  (void)a.take_outputs();
  CHECK(b.gates_prelaunched() == ready);
  while (!b.advance()) {
  }
  (void)b.take_outputs();
  return fake.audit_pairs;
}

}  // namespace

TEST_CASE("GroupOperation audit pairing under delayed async writeback",
          "[group-operation]") {
  for (bool ready : {false, true}) for (int waits : {0, 1, 3}) {
    INFO("pending polls = " << waits);
    const auto pairs = run_scenario(waits, ready);
    // 每组审计恰 begin/end 各一次且 bank 自洽;旧实现在 waits>=1 时
    // 第二组被记为 (1,0)(门前 Bank 1、门后误读 Bank 0)。
    CHECK(pairs.size() == 2);
    if (pairs.size() == 2) {
      CHECK(pairs[0] == std::make_pair(0, 0));
      CHECK(pairs[1] == std::make_pair(1, 1));
    }
  }
}

TEST_CASE("Remote alias reload checks the same layout as a local owner",
          "[group-operation][state][orbit]") {
  using namespace compqsim;
  struct Remote final : FakeContext {
    CompressedBlock owner;
    int applications = 0;
    const CompressedBlock* remote_alias_owner(BlockId) const override { return &owner; }
    void apply_orbit_alias(std::uint64_t, const compression::OrbitAliasParams&) override {
      ++applications;
    }
  } device;
  const StateLayout layout(34, 16);
  CompressedState state(layout, 0, 2);
  device.owner.id = 1;
  device.owner.meta.amplitude_count = layout.block_amplitudes();
  device.owner.meta.codec = compression::kCodecZero;
  device.owner.meta.params = compression::ZeroParams{};
  CompressedBlock alias;
  alias.id = 2;
  alias.meta.amplitude_count = layout.block_amplitudes();
  alias.meta.codec = compression::kCodecOrbitAlias;
  alias.meta.params = compression::OrbitAliasParams{1, std::uint64_t{1} << 33, 3, 0};
  const auto reload = [&] { return submit_group_reload(device, {&alias}, &state); };
  CHECK(reload() == std::vector<BlockId>{alias.id});
  auto& p = std::get<compression::OrbitAliasParams>(alias.meta.params);
  p.parity <<= 1;
  CHECK_THROWS_AS(reload(), std::invalid_argument);
  p.parity = 0;
  p.owner = 3;
  CHECK_THROWS_AS(reload(), std::invalid_argument);
  p.owner = device.owner.id = layout.num_blocks();
  CHECK_THROWS_AS(reload(), std::invalid_argument);
  p.owner = device.owner.id = 1;
  alias.meta.amplitude_count = device.owner.meta.amplitude_count = 1024;
  CHECK_THROWS_AS(reload(), std::invalid_argument);
  CHECK(device.applications == 1);
}
