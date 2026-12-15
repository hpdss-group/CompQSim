// Alias 统一认证与组预算快照契约测试(HIP-free)。
// 覆盖:整组接受/预算拒绝/非法提案零修改(首合法末非法)、
// 描述符预检顺序、reserve 快照下普通结算与重认证的合成、
// 跨组余额结转的双向区分(有第一组额度时接受、无额度时拒绝)。
#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <stdexcept>
#include <vector>

#include "compression/alias_selection.hpp"
#include "compression/block_format.hpp"
#include "compression/window_budget_ledger.hpp"
#include "memory/memory_manager.hpp"

namespace {

using compqsim::compression::AliasProposal;
using compqsim::compression::BlockQuality;
using compqsim::compression::CompressedBlock;
using compqsim::compression::OrbitAliasParams;
using compqsim::compression::WindowBudgetLedger;
using compqsim::compression::unified_window::Moments;
using compqsim::stage_fidelity::CertifiedStageLimits;

CertifiedStageLimits test_limits() {
  CertifiedStageLimits limits;
  limits.direction = 0.1L;
  limits.slope = 0.2L;
  limits.lo = 1.L;
  limits.hi = 1.L;
  return limits;
}

BlockQuality exact_quality() {
  BlockQuality quality;
  quality.moments.n = 1.0;
  quality.moments.o = 1.0;
  quality.moments.e = 0.0;
  return quality;
}

std::vector<CompressedBlock> make_outputs(std::size_t count) {
  std::vector<CompressedBlock> outputs(count);
  auto& manager = compqsim::memory::MemoryManager::instance();
  for (std::size_t i = 0; i < count; ++i) {
    outputs[i].id = static_cast<compqsim::BlockId>(i);
    outputs[i].meta.codec = "native";
    outputs[i].meta.amplitude_count = 1024;
    outputs[i].meta.payload_len = 100;
    // 真实载荷租约(填充哨兵字节):非法提案路径须证明首项载荷仍可读不变。
    outputs[i].payload = manager.allocate_payload(100);
    std::memset(manager.host_write(outputs[i].payload, 100), 0xAB, 100);
  }
  return outputs;
}

bool payload_intact(const CompressedBlock& block) {
  auto& manager = compqsim::memory::MemoryManager::instance();
  const auto* data = manager.host_read(block.payload, 100);
  for (int i = 0; i < 100; ++i)
    if (data[i] != std::byte{0xAB}) return false;
  return true;
}

Moments moments_of(long double n, long double q, long double error) {
  Moments moments;
  moments.n = n;
  moments.q = q;
  moments.error = error;
  return moments;
}

}  // namespace

TEST_CASE("alias apply: whole-group accept installs and recertifies from incoming",
          "[alias-selection]") {
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true, test_limits().bound);
  auto credit = ledger.begin_group(false);
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = exact_quality();
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  proposal.saved_bytes = 50;
  const auto result = compqsim::compression::apply_alias_proposals(
      outputs, slice.data(), {proposal}, test_limits(), ledger.gain_cap(), credit);
  CHECK(result.accepted);
  CHECK(result.applied == 1);
  CHECK(result.saved_bytes == 50);
  CHECK(outputs[1].meta.codec == compqsim::compression::kCodecOrbitAlias);
  CHECK(outputs[1].meta.payload_len == 0);
  CHECK(credit.balance > 0.L);  // exact 聚合赚额度,且从 incoming=0 重认证
  CHECK(outputs[0].meta.codec == "native");
}

TEST_CASE("alias apply: zero replacement installs the zero codec", "[alias-selection]") {
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true, test_limits().bound);
  auto credit = ledger.begin_group(false);
  AliasProposal proposal;
  proposal.slot = 0;
  proposal.quality = exact_quality();
  proposal.replacement = compqsim::compression::ZeroParams{};
  proposal.saved_bytes = 90;
  const auto result = compqsim::compression::apply_alias_proposals(
      outputs, slice.data(), {proposal}, test_limits(), ledger.gain_cap(), credit);
  REQUIRE(result.accepted);
  CHECK(outputs[0].meta.codec == compqsim::compression::kCodecZero);
  CHECK(outputs[0].meta.payload_len == 0);
}

TEST_CASE("alias apply: budget rejection keeps the ordinary encoding", "[alias-selection]") {
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true, test_limits().bound);
  auto credit = ledger.begin_group(false);
  BlockQuality bad = exact_quality();
  bad.moments.e = 10.0;  // 聚合 earned << 0,incoming=0 下必拒
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = bad;
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  const auto result = compqsim::compression::apply_alias_proposals(
      outputs, slice.data(), {proposal}, test_limits(), ledger.gain_cap(), credit);
  CHECK(result.missed);
  CHECK(!result.accepted);
  CHECK(outputs[1].meta.codec == "native");
  CHECK(outputs[1].meta.payload_len == 100);
  CHECK(credit.balance == 0.L);
  CHECK(slice[1].moments.e == 0.0);
}

TEST_CASE("alias apply: illegal proposals throw before any mutation", "[alias-selection]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true, test_limits().bound);
  auto unchanged = [](const std::vector<CompressedBlock>& outputs,
                      const std::vector<BlockQuality>& slice, long double balance) {
    return outputs[0].meta.codec == "native" && outputs[0].meta.payload_len == 100 &&
           outputs[1].meta.codec == "native" && outputs[1].meta.payload_len == 100 &&
           slice[0].moments.e == 0.0 && slice[1].moments.e == 0.0 && balance == 0.L;
  };
  // 首项合法、末项自指:旧逐个替换实现会先装首项;此处至多一项不得落盘。
  {
    auto outputs = make_outputs(2);
    std::vector<BlockQuality> slice(2, exact_quality());
    auto credit = ledger.begin_group(false);
    AliasProposal good;
    good.slot = 0;
    good.quality = exact_quality();
    good.replacement = OrbitAliasParams{1, 0, 0, 0};
    AliasProposal self;
    self.slot = 1;
    self.quality = exact_quality();
    self.replacement = OrbitAliasParams{1, 0, 0, 0};  // owner == 自身 id
    CHECK_THROWS_AS(compqsim::compression::apply_alias_proposals(outputs, slice.data(),
                                                                 {good, self}, test_limits(),
                                                                 ledger.gain_cap(), credit),
                    std::logic_error);
    CHECK(unchanged(outputs, slice, credit.balance));
    // 真实租约未被释放或改写(首项合法也必须原样可读)。
    CHECK(payload_intact(outputs[0]));
    CHECK(payload_intact(outputs[1]));
  }
  // 重复槽位与越界槽位在访问输出前拒绝。
  {
    auto outputs = make_outputs(2);
    std::vector<BlockQuality> slice(2, exact_quality());
    auto credit = ledger.begin_group(false);
    AliasProposal a;
    a.slot = 1;
    a.quality = exact_quality();
    a.replacement = OrbitAliasParams{0, 0, 0, 0};
    AliasProposal dup = a;
    CHECK_THROWS_AS(compqsim::compression::apply_alias_proposals(outputs, slice.data(),
                                                                 {a, dup}, test_limits(),
                                                                 ledger.gain_cap(), credit),
                    std::logic_error);
    AliasProposal oob = a;
    oob.slot = 5;
    CHECK_THROWS_AS(compqsim::compression::apply_alias_proposals(outputs, slice.data(), {oob},
                                                                 test_limits(),
                                                                 ledger.gain_cap(), credit),
                    std::logic_error);
    CHECK(unchanged(outputs, slice, credit.balance));
  }
}

TEST_CASE("alias apply: reserve settle then recertify discards settled earnings",
          "[alias-selection]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true, test_limits().bound);
  auto credit = ledger.begin_group(true);
  REQUIRE(ledger.settle(credit, moments_of(1.L, 1.L, 0.L)));
  const long double settled_balance = credit.balance;
  REQUIRE(settled_balance > 0.L);
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = exact_quality();
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  const auto result = compqsim::compression::apply_alias_proposals(
      outputs, slice.data(), {proposal}, test_limits(), ledger.gain_cap(), credit);
  REQUIRE(result.accepted);
  // 从组初始余额(incoming=0)重认证:结果与未 settle 的同快照一致,
  // 普通结算的 earned 不被双重计入。
  auto fresh = ledger.begin_group(true);
  auto outputs2 = make_outputs(2);
  std::vector<BlockQuality> slice2(2, exact_quality());
  REQUIRE(compqsim::compression::apply_alias_proposals(outputs2, slice2.data(), {proposal},
                                                       test_limits(), ledger.gain_cap(), fresh)
              .accepted);
  CHECK(credit.balance == fresh.balance);
  CHECK(credit.balance != settled_balance);
}

TEST_CASE("group budget carry-over distinguishes earned credit from none",
          "[alias-selection]") {
  const auto candidate = moments_of(1.L, 1.L, 0.25L);  // earned 约 -0.15
  // 运行 A:第一组 exact 结算赚约 0.2 并提交,同一候选在第二组被接受。
  WindowBudgetLedger ledger_a;
  ledger_a.begin_stage(test_limits(), true, test_limits().bound);
  auto first = ledger_a.begin_group(false);
  REQUIRE(ledger_a.settle(first, moments_of(2.L, 2.L, 0.L)));
  REQUIRE(first.balance > 0.15L);
  ledger_a.commit(first);
  auto second_a = ledger_a.begin_group(false);
  CHECK(second_a.incoming == first.balance);
  CHECK(ledger_a.accepts(second_a, candidate));
  CHECK(ledger_a.settle(second_a, candidate));
  // 运行 B:无第一组入账,同一候选逐字相同、零余额下被拒。
  WindowBudgetLedger ledger_b;
  ledger_b.begin_stage(test_limits(), true, test_limits().bound);
  auto second_b = ledger_b.begin_group(false);
  CHECK(second_b.incoming == 0.L);
  CHECK_FALSE(ledger_b.accepts(second_b, candidate));
  CHECK_FALSE(ledger_b.settle(second_b, candidate));
  CHECK(second_b.balance == 0.L);
}
