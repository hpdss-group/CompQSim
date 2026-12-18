// Alias 统一认证与组预算快照契约测试(HIP-free)。
// 覆盖:整组接受/预算拒绝/非法提案零修改(首合法末非法)、
// 描述符预检顺序、reserve 快照下普通结算与重认证的合成、
// 跨组余额结转的双向区分(有第一组额度时接受、无额度时拒绝)。
#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <stdexcept>
#include <vector>

#include "compression/quality/alias_selection.hpp"
#include "compression/block_format.hpp"
#include "compression/quality/budget_ledger.hpp"
#include "memory/memory_manager.hpp"

namespace {

using compqsim::compression::AliasProposal;
using compqsim::compression::BlockQuality;
using compqsim::compression::CompressedBlock;
using compqsim::compression::OrbitAliasParams;
using compqsim::compression::WindowBudgetLedger;
using compqsim::compression::unified_window::Moments;
using compqsim::stage_fidelity::CertifiedStageLimits;

compqsim::compression::AliasApplyResult apply_alias(
    std::vector<CompressedBlock>& outputs, BlockQuality* slice,
    const std::vector<AliasProposal>& proposals, WindowBudgetLedger& ledger) {
  return compqsim::compression::apply_alias_proposals(outputs, slice, proposals, ledger);
}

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
    outputs[i].meta.representation = compqsim::compression::Representation::kQuantized;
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
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(false);
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = exact_quality();
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  proposal.saved_bytes = 50;
  const auto result = apply_alias(
      outputs, slice.data(), {proposal}, ledger);
  CHECK(result.accepted);
  CHECK(result.applied == 1);
  CHECK(result.aliases == 1);
  CHECK(result.zeroes == 0);
  CHECK(result.saved_bytes == 50);
  CHECK(outputs[1].meta.representation == compqsim::compression::Representation::kAlias);
  CHECK(outputs[1].meta.payload_len == 0);
  CHECK(ledger.balance() > 0.L);  // exact 聚合赚额度,且从 incoming=0 重认证
  CHECK(outputs[0].meta.representation == compqsim::compression::Representation::kQuantized);
}

TEST_CASE("alias apply: zero replacement installs the zero codec", "[alias-selection]") {
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(false);
  AliasProposal proposal;
  proposal.slot = 0;
  proposal.quality = exact_quality();
  proposal.replacement = compqsim::compression::ZeroParams{};
  proposal.saved_bytes = 90;
  const auto result = apply_alias(
      outputs, slice.data(), {proposal}, ledger);
  REQUIRE(result.accepted);
  CHECK(result.applied == 1);
  CHECK(result.aliases == 0);
  CHECK(result.zeroes == 1);
  CHECK(outputs[0].meta.representation == compqsim::compression::Representation::kZero);
  CHECK(outputs[0].meta.payload_len == 0);
}

TEST_CASE("alias apply: budget rejection keeps the ordinary encoding", "[alias-selection]") {
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(false);
  BlockQuality bad = exact_quality();
  bad.moments.e = 10.0;  // 聚合 earned << 0,incoming=0 下必拒
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = bad;
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  const auto result = apply_alias(
      outputs, slice.data(), {proposal}, ledger);
  CHECK(result.missed);
  CHECK(!result.accepted);
  CHECK(outputs[1].meta.representation == compqsim::compression::Representation::kQuantized);
  CHECK(outputs[1].meta.payload_len == 100);
  CHECK(ledger.balance() == 0.L);
  CHECK(slice[1].moments.e == 0.0);
}

TEST_CASE("alias apply: illegal proposals throw before any mutation", "[alias-selection]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  auto unchanged = [](const std::vector<CompressedBlock>& outputs,
                      const std::vector<BlockQuality>& slice, long double balance) {
    return outputs[0].meta.representation == compqsim::compression::Representation::kQuantized && outputs[0].meta.payload_len == 100 &&
           outputs[1].meta.representation == compqsim::compression::Representation::kQuantized && outputs[1].meta.payload_len == 100 &&
           slice[0].moments.e == 0.0 && slice[1].moments.e == 0.0 && balance == 0.L;
  };
  // 首项合法、末项自指:旧逐个替换实现会先装首项;此处至多一项不得落盘。
  {
    auto outputs = make_outputs(2);
    std::vector<BlockQuality> slice(2, exact_quality());
    ledger.begin_group(false);
    AliasProposal good;
    good.slot = 0;
    good.quality = exact_quality();
    good.replacement = OrbitAliasParams{1, 0, 0, 0};
    AliasProposal self;
    self.slot = 1;
    self.quality = exact_quality();
    self.replacement = OrbitAliasParams{1, 0, 0, 0};  // owner == 自身 id
    CHECK_THROWS_AS(apply_alias(outputs, slice.data(),
                                                                 {good, self}, ledger),
                    std::logic_error);
    CHECK(unchanged(outputs, slice, ledger.balance()));
    // 真实租约未被释放或改写(首项合法也必须原样可读)。
    CHECK(payload_intact(outputs[0]));
    CHECK(payload_intact(outputs[1]));
  }
  // 重复槽位与越界槽位在访问输出前拒绝。
  ledger.commit();
  ledger.begin_stage(test_limits(), true);  // 提交上一子块后开启新阶段
  {
    auto outputs = make_outputs(2);
    std::vector<BlockQuality> slice(2, exact_quality());
    ledger.begin_group(false);
    AliasProposal a;
    a.slot = 1;
    a.quality = exact_quality();
    a.replacement = OrbitAliasParams{0, 0, 0, 0};
    AliasProposal dup = a;
    CHECK_THROWS_AS(apply_alias(outputs, slice.data(),
                                                                 {a, dup}, ledger),
                    std::logic_error);
    AliasProposal oob = a;
    oob.slot = 5;
    CHECK_THROWS_AS(apply_alias(outputs, slice.data(), {oob},
                                                                 ledger),
                    std::logic_error);
    CHECK(unchanged(outputs, slice, ledger.balance()));
  }
}

TEST_CASE("alias apply: reserve settle then recertify discards settled earnings",
          "[alias-selection]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(true);
  REQUIRE(ledger.settle(moments_of(1.L, 1.L, 0.L)));
  const long double settled_balance = ledger.balance();
  REQUIRE(settled_balance > 0.L);
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = exact_quality();
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  const auto result = apply_alias(
      outputs, slice.data(), {proposal}, ledger);
  REQUIRE(result.accepted);
  const long double alias_balance = ledger.balance();
  // 从组初始余额(incoming=0)重认证:结果与未 settle 的同快照一致,
  // 普通结算的 earned 不被双重计入。提交上一组后再重置阶段开新组。
  ledger.commit();
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(true);
  auto outputs2 = make_outputs(2);
  std::vector<BlockQuality> slice2(2, exact_quality());
  REQUIRE(apply_alias(outputs2, slice2.data(), {proposal},
                                                       ledger)
              .accepted);
  CHECK(alias_balance == ledger.balance());
  CHECK(alias_balance != settled_balance);
}

TEST_CASE("group budget carry-over distinguishes earned credit from none",
          "[alias-selection]") {
  const auto candidate = moments_of(1.L, 1.L, 0.25L);  // earned 约 -0.15
  // 运行 A:第一组 exact 结算赚约 0.2 并提交,同一候选在第二组被接受。
  WindowBudgetLedger ledger_a;
  ledger_a.begin_stage(test_limits(), true);
  ledger_a.begin_group(false);
  REQUIRE(ledger_a.settle(moments_of(2.L, 2.L, 0.L)));
  REQUIRE(ledger_a.balance() > 0.15L);
  const long double first_balance = ledger_a.balance();
  ledger_a.commit();
  ledger_a.begin_group(false);
  CHECK(ledger_a.incoming() == first_balance);
  CHECK(ledger_a.accepts(candidate));
  CHECK(ledger_a.settle(candidate));
  // 运行 B:无第一组入账,同一候选逐字相同、零余额下被拒。
  WindowBudgetLedger ledger_b;
  ledger_b.begin_stage(test_limits(), true);
  ledger_b.begin_group(false);
  CHECK(ledger_b.incoming() == 0.L);
  CHECK_FALSE(ledger_b.accepts(candidate));
  CHECK_FALSE(ledger_b.settle(candidate));
  CHECK(ledger_b.balance() == 0.L);
}

TEST_CASE("alias apply and settle require an active group credit", "[alias-selection]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = exact_quality();
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  proposal.saved_bytes = 50;

  // 无活动组:结算/提交/安装全拒绝,状态不变(不存在可冒充的旧组引用)。
  CHECK_THROWS_AS(ledger.settle(moments_of(1.L, 1.L, 0.L)), std::logic_error);
  CHECK_THROWS_AS(ledger.commit(), std::logic_error);
  CHECK_THROWS_AS(apply_alias(outputs, slice.data(), {proposal}, ledger),
                  std::logic_error);
  CHECK(outputs[1].meta.representation == compqsim::compression::Representation::kQuantized);
  CHECK(outputs[1].meta.payload_len == 100);
  CHECK(ledger.balance() == 0.L);
  CHECK(slice[1].moments.e == 0.0);

  // 开组后 settle 再安装成功;已提交组不可再安装。
  ledger.begin_group(false);
  REQUIRE(ledger.settle(moments_of(1.L, 1.L, 0.L)));
  const auto result = apply_alias(outputs, slice.data(), {proposal}, ledger);
  REQUIRE(result.accepted);
  CHECK(outputs[1].meta.representation == compqsim::compression::Representation::kAlias);
  ledger.commit();
  auto outputs2 = make_outputs(2);
  std::vector<BlockQuality> slice2(2, exact_quality());
  CHECK_THROWS_AS(apply_alias(outputs2, slice2.data(), {proposal}, ledger),
                  std::logic_error);
  CHECK(outputs2[1].meta.representation == compqsim::compression::Representation::kQuantized);
}

TEST_CASE("group commit is single-use and bound to the active group", "[alias-selection]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(false);
  // 活动组未提交时再开组拒绝。
  CHECK_THROWS_AS(ledger.begin_group(false), std::logic_error);
  REQUIRE(ledger.settle(moments_of(1.L, 1.L, 0.L)));
  const long double settled_balance = ledger.balance();
  REQUIRE(settled_balance > 0.L);
  ledger.commit();
  CHECK(ledger.balance() == settled_balance);
  // 已提交:再 commit/settle 拒绝;开新组放行且 incoming 为已提交余额。
  CHECK_THROWS_AS(ledger.commit(), std::logic_error);
  CHECK_THROWS_AS(ledger.settle(moments_of(1.L, 1.L, 0.L)), std::logic_error);
  ledger.begin_group(false);
  CHECK(ledger.incoming() == settled_balance);
  // 新阶段重置后旧提交状态不泄漏:无活动组时 commit 仍拒绝。
  ledger.commit();
  ledger.begin_stage(test_limits(), true);
  CHECK_THROWS_AS(ledger.commit(), std::logic_error);
  CHECK(ledger.balance() == 0.L);
}

// 普通调用方不得触达裸余额安装:私有友元面在类型层不可调用。
template <typename L, typename = void>
struct HasAliasInstall : std::false_type {};
template <typename L>
struct HasAliasInstall<
    L, std::void_t<decltype(std::declval<L&>().install_alias_balance(
           std::declval<const compqsim::compression::unified_window::GuardedCreditUpdate&>()))>>
    : std::true_type {};
static_assert(!HasAliasInstall<WindowBudgetLedger>::value,
              "bare alias balance install must stay private to the whole-group replacement");

TEST_CASE("exact stage ledger is disabled and accepts zero coefficients",
          "[alias-selection][ledger]") {
  // kNativeExact 阶段的 offers 为 direction=slope=0:账本禁用时不得以
  // slope>direction 拒绝,一切写操作抛错,终检不返回有效 limits
  // (驱动以 exact 旁路终检)。有损模式下同系数必须被拒绝。
  WindowBudgetLedger ledger;
  CertifiedStageLimits exact_limits;
  exact_limits.direction = 0.L;
  exact_limits.slope = 0.L;
  ledger.begin_stage(exact_limits, false);
  CHECK_FALSE(ledger.enabled());
  CHECK_FALSE(ledger.certify_balance().has_value());
  CHECK_FALSE(ledger.has_active());
  CHECK_THROWS_AS(ledger.begin_group(false), std::logic_error);
  CHECK_THROWS_AS(ledger.settle(moments_of(1.L, 1.L, 0.L)), std::logic_error);
  CHECK_THROWS_AS(ledger.commit(), std::logic_error);
  WindowBudgetLedger lossy;
  CHECK_THROWS_AS(lossy.begin_stage(exact_limits, true), std::logic_error);
}

TEST_CASE("ledger final certification distinguishes active and committed groups",
          "[alias-selection][ledger]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  // 空分片阶段(从未开组)终检有效;全零组提交后仍有效。
  CHECK(ledger.certify_balance().has_value());
  ledger.begin_group(false);
  // 活动组未提交不可终检;组内再 begin_stage 拒绝且状态不变。
  CHECK_FALSE(ledger.certify_balance().has_value());
  const long double before = ledger.balance();
  CHECK_THROWS_AS(ledger.begin_stage(test_limits(), true), std::logic_error);
  REQUIRE(ledger.has_active());
  CHECK(ledger.balance() == before);
  ledger.commit();
  CHECK(ledger.certify_balance().has_value());
}

TEST_CASE("alias replacement is single-install per group", "[alias-selection][ledger]") {
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(false);
  auto outputs = make_outputs(2);
  std::vector<BlockQuality> slice(2, exact_quality());
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = exact_quality();
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  proposal.saved_bytes = 50;
  REQUIRE(apply_alias(outputs, slice.data(), {proposal}, ledger).accepted);
  const long double balance_after = ledger.balance();
  // 同组二次安装与安装后结算均拒绝,已安装状态零修改。
  CHECK_THROWS_AS(apply_alias(outputs, slice.data(), {proposal}, ledger),
                  std::logic_error);
  CHECK_THROWS_AS(ledger.settle(moments_of(1.L, 1.L, 0.L)), std::logic_error);
  CHECK(ledger.balance() == balance_after);
  CHECK(outputs[1].meta.representation == compqsim::compression::Representation::kAlias);
  CHECK(payload_intact(outputs[0]));
}

TEST_CASE("alias apply aggregates replaced baseline slice before install", "[alias-selection]") {
  using namespace compqsim::compression;
  auto outputs = make_outputs(3);
  std::vector<BlockQuality> slice(3, exact_quality());
  slice[1].moments.e = 0.25;  // 基线普通编码质量
  WindowBudgetLedger ledger;
  ledger.begin_stage(test_limits(), true);
  ledger.begin_group(false);
  AliasProposal proposal;
  proposal.slot = 1;
  proposal.quality = exact_quality();
  proposal.quality.moments.e = 0.05;  // 别名重建实测质量(优于基线)
  proposal.replacement = OrbitAliasParams{0, 0, 0, 0};
  proposal.saved_bytes = 10;
  const auto result = apply_alias(outputs, slice.data(), {proposal}, ledger);
  REQUIRE(result.accepted);
  CHECK(result.aliases == 1);
  // 切片只替换被提案槽,其余基线质量原样保留(聚合的写回面)。
  CHECK(slice[1].moments.e == 0.05);
  CHECK(slice[0].moments.e == 0.0);
  CHECK(slice[2].moments.e == 0.0);
  CHECK(outputs[1].meta.representation == compqsim::compression::Representation::kAlias);
  // 空提案不安装、不抛错。
  WindowBudgetLedger ledger2;
  ledger2.begin_stage(test_limits(), true);
  ledger2.begin_group(false);
  const auto empty = apply_alias(outputs, slice.data(), {}, ledger2);
  CHECK_FALSE(empty.accepted);
  CHECK_FALSE(empty.missed);
  // 非法描述符在修改前抛错(越界/乱序),与安装入口同口径。
  WindowBudgetLedger ledger3;
  ledger3.begin_stage(test_limits(), true);
  ledger3.begin_group(false);
  AliasProposal bad = proposal;
  bad.slot = 3;
  CHECK_THROWS_AS(apply_alias(outputs, slice.data(), {bad}, ledger3), std::logic_error);
  AliasProposal first = proposal;
  first.slot = 0;
  CHECK_THROWS_AS(apply_alias(outputs, slice.data(), {proposal, first}, ledger3),
                  std::logic_error);
  CHECK(payload_intact(outputs[0]));
}
