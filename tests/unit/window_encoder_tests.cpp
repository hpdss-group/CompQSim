// 窗口选择器契约(HIP-free):整窗证明剪枝(禁止逐块同一余额判断)、
// 固定阶梯(混合→普通→Raw)、已准备包精确报价比较与确定性。
#include <catch2/catch_test_macros.hpp>

#include <vector>

#include "compression/quality/budget_ledger.hpp"
#include "compression/quality/window_encoder.hpp"

namespace {
using namespace compqsim::compression;

WindowBudgetLedger make_ledger() {
  compqsim::stage_fidelity::CertifiedStageLimits limits;
  limits.direction = 0.1L;
  limits.slope = 0.2L;
  limits.lo = 1.L;
  limits.hi = 1.L;
  WindowBudgetLedger ledger;
  ledger.begin_stage(limits, true);
  ledger.begin_group(false);
  return ledger;
}

CandidateFact fact(CandidateKind kind, std::uint64_t exact_bytes, long double n,
                   long double error) {
  CandidateFact out;
  out.kind = kind;
  out.predicted.upper_bound_bytes = exact_bytes;
  out.exact = ExactQuote{exact_bytes};
  unified_window::Moments preview;
  preview.n = n;
  preview.q = n;
  preview.error = error;
  out.preview = preview;
  return out;
}
}  // namespace

TEST_CASE("selector picks cheaper exact structure slot and generic elsewhere",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(CandidateKind::kQuantized, 100, 1.L, 0.L);
  slots[0].structure = fact(CandidateKind::kStructural, 50, 1.L, 0.L);
  slots[1].generic = fact(CandidateKind::kQuantized, 100, 1.L, 0.L);
  slots[1].structure = fact(CandidateKind::kStructural, 150, 1.L, 0.L);
  const auto selection = select_window_candidates(slots, ledger);
  REQUIRE(selection.certified);
  CHECK(selection.ladder_rung == 0);
  REQUIRE(selection.chosen.size() == 2);
  CHECK(selection.chosen[0] == CandidateKind::kStructural);
  CHECK(selection.chosen[1] == CandidateKind::kQuantized);
  REQUIRE(selection.preview_aggregate.has_value());
  CHECK(selection.preview_aggregate->n == 2.L);
  // 选择只读账本:余额不变。
  CHECK(ledger.balance() == 0.L);
}

TEST_CASE("selector pruning requires whole-window optimistic proof", "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(CandidateKind::kQuantized, 100, 1.L, 0.L);
  slots[0].structure = fact(CandidateKind::kStructural, 10, 1.L, 100.0L);
  slots[1].generic = fact(CandidateKind::kQuantized, 100, 1.L, 0.L);
  // 固定槽 0 为该结构候选、槽 1 取最有利组合,整窗仍不可接受 ⇒ 可剪枝。
  CHECK(candidate_is_prunable(slots, 0, *slots[0].structure, ledger));
  // 无预览矩不可证明 ⇒ 保留。
  CandidateFact no_preview = fact(CandidateKind::kStructural, 10, 1.L, 0.L);
  no_preview.preview.reset();
  CHECK_FALSE(candidate_is_prunable(slots, 0, no_preview, ledger));
  // 精确小误差候选不可剪枝(乐观组合可通过)。
  const CandidateFact good = fact(CandidateKind::kStructural, 10, 1.L, 0.0L);
  CHECK_FALSE(candidate_is_prunable(slots, 0, good, ledger));
}

TEST_CASE("selector ladder falls back to raw when no preview combination certifies",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(1);
  slots[0].generic = fact(CandidateKind::kQuantized, 100, 1.L, 100.0L);
  slots[0].structure = fact(CandidateKind::kStructural, 10, 1.L, 100.0L);
  const auto selection = select_window_candidates(slots, ledger);
  REQUIRE(selection.certified);
  CHECK(selection.ladder_rung == 2);
  REQUIRE(selection.chosen.size() == 1);
  CHECK(selection.chosen[0] == CandidateKind::kRaw);
}

TEST_CASE("selector is deterministic for fixed slots and costs", "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(3);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    slots[i].generic = fact(CandidateKind::kQuantized, 100 + i, 1.L, 0.01L);
    slots[i].structure = fact(CandidateKind::kReal, 90 + i, 1.L, 0.01L);
  }
  const auto first = select_window_candidates(slots, ledger);
  const auto second = select_window_candidates(slots, ledger);
  CHECK(first.chosen == second.chosen);
  CHECK(first.ladder_rung == second.ladder_rung);
  for (const auto kind : first.chosen) CHECK(kind == CandidateKind::kReal);
}
