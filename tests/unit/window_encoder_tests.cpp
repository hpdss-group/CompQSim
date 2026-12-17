// 窗口选择器契约(HIP-free):来源/表示分离、Generic 可证明下界的直接胜出、
// 精确比价(相等优先 Generic)、整窗证明剪枝(禁止逐块同一余额判断)、
// 缺包标记 need_generic(绝不伪造 Raw)、固定阶梯(首选→剪枝→全Generic→Raw)。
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

CandidateFact fact(SlotSource source, Representation representation,
                   std::uint64_t exact_bytes, long double n, long double error,
                   bool prepared = true, bool with_preview = true) {
  CandidateFact out;
  out.source = source;
  out.representation = representation;
  out.predicted.upper_bound_bytes = exact_bytes;
  if (prepared) out.exact = ExactQuote{exact_bytes};
  if (with_preview) {
    unified_window::Moments preview;
    preview.n = n;
    preview.q = n;
    preview.error = error;
    out.preview = preview;
  }
  return out;
}

constexpr std::uint32_t kB12 = 1u << 12;
constexpr std::uint32_t kB16 = 1u << 16;
}  // namespace

TEST_CASE("generic lower bound matches native packet geometry", "[window-encoder]") {
  // b=12: 2 chunks/stream -> 20 envelope + 8 params + (16 header + 2*(2+1)) = 50.
  CHECK(quantized_generic_lower_bound_bytes(kB12) == std::optional<std::uint64_t>{50});
  // b=16: 32 chunks -> 28 + 16 + 32*3 = 140.
  CHECK(quantized_generic_lower_bound_bytes(kB16) == std::optional<std::uint64_t>{140});
  // b=17: two streams + 4 + 2*8 directory -> 28 + 20 + 2*112 = 272.
  CHECK(quantized_generic_lower_bound_bytes(1u << 17) ==
        std::optional<std::uint64_t>{272});
  // Unknown geometries stay unknown (callers must compare real packets).
  CHECK_FALSE(quantized_generic_lower_bound_bytes(0).has_value());
  CHECK_FALSE(quantized_generic_lower_bound_bytes(1000).has_value());
  CHECK_FALSE(quantized_generic_lower_bound_bytes(1u << 29).has_value());
}

TEST_CASE("preferred plan takes provably cheaper template without generic",
          "[window-encoder]") {
  // Constant packet: 20 + 24 = 44 B < 140 B lower bound at b=16 (and < 50 at b=12).
  for (const std::uint32_t amplitudes : {kB12, kB16}) {
    std::vector<SlotCandidates> slots(1);
    slots[0].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 0.L);
    const auto plan = preferred_plan(slots, amplitudes);
    CHECK(plan.sources[0] == SlotSource::kTemplate);
    CHECK_FALSE(plan.need_generic[0]);
    CHECK(plan.expected_bytes[0] == 44);
  }
  // Sparse k=8 at b=16: 36 + 96 = 132 < 140 -> direct.
  {
    std::vector<SlotCandidates> slots(1);
    slots[0].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 132, 1.L, 0.L);
    const auto plan = preferred_plan(slots, kB16);
    CHECK(plan.sources[0] == SlotSource::kTemplate);
    CHECK_FALSE(plan.need_generic[0]);
  }
  // Sparse k=8 at b=12 (132 B) cannot beat the 50 B bound: needs real Generic.
  // (Recorded incident: 132 B Sparse loses to an 86-87 B Generic packet.)
  {
    std::vector<SlotCandidates> slots(1);
    slots[0].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 132, 1.L, 0.L);
    const auto plan = preferred_plan(slots, kB12);
    CHECK(plan.need_generic[0]);
  }
  // Sparse k=1 at b=12: 48 < 50 -> direct.
  {
    std::vector<SlotCandidates> slots(1);
    slots[0].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 48, 1.L, 0.L);
    const auto plan = preferred_plan(slots, kB12);
    CHECK_FALSE(plan.need_generic[0]);
  }
  // One-term Phase at b=16: 20 + 16 + 148 = 184 > 140 -> needs comparison.
  {
    std::vector<SlotCandidates> slots(1);
    slots[0].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 184, 1.L, 0.L);
    const auto plan = preferred_plan(slots, kB16);
    CHECK(plan.need_generic[0]);
  }
}

TEST_CASE("preferred plan picks cheaper exact packet and ties go to generic",
          "[window-encoder]") {
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 200, 1.L, 0.L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[1].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 300, 1.L, 0.L);
  const auto plan = preferred_plan(slots, kB16);
  CHECK(plan.sources[0] == SlotSource::kTemplate);
  CHECK(plan.sources[1] == SlotSource::kPlanar);  // tie -> Generic
  CHECK_FALSE(plan.need_generic[0]);
  CHECK_FALSE(plan.need_generic[1]);
}

TEST_CASE("zero source is direct and raw plan keeps zero slots exact",
          "[window-encoder]") {
  std::vector<SlotCandidates> slots(2);
  slots[0].structure = fact(SlotSource::kZero, Representation::kZero, 20, 0.L, 0.L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L);
  const auto pref = preferred_plan(slots, kB16);
  CHECK(pref.sources[0] == SlotSource::kZero);
  CHECK_FALSE(pref.need_generic[0]);
  const auto raw = raw_plan(slots);
  CHECK(raw.sources[0] == SlotSource::kZero);
  CHECK(raw.sources[1] == SlotSource::kRaw);
  CHECK(raw.rung == 2);
  CHECK_FALSE(raw.certified);
}

TEST_CASE("certify picks cheaper structure slot and generic elsewhere",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 200, 1.L, 0.L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[1].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 400, 1.L, 0.L);
  const auto plan = certify_plan(slots, kB16, ledger);
  REQUIRE(plan.certified);
  CHECK(plan.rung == 0);
  REQUIRE(plan.sources.size() == 2);
  CHECK(plan.sources[0] == SlotSource::kTemplate);
  CHECK(plan.sources[1] == SlotSource::kPlanar);
  REQUIRE(plan.preview_aggregate.has_value());
  CHECK(plan.preview_aggregate->n == 2.L);
  // 选择只读账本:余额不变。
  CHECK(ledger.balance() == 0.L);
}

TEST_CASE("selector pruning requires whole-window optimistic proof", "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L);
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 10, 1.L, 100.0L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L);
  // 固定槽 0 为该结构候选、槽 1 取最有利组合,整窗仍不可接受 ⇒ 可剪枝。
  CHECK(candidate_is_prunable(slots, 0, *slots[0].structure, ledger));
  // 无预览矩不可证明 ⇒ 保留。
  CandidateFact no_preview =
      fact(SlotSource::kTemplate, Representation::kStructural, 10, 1.L, 0.L, true, false);
  CHECK_FALSE(candidate_is_prunable(slots, 0, no_preview, ledger));
  // 精确小误差候选不可剪枝(乐观组合可通过)。
  const CandidateFact good =
      fact(SlotSource::kTemplate, Representation::kStructural, 10, 1.L, 0.0L);
  CHECK_FALSE(candidate_is_prunable(slots, 0, good, ledger));
}

TEST_CASE("certify prunes to prepared generic when preferred structure fails",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  // 槽 0 结构更便宜(184 < 300)但误差巨大;184 B 的 Phase 包在 b=16 不可
  // 直接胜出下界,真实比价选结构后整窗拒绝,由剪枝改选已备 Generic。
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 184, 1.L, 100.0L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L);
  const auto plan = certify_plan(slots, kB16, ledger);
  REQUIRE(plan.certified);
  CHECK(plan.rung == 0);
  CHECK(plan.sources[0] == SlotSource::kPlanar);
  CHECK(plan.pruned_candidates == 1);
  REQUIRE(plan.pruned_slots.size() == 1);
  CHECK(plan.pruned_slots[0] == 0);
}

TEST_CASE("certify marks pruned direct slot need_generic instead of raw",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  // 槽 0 是 44 B Constant(直接胜出、无 Generic 事实)但预览误差巨大:
  // 整窗拒绝后剪枝证明它不可能通过,且无现成替代 ⇒ 必须补备 Generic,
  // 不得整窗 Raw,也不得按零误差蒙混。
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 100.0L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L);
  const auto plan = certify_plan(slots, kB16, ledger);
  CHECK_FALSE(plan.certified);
  REQUIRE(plan.pruned_slots.size() == 1);
  CHECK(plan.pruned_slots[0] == 0);
  CHECK(plan.need_generic[0]);
}

TEST_CASE("certify repairs one template from the certified generic baseline",
          "[window-encoder]") {
  // 两个模板各自保留都可通过、合在一起超预算:两者都不被整窗乐观证明
  // 剪枝。修复从全 Generic 基线出发替换单个结构槽(总字节 44+50000)。
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  for (std::size_t i = 0; i < 2; ++i) {
    slots[i].generic =
        fact(SlotSource::kPlanar, Representation::kQuantized, 50000, 1.L, 0.L);
    slots[i].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 0.15L);
  }
  CHECK_FALSE(candidate_is_prunable(slots, 0, *slots[0].structure, ledger));
  CHECK_FALSE(candidate_is_prunable(slots, 1, *slots[1].structure, ledger));
  const auto plan = certify_plan(slots, kB16, ledger);
  REQUIRE(plan.certified);
  CHECK(plan.rung == 0);
  REQUIRE(plan.repaired_slots.size() == 1);
  CHECK(plan.repaired_slots[0] == 0);  // 并列节省取较低槽位
  CHECK(plan.sources[0] == SlotSource::kTemplate);
  CHECK(plan.sources[1] == SlotSource::kPlanar);
  CHECK(plan.expected_bytes[0] + plan.expected_bytes[1] == 50044);
}

TEST_CASE("certify repair prefers the largest byte saving", "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 1000, 1.L, 0.L);
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 900, 1.L, 0.15L);
  slots[1].generic =
      fact(SlotSource::kPlanar, Representation::kQuantized, 50000, 1.L, 0.L);
  slots[1].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 0.15L);
  const auto plan = certify_plan(slots, kB16, ledger);
  REQUIRE(plan.certified);
  REQUIRE(plan.repaired_slots.size() == 1);
  CHECK(plan.repaired_slots[0] == 1);  // 节省 49956 > 100,先试槽 1
  CHECK(plan.sources[0] == SlotSource::kPlanar);
  CHECK(plan.sources[1] == SlotSource::kTemplate);
}

TEST_CASE("certify repair without generic previews requests preparation",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  for (std::size_t i = 0; i < 2; ++i) {
    // Generic 已报价但无预览矩:基线不可认证,只能标记补备(不得猜测)。
    slots[i].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 50000,
                            1.L, 0.L, true, false);
    slots[i].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 0.15L);
  }
  const auto plan = certify_plan(slots, kB16, ledger);
  CHECK_FALSE(plan.certified);
  CHECK(plan.repaired_slots.empty());
  CHECK(plan.need_generic[0]);
  CHECK(plan.need_generic[1]);
}

TEST_CASE("selector ladder falls back to raw when no preview combination certifies",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(1);
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 100.0L);
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 184, 1.L, 100.0L);
  const auto plan = certify_plan(slots, kB16, ledger);
  CHECK_FALSE(plan.certified);
  const auto generic = generic_plan(slots, ledger);
  CHECK_FALSE(generic.certified);
  const auto raw = raw_plan(slots);
  CHECK(raw.rung == 2);
  CHECK(raw.sources[0] == SlotSource::kRaw);
}

TEST_CASE("missing preview can never certify a lossy combination",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(1);
  slots[0].generic =
      fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L, true, false);
  slots[0].structure = fact(SlotSource::kTemplate, Representation::kStructural, 184, 1.L,
                             0.L, true, false);
  const auto plan = certify_plan(slots, kB16, ledger);
  CHECK_FALSE(plan.certified);
}

TEST_CASE("selector is deterministic for fixed slots and costs", "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(3);
  for (std::size_t i = 0; i < slots.size(); ++i) {
    slots[i].generic =
        fact(SlotSource::kPlanar, Representation::kQuantized, 100 + i, 1.L, 0.01L);
    slots[i].structure =
        fact(SlotSource::kReal, Representation::kReal, 90 + i, 1.L, 0.01L);
  }
  const auto first = certify_plan(slots, kB12, ledger);
  const auto second = certify_plan(slots, kB12, ledger);
  CHECK(first.sources == second.sources);
  CHECK(first.certified);
  for (const auto source : first.sources) CHECK(source == SlotSource::kReal);
}
