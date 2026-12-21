// 窗口选择器契约(HIP-free):来源/表示分离、Generic 可证明下界的直接胜出、
// 精确比价(相等优先 Generic)、缺包标记 need_generic(绝不伪造预览)、
// 固定阶梯(首选→有损特殊候选替换 Generic→Raw,胜出精确槽位保持)。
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
  // One-term Product at b=16: 20 + 16 + 148 = 184 > 140 -> needs comparison.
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
  const auto raw = raw_fallback_plan(slots, pref.sources);
  CHECK(raw.sources[0] == SlotSource::kZero);
  CHECK(raw.sources[1] == SlotSource::kRaw);
  CHECK_FALSE(raw.preview.has_value());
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
  const auto plan = preferred_plan(slots, kB16);
  const auto aggregate = certify_sources(slots, plan.sources, ledger);
  REQUIRE(aggregate.has_value());
  CHECK(plan.sources[0] == SlotSource::kTemplate);
  CHECK(plan.sources[1] == SlotSource::kPlanar);
  CHECK(aggregate->n == 2.L);
  // 选择只读账本:余额不变。
  CHECK(ledger.balance() == 0.L);
}

TEST_CASE("small amplitudes keep the constant lower-bound honest", "[window-encoder]") {
  // Production structure geometry starts at b=12, but the selector rule
  // is geometry-free: at amplitudes=2 the generic lower bound is the
  // 36 B Raw alternative, so a 44 B Constant may not win directly;
  // at amplitudes=4 the bound is 47 B and the Constant wins directly.
  CHECK(quantized_generic_lower_bound_bytes(2u) == std::optional<std::uint64_t>{36});
  CHECK(quantized_generic_lower_bound_bytes(4u) == std::optional<std::uint64_t>{47});
  for (const std::uint32_t amplitudes : {2u, 4u}) {
    std::vector<SlotCandidates> slots(1);
    slots[0].structure =
        fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 0.L);
    const auto plan = preferred_plan(slots, amplitudes);
    CHECK(plan.need_generic[0] == (amplitudes == 2u));
    if (amplitudes == 4u) CHECK(plan.sources[0] == SlotSource::kTemplate);
  }
}

TEST_CASE("preferred real failure falls back to its prepared generic",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  // Slot 0: Real is cheaper than Generic but its error busts the window
  // budget; its Generic packet is already prepared (exact comparison).
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[0].structure = fact(SlotSource::kReal, Representation::kReal, 200, 1.L, 100.0L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L);
  const auto plan = preferred_plan(slots, kB16);
  REQUIRE(plan.sources[0] == SlotSource::kReal);
  CHECK_FALSE(certify_sources(slots, plan.sources, ledger).has_value());
  // Fixed rung 1: lossy special -> Generic via the selector's attempt transform.
  const auto attempt_plan = lossy_special_to_generic_attempt(plan, slots);
  CHECK(attempt_plan.sources[0] == SlotSource::kPlanar);
  CHECK(attempt_plan.expected_bytes[0] == 300);
  CHECK(attempt_plan.expected_bytes[1] == 100);  // Planar quote refreshed
  const auto aggregate = certify_sources(slots, attempt_plan.sources, ledger);
  REQUIRE(aggregate.has_value());
  CHECK(aggregate->error == 0.L);
  CHECK(ledger.balance() == 0.L);  // certification stays read-only
}

TEST_CASE("unusable lossy slots fall to raw while exact winners stay",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(4);
  // Slot 0: exact Constant winner (no generic fact needed).
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 0.L);
  // Slot 1: Real wins the byte comparison but neither Real nor its
  // Generic replacement certifies.
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 100.0L);
  slots[1].structure = fact(SlotSource::kReal, Representation::kReal, 200, 1.L, 100.0L);
  // Slot 2: plain Generic, uncertifiable.
  slots[2].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 100.0L);
  // Slot 3: exact Sparse candidate that lost the byte comparison to
  // Generic (132 B vs 86 B at b=12); preferred source is Planar, so
  // the raw rung takes Raw for this slot (no candidate revival).
  slots[3].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 86, 1.L, 100.0L);
  slots[3].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 132, 1.L, 0.L);
  const auto plan = preferred_plan(slots, kB12);
  REQUIRE(plan.sources[0] == SlotSource::kTemplate);
  REQUIRE(plan.sources[1] == SlotSource::kReal);
  REQUIRE(plan.sources[3] == SlotSource::kPlanar);
  CHECK_FALSE(certify_sources(slots, plan.sources, ledger).has_value());
  const auto attempt = lossy_special_to_generic_attempt(plan, slots);  // rung 1 still fails
  CHECK_FALSE(certify_sources(slots, attempt.sources, ledger).has_value());
  const auto raw = raw_fallback_plan(slots, attempt.sources);
  CHECK(raw.sources[0] == SlotSource::kTemplate);  // exact winner retained
  CHECK(raw.sources[1] == SlotSource::kRaw);
  CHECK(raw.sources[2] == SlotSource::kRaw);
  CHECK(raw.sources[3] == SlotSource::kRaw);  // losing structure not revived
  CHECK_FALSE(raw.preview.has_value());
}

TEST_CASE("first round generic is needed only by non-real comparisons",
          "[window-encoder]") {
  const auto make_plan = [](std::vector<SlotSource> sources,
                            std::vector<char> need) {
    WindowPlan plan;
    plan.sources = std::move(sources);
    plan.need_generic = std::move(need);
    return plan;
  };
  using S = SlotSource;
  // Real + Zero with the Real slot still needing comparison: no first
  // Generic preparation, certify the Real candidate directly.
  CHECK_FALSE(first_round_needs_generic(make_plan({S::kReal, S::kZero}, {1, 0})));
  // Real + a template slot that still needs its byte comparison.
  CHECK(first_round_needs_generic(make_plan({S::kReal, S::kTemplate}, {1, 1})));
  // A slot without any special fact defaults to Planar and needs Generic.
  CHECK(first_round_needs_generic(make_plan({S::kReal, S::kPlanar}, {1, 1})));
  // Nothing needs Generic (all direct wins): no preparation.
  CHECK_FALSE(first_round_needs_generic(make_plan({S::kReal, S::kZero}, {0, 0})));
  CHECK_FALSE(first_round_needs_generic(make_plan({}, {})));
}

TEST_CASE("lossy special to generic attempt refreshes stale quotes and resets preview",
          "[window-encoder]") {
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[0].structure = fact(SlotSource::kReal, Representation::kReal, 200, 1.L, 0.L);
  slots[1].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L);
  auto plan = preferred_plan(slots, kB16);
  REQUIRE(plan.sources[0] == SlotSource::kReal);
  REQUIRE(plan.sources[1] == SlotSource::kPlanar);
  // Simulate a reprepare: quotes from the previous round are stale.
  plan.expected_bytes[1] = 999;
  plan.need_generic[1] = 1;
  plan.preview = unified_window::Moments{};
  CHECK(first_round_needs_generic(plan));
  CHECK(plan_uses_source(plan, SlotSource::kReal));

  const auto attempt = lossy_special_to_generic_attempt(plan, slots);
  CHECK(attempt.sources[0] == SlotSource::kPlanar);
  CHECK(attempt.expected_bytes[0] == 300);
  CHECK(attempt.expected_bytes[1] == 100);  // refreshed, not stale 999
  CHECK(attempt.need_generic[0] == 0);
  CHECK(attempt.need_generic[1] == 0);
  CHECK_FALSE(attempt.preview.has_value());
  CHECK_FALSE(first_round_needs_generic(attempt));
  CHECK_FALSE(plan_uses_source(attempt, SlotSource::kReal));
  CHECK(lossy_special_slots_generic_prepared(slots, plan.sources));

  // A Real slot without a prepared Generic is not ready for zero-reprepare.
  slots[0].generic.reset();
  CHECK_FALSE(lossy_special_slots_generic_prepared(slots, plan.sources));
  const auto missing = lossy_special_to_generic_attempt(plan, slots);
  CHECK(missing.expected_bytes[0] == 0);  // unknown quote, certifies as missing
}

TEST_CASE("lossy product is replaceable while exact templates stay",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(2);
  slots[0].generic = fact(SlotSource::kPlanar, Representation::kQuantized, 300, 1.L, 0.L);
  slots[0].structure =
      fact(SlotSource::kTemplate, Representation::kLossyProduct, 184, 1.L, 100.0L);
  slots[1].structure =
      fact(SlotSource::kTemplate, Representation::kStructural, 44, 1.L, 0.L);
  const auto plan = preferred_plan(slots, kB16);
  REQUIRE(plan.sources[0] == SlotSource::kTemplate);
  REQUIRE(plan.sources[1] == SlotSource::kTemplate);
  CHECK(plan_uses_lossy_special(slots, plan.sources));
  CHECK_FALSE(certify_sources(slots, plan.sources, ledger).has_value());
  const auto attempt = lossy_special_to_generic_attempt(plan, slots);
  CHECK(attempt.sources[0] == SlotSource::kPlanar);
  CHECK(attempt.sources[1] == SlotSource::kTemplate);
  REQUIRE(certify_sources(slots, attempt.sources, ledger).has_value());
  // The raw rung keeps the exact template but never a lossy product
  // merely because its source is kTemplate.
  const auto raw = raw_fallback_plan(slots, plan.sources);
  CHECK(raw.sources[0] == SlotSource::kRaw);
  CHECK(raw.sources[1] == SlotSource::kTemplate);
  // Exactness follows the fact representation, not the source: a Real
  // fact carrying exact Zero semantics is not a lossy special.
  SlotCandidates zero_real;
  zero_real.structure = fact(SlotSource::kReal, Representation::kZero, 20, 1.L, 0.L);
  CHECK_FALSE(selected_lossy_special(zero_real, SlotSource::kReal));
}

TEST_CASE("missing preview can never certify a lossy combination",
          "[window-encoder]") {
  auto ledger = make_ledger();
  std::vector<SlotCandidates> slots(1);
  slots[0].generic =
      fact(SlotSource::kPlanar, Representation::kQuantized, 100, 1.L, 0.L, true, false);
  slots[0].structure = fact(SlotSource::kTemplate, Representation::kStructural, 90, 1.L,
                            0.L, true, false);
  const auto plan = preferred_plan(slots, kB16);
  CHECK_FALSE(certify_sources(slots, plan.sources, ledger).has_value());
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
  const auto first = preferred_plan(slots, kB12);
  const auto second = preferred_plan(slots, kB12);
  CHECK(first.sources == second.sources);
  CHECK(certify_sources(slots, first.sources, ledger).has_value());
  for (const auto source : first.sources) CHECK(source == SlotSource::kReal);
}
