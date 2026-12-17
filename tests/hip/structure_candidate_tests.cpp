// 结构 codec 两步编排分支测试:模板报价的 generic 复用/丢弃必须真实触发。
// 以确定性图案网格驱动 generate_candidate → generic 报价 → finish_candidate,
// 断言至少覆盖 generic 胜出复用与模板胜出丢弃两条 prepared>0 分支。
#include <catch2/catch_test_macros.hpp>


#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "backend/hip/codec/native_structure_codec.hpp"
#include "compression/envelope_format.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "hip/support/device_test_buffer.hpp"
#include "hip/support/hip_context.hpp"

namespace {

using compqsim::backend::hip::NativeStructureCodec;
using compqsim::backend::hip::PlanarCodec;
using compqsim::test::DeviceTestBuffer;
using compqsim::test::HipContext;
using C = std::complex<float>;

std::vector<C> sparse_pattern(std::size_t n, std::size_t terms, std::uint32_t seed) {
  std::vector<C> values(n, C(0.f, 0.f));
  std::mt19937 rng(seed);
  for (std::size_t i = 0; i < terms; ++i) {
    const std::size_t at = rng() % n;
    const float re = float(int(rng() % 129) - 64) / 64.f;
    const float im = float(int(rng() % 129) - 64) / 64.f;
    values[at] = C(re, im);
  }
  return values;
}

}  // namespace

TEST_CASE("structure candidate quote branches: generic reuse and template discard",
          "[hip][codec][structure]") {
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 16;
  bool found_generic_win = false;
  bool found_template_win = false;
  for (const std::size_t terms : {8u}) {
    for (const double direction : {0.05, 0.5, 0.9}) {
      const std::uint32_t seed = 7u;
      const auto values = sparse_pattern(n, terms, seed);
      DeviceTestBuffer<float2> source(n);
      std::vector<float2> packed(n);
      for (std::size_t i = 0; i < n; ++i) packed[i] = {values[i].real(), values[i].imag()};
      source.upload(packed, stream);
      const std::vector<compqsim::backend::hip::ConstComplexView> views{
          compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
      const compqsim::BlockId ids[] = {0};
      NativeStructureCodec structure(4, stream, {}, false);
      NativeStructureCodec::Offer offer;
      offer.direction = 0.5;
      offer.norm_lo = 0.5;
      offer.norm_hi = 2.0;
      offer.residual_cap = -1.L;
      offer.credit = 0.L;
      structure.configure(offer, 0);

      PlanarCodec planar(n, stream, compqsim::WorkspaceLayout::kAoS,
                         compqsim::compression::kCodecNative, 4);
      compqsim::backend::hip::PlanarWindowBudget budget;
      budget.direction = direction;
      budget.norm_lo = 0.9;
      budget.norm_hi = 1.1;
      budget.affine_direction = static_cast<long double>(direction);
      budget.affine_slope = static_cast<long double>(direction) * 2;
      budget.stage_gain_cap = static_cast<long double>(direction);

      const auto candidate = structure.generate_candidate(views, ids);
      if (!candidate) {
        std::printf("STRUCTBRANCH terms=%zu dir=%.2f no-candidate\n", terms, direction);
        continue;
      }
      planar.configure_live_quote_screen(
          static_cast<std::size_t>(candidate->structure_bytes));
      (void)planar.prepare_budget_encode_batch(views, budget, nullptr, nullptr);
      const bool skipped = planar.live_quote_screen_skipped();
      std::vector<std::size_t> sizes;
      const std::uint64_t quoted =
          skipped ? 0 : planar.inspect_budget_packet_bytes(views, sizes);
      std::printf("STRUCTBRANCH terms=%zu dir=%.2f structure=%llu quoted=%llu skipped=%d\n",
                  terms, direction, static_cast<unsigned long long>(candidate->structure_bytes),
                  static_cast<unsigned long long>(quoted), int(skipped));
      const bool used = structure.finish_candidate(quoted);
      std::printf("STRUCTBRANCH terms=%zu dir=%.2f used=%d kind=%s\n", terms, direction, int(used),
                  used ? structure.at(0).meta.codec.c_str() : "-");
      if (!used && quoted > 0) {
        found_generic_win = true;
        const auto encoded = planar.encode_prepared(0, nullptr);
        CHECK(encoded.meta.codec == compqsim::compression::kCodecNative);
        REQUIRE(sizes.size() == 1);
        CHECK(encoded.meta.payload_len + compqsim::compression::kEnvelopePrefixSize ==
              sizes[0]);
      }
      if (used && quoted > 0) {
        found_template_win = true;
        CHECK(structure.at(0).meta.codec != compqsim::compression::kCodecNative);
        // 上层在模板胜出后丢弃已报价 generic 包(必须可丢弃且不抛)。
        CHECK_NOTHROW(planar.discard_budget_packet());
      }
    }
  }
  std::printf("STRUCTBRANCH found generic_win=%d template_win=%d\n", int(found_generic_win),
              int(found_template_win));
  // generic 胜出由下一用例(phase 大包)覆盖;本循环只钉模板胜出丢弃分支。
  CHECK(found_template_win);
}

TEST_CASE("structure candidate quote branch: large phase packet loses to generic",
          "[hip][codec][structure]") {
  // 两项 phase 基的精确线性组合:模板包恒为 21 + (16 + 2*148) = 333B,
  // 大于 generic 报价(~263B),故 generic 胜出且已报价包可直接复用编码。
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 16;
  // 两项各支撑于一个 8 元余类(低 3 位自由),共 16 个非零:
  // 超出稀疏上限 8 使稀疏候选必失败,phase 两项精确匹配。
  const compqsim::compression::TemplateHintRecipe recipe{
      16,
      {{0xFFF8, 0x1230, {{1, 0.125}, {2, 0.25}, {4, 0.375}}},
       {0xFFF8, 0x2348, {{1, 0.125}, {2, 0.25}, {4, 0.375}}}}};
  const std::complex<float> c0{1.f, 0.f};
  const std::complex<float> c1{0.882f, 0.179f};
  const std::complex<float> factors[3] = {std::polar(1.f, 0.25f * 3.14159265f),
                                          std::polar(1.f, 0.5f * 3.14159265f),
                                          std::polar(1.f, 0.75f * 3.14159265f)};
  std::vector<float2> packed(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::complex<float> v{0.f, 0.f};
    const auto basis = [&]() {
      std::complex<float> b{1.f, 0.f};
      for (int bit = 0; bit < 3; ++bit)
        if (i & (1u << bit)) b *= factors[bit];
      return b;
    };
    if ((i & 0xFFF8u) == 0x1230u) v = c0 * basis();
    if ((i & 0xFFF8u) == 0x2348u) v = c1 * basis();
    packed[i] = {v.real(), v.imag()};
  }
  DeviceTestBuffer<float2> source(n);
  source.upload(packed, stream);
  const std::vector<compqsim::backend::hip::ConstComplexView> views{
      compqsim::backend::hip::ConstComplexView{source.pointer, nullptr, nullptr}};
  const compqsim::BlockId ids[] = {0};
  NativeStructureCodec structure(4, stream, {recipe}, false);
  NativeStructureCodec::Offer offer;
  offer.direction = 0.001;  // 常数/稀疏近似残差远超此额度,只剩精确 phase 候选
  offer.norm_lo = 0.5;
  offer.norm_hi = 2.0;
  offer.residual_cap = -1.L;
  offer.credit = 0.L;
  structure.configure(offer, 0);

  PlanarCodec planar(n, stream, compqsim::WorkspaceLayout::kAoS,
                     compqsim::compression::kCodecNative, 4);
  compqsim::backend::hip::PlanarWindowBudget budget;
  budget.direction = 0.9;
  budget.norm_lo = 0.9;
  budget.norm_hi = 1.1;
  budget.affine_direction = 0.9L;
  budget.affine_slope = 1.8L;
  budget.stage_gain_cap = 0.9L;

  const auto candidate = structure.generate_candidate(views, ids);
  REQUIRE(candidate.has_value());
  CHECK(candidate->structure_bytes == 21u + 16u + 2u * 148u);
  planar.configure_live_quote_screen(static_cast<std::size_t>(candidate->structure_bytes));
  (void)planar.prepare_budget_encode_batch(views, budget, nullptr, nullptr);
  REQUIRE_FALSE(planar.live_quote_screen_skipped());  // 报价必须真实准备
  std::vector<std::size_t> sizes;
  const std::uint64_t quoted = planar.inspect_budget_packet_bytes(views, sizes);
  REQUIRE(quoted > 0);
  CHECK(quoted < candidate->structure_bytes);  // generic 更小
  CHECK_FALSE(structure.finish_candidate(quoted));
  // 已报价 generic 包完好可复用:编码结果与报价尺寸一致。
  const auto encoded = planar.encode_prepared(0, nullptr);
  CHECK(encoded.meta.codec == compqsim::compression::kCodecNative);
  REQUIRE(sizes.size() == 1);
  // sizes 按含 InterleavedParams 的长度计价(selffloor:payload + prefix + 8)。
  CHECK(encoded.meta.payload_len + compqsim::compression::kEnvelopePrefixSize +
            compqsim::compression::kInterleavedParamsBytes ==
        sizes[0]);

  SECTION("High support predicates retain index bits above 31") {
    auto wide = recipe;
    wide.qubits = 34;
    constexpr auto high = std::uint64_t{1} << 33;
    for (auto& term : wide.terms) {
      term.support_mask |= high;
      term.support_value |= high;
    }
    NativeStructureCodec masked(4, stream, {wide}, false);
    masked.configure(offer, 0);
    CHECK_FALSE(masked.generate_candidate(views, ids));
    const compqsim::BlockId match[] = {high >> 16};
    const auto present = masked.generate_candidate(views, match);
    REQUIRE(present);
    CHECK(present->structure_bytes == candidate->structure_bytes);
  }
}

TEST_CASE("structure screen respects contiguous group and stage boundaries",
          "[hip][codec][structure]") {
  HipContext context;
  const auto stream = context.stream();
  constexpr std::size_t n = 1u << 16;
  std::vector<float2> input(4*n);
  input[257] = {1.f, 0.f};
  input[n+65535] = {0.f, 2.f};
  input[2*n] = {-0.f, 0.f};
  for (std::size_t i = 3*n; i < 4*n; ++i) input[i] = {i&1u ? -1.f : 1.f, 0.f};
  DeviceTestBuffer<float2> device(input.size());
  device.upload(input, stream);
  NativeStructureCodec codec(2, stream, {}, false);
  NativeStructureCodec::Offer offer{0.01, 0.9, 1.1};
  codec.configure(offer, 0);
  const compqsim::BlockId ids[] = {0, 1};
  const auto at = [&](std::size_t b) {
    return compqsim::backend::hip::ConstComplexView{device.pointer + n*b, nullptr, nullptr};
  };
  codec.prefetch_screen(device.pointer, 4);
  REQUIRE(codec.generate_candidate({at(0)}, ids, 4));
  REQUIRE(codec.scanned_inputs());
  CHECK(codec.scanned_inputs()[0].norm == 1.);
  REQUIRE(codec.finish_candidate(0));
  REQUIRE(codec.generate_candidate({at(1), at(2)}, ids, 3));
  REQUIRE(codec.scanned_inputs());
  CHECK(codec.scanned_inputs()[0].norm == 4.);
  CHECK(codec.scanned_inputs()[0].imag != 0);
  CHECK(codec.scanned_inputs()[1].live == 0);
  CHECK((codec.scanned_inputs()[1].support_flags & 1u) != 0);
  REQUIRE(codec.finish_candidate(0));

  SECTION("use the tail of the previous screen once") {
    CHECK_FALSE(codec.generate_candidate({at(3)}, ids, 1));
    CHECK(codec.scanned_inputs()[0].live == n);
    CHECK_FALSE(codec.finish_candidate(0));
  }
  SECTION("new group replaces the old lookahead even at its expected address") {
    device.upload(std::vector<float2>(input.size()), stream);
    codec.prefetch_screen(at(3).aos, 1);
    CHECK_FALSE(codec.generate_candidate({at(3)}, ids, 1));
    REQUIRE(codec.scanned_inputs());
    CHECK(codec.scanned_inputs()[0].live == 0);
  }
  SECTION("stage change invalidates lookahead at the same address") {
    device.upload(std::vector<float2>(input.size()), stream);
    codec.configure(offer, 1);
    CHECK_FALSE(codec.generate_candidate({at(3)}, ids, 1));
    CHECK(codec.scanned_inputs()[0].live == 0);
    CHECK(codec.scanned_inputs()[0].norm == 0.);
  }
}
