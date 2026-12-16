#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/compensated_response.hpp"
#include "compression/norm_gain.hpp"
#include "compression/numeric_bound.hpp"

#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace {
namespace ec = compqsim::compression;
using C = std::complex<float>;
using compqsim::compression::test_detail::test_bound;

// 原两参数自动增益选择(仅测试入口;生产路径在 stage_fidelity 内自算请求增益
// 后直调 _for_gain)。逻辑与守卫逐字搬自原生产重载。
ec::NormGainQuality make_norm_gain_quality(const ec::StageQuality& raw,
                                           std::uint64_t amplitudes,
                                           const ec::NumericBound& bound) {
  ec::NormGainQuality out;
  const auto& m = raw.moments;
  if (ec::invalid_gain_input(raw, amplitudes, bound)) return out;
  const long double n = m.n, o = m.o;
  const long double requested = std::sqrt(n / o);
  if (!(requested >= std::numeric_limits<float>::min()) ||
      requested > std::numeric_limits<float>::max()) return out;
  return ec::make_norm_gain_quality_for_gain(raw, amplitudes,
                                             static_cast<float>(requested), bound);
}

ec::StageQuality quality(const std::vector<C>& input, const std::vector<C>& output) {
  return ec::summarize_quality({ec::measure_block_quality(input.data(), output.data(), input.size())}, test_bound());
}

std::vector<C> multiply(const std::vector<C>& values, float gain, bool flush = false) {
  if (gain == 1) return values;
  const auto scalar = [=](float value) {
    if (flush && std::abs(value) < std::numeric_limits<float>::min()) value = 0;
    float result = value*gain;
    if (flush && std::abs(result) < std::numeric_limits<float>::min()) result = 0;
    return result;
  };
  std::vector<C> result;
  for (auto value : values) result.emplace_back(scalar(value.real()), scalar(value.imag()));
  return result;
}
}

TEST_CASE("norm gain preserves identity and models the actual FP32 gain",
          "[compression][norm_gain]") {
  const std::vector<C> identity{{1,0}, {0,std::numeric_limits<float>::denorm_min()}};
  const auto unchanged = make_norm_gain_quality(quality(identity, identity), identity.size(), test_bound());
  REQUIRE(unchanged.valid);
  CHECK(unchanged.gain == 1);
  CHECK(unchanged.alpha_roundoff == 0);
  CHECK(multiply(identity, unchanged.gain, true) == identity);
  const auto rounded = make_norm_gain_quality(quality({{1,0}}, {{1.1f,0}}), 1, test_bound());
  REQUIRE(rounded.valid);
  CHECK(rounded.gain == float(1/double(1.1f)));
  CHECK(rounded.nominal.log_norm != 0);
  const auto actual = quality({{1,0}}, multiply({{1.1f,0}}, rounded.gain));
  CHECK(actual.log_norm >= rounded.log_norm_lower);
  CHECK(actual.log_norm <= rounded.log_norm_upper);
  const auto explicit_gain = ec::make_norm_gain_quality_for_gain(quality({{1,0}}, {{.75f,0}}), 1, 1.25f, test_bound());
  REQUIRE(explicit_gain.valid);
  const auto explicit_input = quality({{1,0}}, {{.75f,0}});
  CHECK_FALSE(ec::make_norm_gain_quality_for_gain(explicit_input, 0, 1.25f, test_bound()).valid);
  CHECK_FALSE(ec::make_norm_gain_quality_for_gain(explicit_input, 1, 0, test_bound()).valid);
  CHECK(explicit_gain.nominal.moments.o == .87890625);
  CHECK(explicit_gain.nominal.moments.e == .00390625);
  const auto phase = make_norm_gain_quality(quality({{1,0}}, {{0,2}}), 1, test_bound());
  REQUIRE(phase.valid);
  CHECK(phase.nominal.alpha == 0);
  CHECK(phase.nominal.moments.e == 2);
}

TEST_CASE("gain bounds actual float multiplication including subnormal flushing",
          "[compression][norm_gain]") {
  for (bool flush : {false, true}) {
    const float tiny = std::numeric_limits<float>::min();
    const std::vector<C> output = flush
        ? std::vector<C>{{8*tiny,0}, {.75f*tiny,.25f*tiny}}
        : std::vector<C>{{.251f,.498f}, {-.752f,.128f}, {.373f,-.499f}};
    const std::vector<C> input = flush ? multiply(output, 2)
        : std::vector<C>{{.25f,.5f}, {-.75f,.125f}, {.375f,-.5f}};
    const auto raw = quality(input, output);
    const auto gained = make_norm_gain_quality(raw, input.size(), test_bound());
    REQUIRE(gained.valid);
    const auto actual = quality(input, multiply(output, gained.gain, flush));
    REQUIRE(actual.valid);
    const auto corrected = ec::compensated_quality(gained);
    REQUIRE(corrected.norm_interval);
    CHECK(actual.log_norm >= corrected.log_norm_lower);
    CHECK(actual.log_norm <= corrected.log_norm_upper);
    CHECK(actual.alpha <= corrected.alpha);
    CHECK(actual.relative_l2 <= gained.relative_l2_upper);
  }
  auto inconsistent = quality({{1,0}}, {{2,0}});
  inconsistent.moments.e = 0;
  CHECK_FALSE(make_norm_gain_quality(inconsistent, 1, test_bound()).valid);
  inconsistent = quality({{1,0}}, {{2,0}});
  inconsistent.moments.e = std::nextafter(inconsistent.moments.e, 0.);
  REQUIRE(make_norm_gain_quality(inconsistent, 1, test_bound()).valid);
  const float subnormal = std::numeric_limits<float>::denorm_min();
  CHECK_FALSE(make_norm_gain_quality(quality({{2*subnormal,0}}, {{subnormal,0}}), 1, test_bound()).valid);
}
