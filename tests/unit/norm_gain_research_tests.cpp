#include "support/quality_reference.hpp"
#include <catch2/catch_test_macros.hpp>

#include "compression/norm_gain.hpp"

#include <complex>
#include <limits>
#include <vector>

using compqsim::compression::make_norm_gain_quality;
using compqsim::compression::measure_block_quality;
using compqsim::compression::summarize_quality;
using Complex = std::complex<float>;

namespace {
auto quality(const std::vector<Complex>& input, const std::vector<Complex>& output) {
  REQUIRE(input.size() == output.size());
  return summarize_quality({measure_block_quality(input.data(), output.data(), input.size())});
}

std::vector<Complex> multiply(const std::vector<Complex>& values, float gain,
                              bool flush = false) {
  if (gain == 1.0f) return values;
  const auto scalar = [=](float value) {
    if (flush && std::abs(value) < std::numeric_limits<float>::min()) value = 0;
    float result = value * gain;
    if (flush && std::abs(result) < std::numeric_limits<float>::min()) result = 0;
    return result;
  };
  std::vector<Complex> result;
  for (auto value : values) result.emplace_back(scalar(value.real()), scalar(value.imag()));
  return result;
}
}  // namespace

TEST_CASE("terminal gain identity skips arithmetic and keeps raw quality", "[compression][norm_gain]") {
  const std::vector<Complex> input{{1,0}, {0,std::numeric_limits<float>::denorm_min()}};
  const auto raw = quality(input,input);
  const auto scaled = make_norm_gain_quality(raw,input.size());
  REQUIRE(scaled.valid);
  CHECK(scaled.gain == 1);
  CHECK(scaled.alpha_roundoff == 0);
  CHECK(scaled.log_norm_lower == raw.log_norm);
  CHECK(scaled.log_norm_upper == raw.log_norm);
  CHECK(scaled.relative_l2_upper == raw.relative_l2);
  CHECK(multiply(input,scaled.gain,true) == input);
}

TEST_CASE("terminal gain exactly corrects a binary radial scale", "[compression][norm_gain]") {
  const std::vector<Complex> input{{.5f,.25f}, {-.5f,.25f}};
  const auto output = multiply(input,2);
  const auto raw = quality(input,output);
  const auto scaled = make_norm_gain_quality(raw,input.size());
  REQUIRE(scaled.valid);
  CHECK(scaled.gain == .5f);
  CHECK(scaled.nominal.moments.e == 0);
  CHECK(scaled.nominal.alpha == raw.alpha);
  CHECK(scaled.log_norm_lower <= 0);CHECK(scaled.log_norm_upper >= 0);
  CHECK(multiply(output,scaled.gain) == input);
}

TEST_CASE("terminal gain keeps the residual norm of the rounded float gain", "[compression][norm_gain]") {
  const std::vector<Complex> input{{1,0}}, output{{1.1f,0}};
  const auto scaled = make_norm_gain_quality(quality(input,output),input.size());
  REQUIRE(scaled.valid);
  CHECK(scaled.nominal.log_norm != 0);
  CHECK(scaled.gain == float(1.0 / double(output[0].real())));
  const auto actual = quality(input,multiply(output,scaled.gain));
  REQUIRE(actual.valid);
  CHECK(actual.log_norm >= scaled.log_norm_lower);
  CHECK(actual.log_norm <= scaled.log_norm_upper);
  CHECK(actual.relative_l2 <= scaled.relative_l2_upper);
}

TEST_CASE("terminal gain bounds real float multiplication with nonzero angular error", "[compression][norm_gain]") {
  const std::vector<Complex> input{{.25f,.5f}, {-.75f,.125f}, {.375f,-.5f}};
  const std::vector<Complex> output{{.251f,.498f}, {-.752f,.128f}, {.373f,-.499f}};
  const auto raw = quality(input,output);
  const auto scaled = make_norm_gain_quality(raw,input.size());
  REQUIRE(scaled.valid);REQUIRE(scaled.gain != 1);
  CHECK(scaled.nominal.alpha == raw.alpha);
  const auto actual = quality(input,multiply(output,scaled.gain));
  CHECK(actual.log_norm >= scaled.log_norm_lower);
  CHECK(actual.log_norm <= scaled.log_norm_upper);
  CHECK(actual.alpha <= scaled.nominal.alpha + scaled.alpha_roundoff);
  CHECK(actual.relative_l2 <= scaled.relative_l2_upper);
  CHECK(scaled.nominal.moments.n == raw.moments.n);
  CHECK(scaled.alpha_roundoff < 6e-8);
}

TEST_CASE("terminal gain preserves global phase in its nominal L2 error", "[compression][norm_gain]") {
  const std::vector<Complex> input{{1,0}}, output{{0,2}};
  const auto scaled = make_norm_gain_quality(quality(input,output),input.size());
  REQUIRE(scaled.valid);
  CHECK(scaled.gain == .5f);
  CHECK(scaled.nominal.alpha == 0);
  CHECK(scaled.nominal.moments.e == 2);
  CHECK(scaled.relative_l2_upper >= std::sqrt(2.));
}

TEST_CASE("terminal gain bound includes input and output subnormal flushing", "[compression][norm_gain]") {
  const float tiny = std::numeric_limits<float>::min();
  const std::vector<Complex> output{{8*tiny,0}, {.75f*tiny,.25f*tiny}};
  const auto input = multiply(output,2);
  const auto scaled = make_norm_gain_quality(quality(input,output),input.size());
  REQUIRE(scaled.valid);CHECK(scaled.gain == 2);
  const auto flushed = quality(input,multiply(output,scaled.gain,true));
  REQUIRE(flushed.valid);
  CHECK(flushed.log_norm >= scaled.log_norm_lower);
  CHECK(flushed.log_norm <= scaled.log_norm_upper);
  CHECK(flushed.alpha <= scaled.nominal.alpha + scaled.alpha_roundoff);
  CHECK(flushed.relative_l2 <= scaled.relative_l2_upper);
}

TEST_CASE("terminal gain declines an uncertifiable subnormal state and invalid summaries", "[compression][norm_gain]") {
  const float tiny = std::numeric_limits<float>::denorm_min();
  CHECK_FALSE(make_norm_gain_quality(quality({{tiny*2,0}},{{tiny,0}}),1).valid);
  const auto valid = quality({{1,0}},{{2,0}});
  CHECK_FALSE(make_norm_gain_quality(valid,0).valid);
  auto invalid = valid;invalid.moments.nonfinite=1;
  CHECK_FALSE(make_norm_gain_quality(invalid,1).valid);
  invalid=valid;invalid.moments.o=0;
  CHECK_FALSE(make_norm_gain_quality(invalid,1).valid);
  invalid=valid;invalid.moments.n=std::numeric_limits<double>::infinity();
  CHECK_FALSE(make_norm_gain_quality(invalid,1).valid);
  invalid=valid;invalid.moments.n=1e100;
  CHECK_FALSE(make_norm_gain_quality(invalid,1).valid);
  invalid=valid;invalid.residual=invalid.moments.o*2;
  CHECK_FALSE(make_norm_gain_quality(invalid,1).valid);
}

TEST_CASE("terminal gain detects inconsistent negative reconstructed error", "[compression][norm_gain]") {
  auto raw=quality({{1,0}},{{2,0}});
  raw.moments.e=0;
  CHECK_FALSE(make_norm_gain_quality(raw,1).valid);
  raw=quality({{1,0}},{{2,0}});
  raw.moments.e=std::nextafter(raw.moments.e,0.);
  const auto rounded=make_norm_gain_quality(raw,1);
  REQUIRE(rounded.valid);
  CHECK(rounded.nominal.moments.e==0);
  CHECK(rounded.relative_l2_upper>0);
}
