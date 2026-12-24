// Stage quote construction and retained-stream accounting.
// A wrong implementation that (a) throws instead of reporting an
// unconstructible envelope, (b) silently zeroes delta, or (c) counts
// published blocks instead of native streams must fail here.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "compression/block_format.hpp"
#include "compression/error_control.hpp"
#include "compression/numeric_bound.hpp"
#include "compression/stage_fidelity.hpp"

namespace {

using compqsim::FidelityStrategy;
using compqsim::compression::ErrorController;
using compqsim::compression::TrialProposal;

compqsim::stage_fidelity::StageOffers quote(double budget, std::uint32_t b,
                                            std::uint64_t blocks, int ranks,
                                            TrialProposal* proposal_out = nullptr) {
  ErrorController controller(budget, 1, FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE(!proposal.exact);
  if (proposal_out) *proposal_out = proposal;
  const auto bound = compqsim::compression::numeric_bound(b, blocks, ranks);
  const auto offers = compqsim::stage_fidelity::make_stage_offers(budget, controller,
                                                                  proposal, 1, bound);
  REQUIRE(offers.has_value());
  return *offers;
}

}  // namespace

TEST_CASE("stage quote constructs at ordinary budgets", "[stage-fidelity]") {
  TrialProposal proposal;
  const auto offers = quote(1e-3, 16, 8, 1, &proposal);
  CHECK(offers.affine.direction >= 0.L);
  CHECK(offers.affine.slope > offers.affine.direction);
  CHECK(offers.window.norm_lo > 0.);
  CHECK(offers.window.norm_hi >= 1.);
  // 1e-8 (used by the HIP group-quality fixture) is above the padding floor.
  (void)quote(1e-8, 16, 1, 1);
}

TEST_CASE("stage quote reports unconstructible envelope at tiny budgets",
          "[stage-fidelity]") {
  ErrorController controller(1e-14, 1, FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE(!proposal.exact);
  const auto bound = compqsim::compression::numeric_bound(16, 8, 1);
  const auto offers = compqsim::stage_fidelity::make_stage_offers(1e-14, controller,
                                                                  proposal, 1, bound);
  // Must degrade to the exact path, not throw and not fabricate a quote.
  CHECK_FALSE(offers.has_value());
  ErrorController rss(1e-14, 1, FidelityStrategy::kRss);
  CHECK_FALSE(compqsim::stage_fidelity::make_stage_offers(
                  1e-14, rss, rss.proposal(), 1, bound)
                  .has_value());
}

TEST_CASE("stage quote still throws on coefficient-domain violations",
          "[stage-fidelity]") {
  ErrorController controller(1e-3, 1, FidelityStrategy::kTriangle);
  TrialProposal bogus;
  bogus.stage = 0;
  bogus.tau = 0.0;
  bogus.delta = 2.0;  // outside [0,1): an internal error, not a tiny budget
  bogus.exact = false;
  const auto bound = compqsim::compression::numeric_bound(16, 8, 1);
  CHECK_THROWS_AS(compqsim::stage_fidelity::make_stage_offers(1e-3, controller, bogus, 1,
                                                              bound),
                  std::logic_error);
}

TEST_CASE("exact proposals quote the identity offer", "[stage-fidelity]") {
  ErrorController controller(0.0, 1, FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE(proposal.exact);
  const auto bound = compqsim::compression::numeric_bound(16, 8, 1);
  const auto offers =
      compqsim::stage_fidelity::make_stage_offers(0.0, controller, proposal, 1, bound);
  REQUIRE(offers.has_value());
  CHECK(offers->window.norm_lo == 1.);
  CHECK(offers->window.norm_hi == 1.);
}

TEST_CASE("retained native streams come from final block metadata",
          "[stage-fidelity][block-format]") {
  using namespace compqsim::compression;
  const auto meta = [](Representation codec, std::uint32_t amplitudes) {
    BlockMeta out;
    out.representation = codec;
    out.amplitude_count = amplitudes;
    return out;
  };
  // Generic native: one stream per 2^16-amplitude chunk, not per block.
  CHECK(retained_native_streams(meta(Representation::kQuantized, 1u << 16)) == 1);
  CHECK(retained_native_streams(meta(Representation::kQuantized, 1u << 17)) == 2);
  CHECK(retained_native_streams(meta(Representation::kQuantized, 1u << 18)) == 4);
  // Template and real packets are single streams.
  CHECK(retained_native_streams(meta(Representation::kStructural, 1u << 16)) == 1);
  CHECK(retained_native_streams(meta(Representation::kReal, 1u << 16)) == 1);
  // Raw, zero and alias packets retain no native stream.
  CHECK(retained_native_streams(meta(Representation::kRaw, 1u << 16)) == 0);
  CHECK(retained_native_streams(meta(Representation::kZero, 1u << 16)) == 0);
  CHECK(retained_native_streams(meta(Representation::kAlias, 1u << 16)) == 0);
}

namespace {

// A radially shrunk packet: output = kept * input, so the measured moments
// are consistent (o = kept², d = kept, e = loss²) and the true log norm is
// log(o/n). This is the shape the stage-gain path is meant to repair.
compqsim::compression::StageQuality scaled_quality(double loss) {
  using namespace compqsim::compression;
  StageQuality quality;
  const double kept = 1.0 - loss;
  quality.valid = true;
  quality.moments = {1.0, kept * kept, kept, 0.0, loss * loss, 0};
  quality.residual = loss * loss;
  quality.alpha = std::asin(std::sqrt(quality.moments.e / quality.moments.o));
  quality.log_norm = std::log(quality.moments.o / quality.moments.n);
  quality.relative_l2 = loss;
  return quality;
}

compqsim::stage_fidelity::CertifiedStageLimits gain_limits() {
  compqsim::stage_fidelity::CertifiedStageLimits limits;
  limits.direction = 0.001L;
  limits.slope = 0.01L;
  limits.lo = 0.95L;
  limits.hi = 1.01L;
  limits.bound = compqsim::compression::numeric_bound(16, 8, 1);
  return limits;
}

}  // namespace

TEST_CASE("exact stage quality commits without a stage gain", "[stage-fidelity]") {
  using namespace compqsim::compression;
  ErrorController controller(0.0, 1, FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE(proposal.exact);
  StageQuality raw;
  raw.valid = true;
  raw.moments = {1.0, 1.0, 1.0, 0.0, 0.0, 0};
  raw.residual = 0.0;
  raw.alpha = 0.0;
  raw.log_norm = 0.0;
  raw.relative_l2 = 0.0;
  const auto assessment = compqsim::stage_fidelity::assess_stage(
      compqsim::stage_fidelity::CertifiedStageLimits{}, controller, proposal, raw,
      8ull * 65536ull, true);
  CHECK(assessment.packet);
  CHECK_FALSE(assessment.use_gain);
  CHECK(assessment.accepted());
}

TEST_CASE("a lossy packet inside the budget keeps its measured quality",
          "[stage-fidelity]") {
  using namespace compqsim::compression;
  ErrorController controller(0.05, 1, FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE_FALSE(proposal.exact);
  const auto raw = scaled_quality(0.005);
  const auto assessment = compqsim::stage_fidelity::assess_stage(
      gain_limits(), controller, proposal, raw, 8ull * 65536ull, true);
  CHECK(assessment.packet);
  CHECK_FALSE(assessment.use_gain);
  CHECK(assessment.quality.log_norm == raw.log_norm);
  CHECK(assessment.accepted());
}

TEST_CASE("a lossy norm deficit is repaired by the certified stage gain",
          "[stage-fidelity]") {
  using namespace compqsim::compression;
  ErrorController controller(0.01, 1, FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE_FALSE(proposal.exact);
  const auto raw = scaled_quality(0.005);
  const auto assessment = compqsim::stage_fidelity::assess_stage(
      gain_limits(), controller, proposal, raw, 8ull * 65536ull, true);
  CHECK(assessment.packet);
  REQUIRE(assessment.use_gain);
  CHECK(assessment.gain > 1.0f);
  CHECK(assessment.quality.moments.o > raw.moments.o);
  CHECK(assessment.accepted());
}

// A candidate whose measured error is far outside the certified envelope
// must come back not-accepted (the driver turns that into the coordinated
// stage failure). An implementation that fabricates acceptance for
// out-of-envelope quality (e.g. trusting the requested bound instead of
// measuring) fails here.
TEST_CASE("a stage quality outside the certified envelope is rejected, not accepted",
          "[stage-fidelity]") {
  using namespace compqsim::compression;
  ErrorController controller(1e-3, 1, FidelityStrategy::kTriangle);
  const auto proposal = controller.proposal();
  REQUIRE_FALSE(proposal.exact);
  compqsim::stage_fidelity::CertifiedStageLimits limits;
  limits.direction = 1e-9L;
  limits.slope = 0.01L;
  limits.lo = 0.99L;
  limits.hi = 1.01L;
  limits.bound = compqsim::compression::numeric_bound(16, 8, 1);
  StageQuality raw;
  raw.valid = true;
  raw.moments = {1.0, 1.0, 0.5, 0.0, 0.5, 0};  // n, o, d_re, d_im, e, nonfinite
  raw.residual = 0.5;
  raw.alpha = 0.7;
  raw.log_norm = 0.0;
  raw.relative_l2 = std::sqrt(0.5);
  const auto assessment = compqsim::stage_fidelity::assess_stage(
      limits, controller, proposal, raw, 8ull * 65536ull, true);
  CHECK_FALSE(assessment.packet);
  CHECK_FALSE(assessment.accepted());
  raw.valid = false;
  const auto invalid = compqsim::stage_fidelity::assess_stage(
      limits, controller, proposal, raw, 8ull * 65536ull, true);
  CHECK_FALSE(invalid.accepted());
}
