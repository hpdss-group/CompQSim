// Stage quote construction and retained-stream accounting.
// A wrong implementation that (a) throws instead of reporting an
// unconstructible envelope, (b) silently zeroes delta, or (c) counts
// published blocks instead of native streams must fail here.
#include <catch2/catch_test_macros.hpp>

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
  const auto meta = [](const char* codec, std::uint32_t amplitudes) {
    BlockMeta out;
    out.codec = codec;
    out.amplitude_count = amplitudes;
    return out;
  };
  // Generic native: one stream per 2^16-amplitude chunk, not per block.
  CHECK(retained_native_streams(meta(kCodecNative, 1u << 16)) == 1);
  CHECK(retained_native_streams(meta(kCodecNative, 1u << 17)) == 2);
  CHECK(retained_native_streams(meta(kCodecNative, 1u << 18)) == 4);
  // Template and real packets are single streams.
  CHECK(retained_native_streams(meta(kCodecTemplate, 1u << 16)) == 1);
  CHECK(retained_native_streams(meta(kCodecReal, 1u << 16)) == 1);
  // Raw, zero and alias packets retain no native stream.
  CHECK(retained_native_streams(meta(kCodecRaw, 1u << 16)) == 0);
  CHECK(retained_native_streams(meta(kCodecZero, 1u << 16)) == 0);
  CHECK(retained_native_streams(meta(kCodecOrbitAlias, 1u << 16)) == 0);
}
