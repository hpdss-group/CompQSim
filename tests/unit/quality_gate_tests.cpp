#include <catch2/catch_test_macros.hpp>

#include "runtime/quality_gate.hpp"

using compqsim::QualityGateInputs;
using compqsim::decide_quality_gate;

TEST_CASE("quality gate keeps exact and raw acceptance unchanged",
          "[runtime][quality-gate]") {
  QualityGateInputs in;
  in.proposal_exact = true;
  in.raw_accepted = false;
  CHECK_FALSE(decide_quality_gate(in).locally_accepted);
  in.proposal_exact = false;
  in.raw_accepted = true;
  CHECK(decide_quality_gate(in).locally_accepted);
}

TEST_CASE("quality gate selects compensated or raw fallback quality",
          "[runtime][quality-gate]") {
  QualityGateInputs in;
  in.proposal_exact = false;
  in.raw_accepted = false;
  in.compensated_valid = true;
  in.corrected_accepted = true;
  auto out = decide_quality_gate(in);
  CHECK(out.locally_accepted);
  CHECK(out.norm_gain_active);
  CHECK(out.use_compensated_quality);
  CHECK_FALSE(out.invalid_compensation_raw_fallback);

  in.response_proposal_compensated = true;
  in.corrected_accepted = false;
  out = decide_quality_gate(in);
  CHECK_FALSE(out.locally_accepted);
  CHECK(out.norm_gain_active);  // the caller applies the measured gain attempt
  CHECK(out.use_compensated_quality);

  in = {};
  in.proposal_exact = false;
  in.response_proposal_compensated = true;
  in.can_use_raw_after_invalid_compensation = true;
  in.raw_accepted = true;
  out = decide_quality_gate(in);
  CHECK(out.invalid_compensation_raw_fallback);
  CHECK(out.locally_accepted);
  CHECK_FALSE(out.invalidate_quality);

  in.can_use_raw_after_invalid_compensation = false;
  out = decide_quality_gate(in);
  CHECK_FALSE(out.locally_accepted);
  CHECK(out.invalidate_quality);
}
