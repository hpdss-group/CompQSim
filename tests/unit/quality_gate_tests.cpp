#include <catch2/catch_test_macros.hpp>

#include "runtime/quality_gate.hpp"

using compqsim::QualityChoice;
using compqsim::QualityGateInputs;
using compqsim::decide_quality_gate;

TEST_CASE("quality gate keeps exact and raw acceptance unchanged",
          "[runtime][quality-gate]") {
  QualityGateInputs in;
  in.proposal_exact = true;
  in.raw_accepted = false;
  auto out = decide_quality_gate(in);
  CHECK_FALSE(out.locally_accepted);
  CHECK(out.choice == QualityChoice::kRaw);
  in.proposal_exact = false;
  in.raw_accepted = true;
  out = decide_quality_gate(in);
  CHECK(out.locally_accepted);
  CHECK(out.choice == QualityChoice::kRaw);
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
  CHECK(out.choice == QualityChoice::kCompensated);

  in.response_proposal_compensated = true;
  in.corrected_accepted = false;
  out = decide_quality_gate(in);
  CHECK_FALSE(out.locally_accepted);
  CHECK(out.choice == QualityChoice::kCompensated);  // caller applies the measured gain

  in = {};
  in.proposal_exact = false;
  in.response_proposal_compensated = true;
  in.can_use_raw_after_invalid_compensation = true;
  in.raw_accepted = true;
  out = decide_quality_gate(in);
  CHECK(out.choice == QualityChoice::kRawAfterInvalid);
  CHECK(out.locally_accepted);

  in.can_use_raw_after_invalid_compensation = false;
  out = decide_quality_gate(in);
  CHECK_FALSE(out.locally_accepted);
  CHECK(out.choice == QualityChoice::kInvalid);
}
