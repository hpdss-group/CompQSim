// Pure quality-acceptance gate: given measured candidate acceptance and the
// compensated-response availability, decide which quality ledger the caller
// should use. Terminal-gain retargeting and controller ledger updates stay in
// the stage loop.
#pragma once

namespace compqsim {

struct QualityGateInputs {
  bool proposal_exact = true;
  bool compensated_valid = false;
  bool raw_accepted = false;
  bool corrected_accepted = false;
  bool response_proposal_compensated = false;
  bool can_use_raw_after_invalid_compensation = false;
};

struct QualityGateDecision {
  bool locally_accepted = false;
  bool corrected_accepted = false;
  bool norm_gain_active = false;
  bool invalid_compensation_raw_fallback = false;
  bool use_compensated_quality = false;
  bool invalidate_quality = false;
};

inline QualityGateDecision decide_quality_gate(const QualityGateInputs& in) {
  QualityGateDecision out;
  out.locally_accepted = in.raw_accepted;
  out.corrected_accepted = in.corrected_accepted;
  if (in.proposal_exact) return out;

  if (in.compensated_valid) {
    if (in.response_proposal_compensated ||
        (!in.raw_accepted && in.corrected_accepted)) {
      out.norm_gain_active = true;
      out.locally_accepted = in.corrected_accepted;
      out.use_compensated_quality = true;
    }
  } else if (in.response_proposal_compensated) {
    if (in.can_use_raw_after_invalid_compensation) {
      out.invalid_compensation_raw_fallback = true;
      out.locally_accepted = in.raw_accepted;
    } else {
      out.locally_accepted = false;
      out.invalidate_quality = true;
    }
  }
  return out;
}

}  // namespace compqsim
