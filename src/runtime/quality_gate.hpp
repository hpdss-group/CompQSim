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

enum class QualityChoice {
  kRaw,             // keep the raw ledger (exact, or compensated not applicable)
  kCompensated,     // use the compensated gain/quality
  kRawAfterInvalid, // compensated response invalid; fall back to raw
  kInvalid,         // compensated response invalid and raw is not eligible
};

struct QualityGateDecision {
  bool locally_accepted = false;
  QualityChoice choice = QualityChoice::kRaw;
};

inline QualityGateDecision decide_quality_gate(const QualityGateInputs& in) {
  QualityGateDecision out;
  out.locally_accepted = in.raw_accepted;
  if (in.proposal_exact) return out;

  if (in.compensated_valid) {
    if (in.response_proposal_compensated ||
        (!in.raw_accepted && in.corrected_accepted)) {
      out.locally_accepted = in.corrected_accepted;
      out.choice = QualityChoice::kCompensated;
    }
  } else if (in.response_proposal_compensated) {
    if (in.can_use_raw_after_invalid_compensation) {
      out.locally_accepted = in.raw_accepted;
      out.choice = QualityChoice::kRawAfterInvalid;
    } else {
      out.locally_accepted = false;
      out.choice = QualityChoice::kInvalid;
    }
  }
  return out;
}

}  // namespace compqsim
