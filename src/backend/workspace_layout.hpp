#pragma once

#include "compqsim/options.hpp"

namespace compqsim {

// Internal HIP storage choice; the packet layout and public state ABI are separate.
enum class WorkspaceLayout { kAoS, kSoA };

inline WorkspaceLayout workspace_layout_for_options(const Options& options) noexcept {
  return options.codec == "pfpl_raw" &&
      options.error_control == ErrorControl::kFidelity &&
      options.fidelity_proposal == FidelityProposal::kAbsolute &&
      options.fidelity_predictor == FidelityPredictor::kCalibrated &&
      options.fidelity_layout == FidelityLayout::kPlanar
      ? WorkspaceLayout::kSoA : WorkspaceLayout::kAoS;
}

inline const char* workspace_layout_name(WorkspaceLayout layout) noexcept {
  return layout == WorkspaceLayout::kSoA ? "soa" : "aos";
}

}  // namespace compqsim
