#pragma once

#include "compqsim/options.hpp"

namespace compqsim {

// Internal HIP storage choice; the packet layout and public state ABI are separate.
enum class WorkspaceLayout { kAoS, kSoA };

inline WorkspaceLayout workspace_layout_for_options(const Options& options) noexcept {
  return options.codec != "raw" && options.fidelity_layout == FidelityLayout::kPlanar
      ? WorkspaceLayout::kSoA : WorkspaceLayout::kAoS;
}

}  // namespace compqsim
