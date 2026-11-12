// Shared HIP error translation for backend components. Kept header-only so
// small resource owners do not need the execution-context translation unit.
#pragma once

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

namespace compqsim {

inline void hip_check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

}  // namespace compqsim
