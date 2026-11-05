// Exact runtime fixtures share the same device and block/group setup.
#pragma once
#include <cstddef>
#include "compqsim/options.hpp"

namespace compqsim::test {
inline Options runtime_options(std::size_t b, std::size_t g) {
  Options options;
  options.device_id = 0;
  options.codec = "raw";
  options.block_qubits = b;
  options.group_qubits = g;
  return options;
}
}  // namespace compqsim::test
