#include "runtime/window_admission.hpp"

namespace compqsim {

std::size_t longest_admissible_prefix(const std::vector<std::uint64_t>& cand,
                                      std::uint64_t budget_bytes) {
  if (budget_bytes == 0) {
    return cand.size();  // 不限预算
  }
  std::uint64_t used = 0;
  std::size_t prefix = 0;
  for (const std::uint64_t demand : cand) {
    if (used + demand > budget_bytes) {
      break;
    }
    used += demand;
    ++prefix;
  }
  return prefix;
}

bool admission_participates(std::size_t window_host_budget_mb,
                            std::size_t host_memory_budget_mb, bool contract_checks) {
  return window_host_budget_mb != 0 || host_memory_budget_mb != 0 || contract_checks;
}

}  // namespace compqsim
