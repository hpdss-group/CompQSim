#include "runtime/window_admission.hpp"

namespace compqsim {

std::size_t longest_admissible_prefix(const std::vector<GroupFootprint>& cand,
                                      std::uint64_t budget_bytes) {
  if (budget_bytes == 0) {
    return cand.size();  // 不限预算
  }
  std::uint64_t used = 0;
  std::size_t prefix = 0;
  for (const GroupFootprint& foot : cand) {
    if (used + foot.local_io_bytes > budget_bytes) {
      break;
    }
    used += foot.local_io_bytes;
    ++prefix;
  }
  return prefix;
}

}  // namespace compqsim
