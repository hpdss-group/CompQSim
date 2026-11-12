// Pure tail-probe decision. The window loop supplies already measured state;
// the coordinator keeps the root_decision collective and controller updates.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace compqsim {

struct TailSearchInputs {
  bool proposal_exact = true;
  bool probe_tail = false;
  bool accepted = false;
  bool room_for_probe = false;
  bool has_best = false;
  std::uint64_t best_bytes = 0;
  std::uint64_t raw_bytes = 0;
  unsigned search_probe = 0;
  double rejected_tail_factor = 0.0;
  double base_factor = 0.0;
  double initial_abs_bound = 0.0;
};

struct TailSearchDecision {
  bool searching = false;
  bool continue_search = false;
  double next_factor = 0.0;
};

inline TailSearchDecision decide_tail_search(const TailSearchInputs& in) {
  TailSearchDecision out;
  out.searching = !in.proposal_exact && in.probe_tail && (in.has_best || in.room_for_probe);
  if (!out.searching) return out;

  out.next_factor = in.base_factor * 1.18;
  if (in.rejected_tail_factor > 0.0 && out.next_factor >= in.rejected_tail_factor) {
    // Preserve the 1.18x proposal while it stays below a rejection; otherwise
    // stay within the measured bracket without testing its failed endpoint.
    out.next_factor = in.rejected_tail_factor > in.base_factor
        ? std::min(out.next_factor, in.base_factor +
                    .5 * (in.rejected_tail_factor - in.base_factor))
        : in.base_factor;
  }
  const bool finite_absolute =
      std::isfinite(in.initial_abs_bound * (out.next_factor / 1.5));
  out.continue_search = in.search_probe < 1u &&
      in.best_bytes >= .005 * in.raw_bytes && std::isfinite(out.next_factor) &&
      out.next_factor > in.base_factor && finite_absolute;
  return out;
}

}  // namespace compqsim
