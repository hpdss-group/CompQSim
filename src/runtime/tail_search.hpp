// Pure tail-probe decisions. Entry is decided from the pre-attempt incumbent
// and probe room; the next probe is chosen only after the attempt has been
// offered to the transaction, because the first accepted candidate can become
// the incumbent that the next probe advances from.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace compqsim {

struct TailProbeDecision {
  bool continue_search = false;
  double next_factor = 0.0;
};

inline bool enters_tail_search(bool proposal_exact, bool probe_tail,
                               bool has_incumbent, bool room_for_probe) {
  return !proposal_exact && probe_tail && (has_incumbent || room_for_probe);
}

// Call after the current attempt has been considered by the transaction; the
// arguments are the updated incumbent facts.
inline TailProbeDecision next_tail_probe(unsigned search_probe,
                                         std::uint64_t best_bytes,
                                         std::uint64_t raw_bytes,
                                         double rejected_tail_factor,
                                         double base_factor,
                                         double initial_abs_bound) {
  TailProbeDecision out;
  out.next_factor = base_factor * 1.18;
  if (rejected_tail_factor > 0.0 && out.next_factor >= rejected_tail_factor) {
    // Preserve the 1.18x proposal while it stays below a rejection; otherwise
    // stay within the measured bracket without testing its failed endpoint.
    out.next_factor = rejected_tail_factor > base_factor
        ? std::min(out.next_factor, base_factor +
                    .5 * (rejected_tail_factor - base_factor))
        : base_factor;
  }
  const bool finite_absolute =
      std::isfinite(initial_abs_bound * (out.next_factor / 1.5));
  out.continue_search = search_probe < 1u &&
      best_bytes >= .005 * raw_bytes && std::isfinite(out.next_factor) &&
      out.next_factor > base_factor && finite_absolute;
  return out;
}

}  // namespace compqsim
