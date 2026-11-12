// Per-stage transaction state: the immutable stage source remains outside;
// this object owns the optional accepted incumbent, the best probe candidate,
// and the terminal accounting. Moving this state out of the window loop keeps
// commit/reject lifetime rules reviewable without changing execution order.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

#include "compression/error_control.hpp"
#include "runtime/tail_search.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

class StageTransaction {
 public:
  bool accepted() const noexcept { return accepted_; }
  bool has_best() const noexcept { return best_ != nullptr; }
  double accepted_bound() const noexcept { return accepted_max_bound_; }
  std::uint64_t accepted_storage_bytes() const noexcept { return accepted_storage_bytes_; }

  // Search bookkeeping (tail exploration only).
  unsigned search_probe() const noexcept { return search_probe_; }
  void advance_search_probe() noexcept { ++search_probe_; }
  double rejected_tail_factor() const noexcept { return rejected_tail_factor_; }
  void set_rejected_tail_factor(double factor) noexcept { rejected_tail_factor_ = factor; }

  double base_factor() const noexcept { return base_factor_; }
  double best_factor() const noexcept { return best_factor_; }
  std::uint64_t best_bytes() const noexcept { return best_bytes_; }
  std::size_t best_trial() const noexcept { return best_trial_; }
  const compression::StageQuality& best_quality() const noexcept { return best_quality_; }

  // Step the tail search: offer the current attempt, then choose the next
  // probe from the updated incumbent. The decision is returned by the same
  // operation that updates the incumbent, so callers cannot select the next
  // factor before the first accepted candidate is recorded.
  TailProbeDecision consider_probe(bool accepted,
                                   std::unique_ptr<CompressedState>& candidate,
                                   const compression::StageQuality& quality,
                                   double factor, double bound,
                                   std::uint64_t stored_bytes,
                                   std::size_t trial_index,
                                   std::uint64_t raw_bytes,
                                   double initial_abs_bound) {
    consider(accepted, candidate, quality, factor, bound, stored_bytes, trial_index);
    return next_tail_probe(search_probe_, best_bytes_, raw_bytes,
                           rejected_tail_factor_, base_factor_, initial_abs_bound);
  }

  // Commit the retained best probe into the stage source. The controller must
  // already have been retargeted to best_factor(); the caller records the
  // accepted trial after this swap.
  void commit_best(CompressedState& stage_state) {
    if (!best_) throw std::logic_error("compqsim: no stage incumbent to commit");
    std::swap(stage_state, *best_);
    best_.reset();
    accepted_ = true;
    accepted_max_bound_ = best_bound_;
    accepted_storage_bytes_ = best_bytes_;
  }

  // Record an attempt whose state was already committed by the caller
  // (ordinary acceptance or exact/Raw). Unlike commit_best this does not move
  // any retained candidate.
  void record_accepted(double max_bound, std::uint64_t stored_bytes) noexcept {
    accepted_ = true;
    accepted_max_bound_ = max_bound;
    accepted_storage_bytes_ = stored_bytes;
  }

 private:
  // Consider the current accepted probe. Moves the candidate only when it
  // becomes the new incumbent; otherwise the caller keeps it for the normal
  // commit/reject path.
  bool consider(bool accepted, std::unique_ptr<CompressedState>& candidate,
                const compression::StageQuality& quality, double factor,
                double bound, std::uint64_t stored_bytes, std::size_t trial_index) {
    if (!accepted || (best_ && stored_bytes >= best_bytes_)) return false;
    if (!best_) base_factor_ = factor;
    best_ = std::move(candidate);
    best_quality_ = quality;
    best_factor_ = factor;
    best_bound_ = bound;
    best_bytes_ = stored_bytes;
    best_trial_ = trial_index;
    return true;
  }

  bool accepted_ = false;
  double accepted_max_bound_ = 0.0;
  std::uint64_t accepted_storage_bytes_ = 0;

  std::unique_ptr<CompressedState> best_;
  compression::StageQuality best_quality_;
  double best_factor_ = 0.0;
  double best_bound_ = 0.0;
  double base_factor_ = 0.0;
  std::uint64_t best_bytes_ = 0;
  std::size_t best_trial_ = 0;

  unsigned search_probe_ = 0;
  double rejected_tail_factor_ = 0.0;
};

}  // namespace compqsim
