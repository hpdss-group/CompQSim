// Host-owned stage-quality slice state for the HIP execution context.
//
// This state has no device or budget-ledger dependencies: HipExecutionContext
// owns the ledger, structure counters and gate fences, while this class owns
// the held-block geometry, group binding, written markers and retained
// quality buffers. Host-capacity admission is injected at stage begin so the
// charge is evaluated before either buffer is assigned.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compression/error_control.hpp"
#include "compression/quality/moments.hpp"
#include "core/schedule_math.hpp"

namespace compqsim {

class StageQualityState {
 public:
  struct StageConfig {
    std::size_t held_blocks = 0;
    std::uint64_t blocks_per_group = 0;
    int rank_count = 1;
    bool exact = true;
    // 本阶段执行几何;未设(valid()==false)时按普通调度以 rank_count 合成。
    StageSchedule schedule;
  };

  // Mirrors the former inline sequence in begin_compression_stage: geometry
  // is installed and collection is disabled first, capacity is charged from
  // the retained buffers, then both buffers are assigned and collection is
  // enabled last.
  template <typename RequireHostCapacity>
  void begin_stage(const StageConfig& config,
                   RequireHostCapacity&& require_host_capacity) {
    collect_quality_ = false;
    held_trial_blocks_ = config.held_blocks;
    stage_blocks_per_group_ = config.blocks_per_group;
    stage_rank_count_ = config.rank_count;
    schedule_ = config.schedule.valid()
        ? config.schedule
        : ordinary_stage_schedule(0, config.rank_count, ExecutorPolicy::kRoundRobin);
    group_bound_ = false;
    if (held_trial_blocks_ > trial_quality_.max_size()) {
      throw std::length_error(
          "compqsim: trial quality stage size exceeds the vector limit");
    }
    // Per-array charging: retained capacity charges zero; growth charges the
    // complete new buffer because assign keeps old and new storage alive at
    // the allocation peak.
    const auto charge = [](std::size_t capacity, std::size_t held,
                           std::size_t elem) {
      return capacity < held ? std::uint64_t(held) * elem : std::uint64_t{0};
    };
    const std::uint64_t additional =
        charge(trial_quality_.capacity(), held_trial_blocks_,
               sizeof(compression::BlockQuality)) +
        charge(quality_written_.capacity(), held_trial_blocks_,
               sizeof(std::uint8_t));
    if (additional) require_host_capacity(additional);
    trial_quality_.assign(held_trial_blocks_, compression::BlockQuality{});
    quality_written_.assign(held_trial_blocks_, std::uint8_t{0});
    exact_trial_ = config.exact;
    collect_quality_ = true;
  }

  bool collecting() const noexcept { return collect_quality_; }
  bool exact() const noexcept { return exact_trial_; }
  bool bound() const noexcept { return group_bound_; }
  std::uint64_t blocks_per_group() const noexcept {
    return stage_blocks_per_group_;
  }

  std::uint64_t host_bytes() const noexcept {
    return std::uint64_t(trial_quality_.capacity()) *
               sizeof(compression::BlockQuality) +
           std::uint64_t(quality_written_.capacity()) * sizeof(std::uint8_t);
  }

  // Returns false only when no stage is collecting. The execution context
  // opens its budget-ledger group after a successful bind.
  bool begin_group(std::uint64_t group) {
    if (!collect_quality_) return false;
    if (group_bound_) {
      throw std::logic_error("compqsim: group quality binding already active");
    }
    if (stage_rank_count_ < 1 || stage_blocks_per_group_ == 0) {
      throw std::logic_error("compqsim: group quality geometry missing");
    }
    bound_slice_begin_ =
        schedule_.local_ordinal(group) * stage_blocks_per_group_;
    if (bound_slice_begin_ + stage_blocks_per_group_ > held_trial_blocks_) {
      throw std::logic_error("compqsim: group quality slice outside held blocks");
    }
    bound_group_ = group;
    group_bound_ = true;
    return true;
  }

  void require_certified(const char* what) const {
    if (!collect_quality_ || exact_trial_) throw std::logic_error(what);
  }

  void require_encode_slot(std::uint64_t rank) const {
    if (!collect_quality_) return;
    if (!group_bound_) {
      throw std::logic_error("compqsim: encode without bound group quality");
    }
    if (rank >= stage_blocks_per_group_) {
      throw std::logic_error("compqsim: encode slot outside bound group");
    }
  }

  void require_finalize_slice(std::uint64_t group,
                              std::size_t outputs_count) const {
    if (!group_bound_ || bound_group_ != group ||
        outputs_count != stage_blocks_per_group_) {
      throw std::logic_error("compqsim: alias finalize slice mismatch");
    }
    require_bound_slice_written(
        "compqsim: alias finalize before group quality complete");
  }

  void require_bound_slice_written(const char* incomplete) const {
    if (!group_bound_) {
      throw std::logic_error(
          "compqsim: alias finalize without bound group quality");
    }
    for (std::uint64_t i = bound_slice_begin_;
         i < bound_slice_begin_ + stage_blocks_per_group_; ++i) {
      if (!quality_written_[static_cast<std::size_t>(i)]) {
        throw std::logic_error(incomplete);
      }
    }
  }

  // Clears only the active binding; written markers stay set (abort-only,
  // no same-stage group retry guarantee).
  void clear_group_binding() noexcept { group_bound_ = false; }

  void write_bound(std::uint64_t rank, const compression::BlockQuality& quality) {
    write_at(static_cast<std::size_t>(bound_slice_begin_ + rank), quality);
  }

  compression::BlockQuality* bound_slice_data() noexcept {
    return group_bound_ ? trial_quality_.data() + bound_slice_begin_ : nullptr;
  }

  void write_zero(std::uint64_t group, std::size_t count) {
    if (!collect_quality_ || exact_trial_ || stage_rank_count_ < 1 ||
        count > stage_blocks_per_group_) {
      throw std::logic_error(
          "compqsim: skipped Zero quality is outside the active lossy trial");
    }
    const std::uint64_t begin =
        schedule_.local_ordinal(group) * stage_blocks_per_group_;
    for (std::size_t i = 0; i < count; ++i) {
      write_at(static_cast<std::size_t>(begin + i), compression::BlockQuality{});
    }
  }

  compression::unified_window::Moments bound_moments(
      std::uint64_t first_slot, std::size_t count) const {
    if (!group_bound_) {
      throw std::logic_error("unified window statistics missing");
    }
    const auto begin = bound_slice_begin_ + first_slot;
    if (begin + count > held_trial_blocks_) {
      throw std::logic_error("unified window statistics missing");
    }
    compression::unified_window::Moments moments;
    for (std::uint64_t i = begin; i < begin + count; ++i) {
      moments.add(trial_quality_[static_cast<std::size_t>(i)].moments);
    }
    return moments;
  }

  std::vector<compression::BlockQuality> take() {
    if (group_bound_) {
      throw std::logic_error("compqsim: trial quality taken with an active group");
    }
    std::size_t written = 0;
    for (const auto flag : quality_written_) written += flag;
    if (written != held_trial_blocks_) {
      throw std::logic_error("compqsim: trial quality incomplete");
    }
    auto result = std::move(trial_quality_);
    trial_quality_ = {};
    quality_written_ = {};
    collect_quality_ = false;
    held_trial_blocks_ = 0;
    return result;
  }

 private:
  void write_at(std::size_t offset, const compression::BlockQuality& quality) {
    if (offset >= held_trial_blocks_) {
      throw std::logic_error("compqsim: trial quality offset outside held blocks");
    }
    if (quality_written_[offset]) {
      throw std::logic_error("compqsim: trial quality written twice");
    }
    quality_written_[offset] = std::uint8_t{1};
    trial_quality_[offset] = quality;
  }

  StageSchedule schedule_;
  bool collect_quality_ = false;
  bool exact_trial_ = false;
  std::size_t held_trial_blocks_ = 0;
  std::uint64_t stage_blocks_per_group_ = 0;
  int stage_rank_count_ = 1;
  std::vector<compression::BlockQuality> trial_quality_;
  std::vector<std::uint8_t> quality_written_;
  bool group_bound_ = false;
  std::uint64_t bound_group_ = 0;
  std::uint64_t bound_slice_begin_ = 0;
};

}  // namespace compqsim
