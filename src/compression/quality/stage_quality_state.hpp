// Host-owned stage-quality slice state for the HIP execution context.
//
// This state has no device or budget-ledger dependencies: HipExecutionContext
// owns the ledger, structure counters and gate fences, while this class owns
// the held-block geometry, group binding, written markers and retained
// quality buffers. Stage admission checks dense buffers or sparse descriptors
// up front. Only unbounded trials allocate sparse group buffers on demand.
#pragma once

#include <algorithm>
#include <array>
#include <complex>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compression/error_control.hpp"
#include "compression/quality/moments.hpp"
#include "core/schedule_math.hpp"

namespace compqsim {

// Logical coverage is checked before handoff. Only a certified all-Zero group
// may lack physical records. Iterate in local ordinal order for both passes.
class StageQualityRecords {
 public:
  StageQualityRecords() = default;
  explicit StageQualityRecords(std::vector<compression::BlockQuality>&& dense)
      : count_(dense.size()), dense_(std::move(dense)) {}

  std::size_t size() const noexcept { return count_; }

  std::uint64_t host_bytes() const noexcept {
    return dense_.capacity() * sizeof(compression::BlockQuality) +
           groups_.capacity() * sizeof(Group) + allocated_;
  }

  using Sums = std::array<double, 7>;

  // Only an ordered prefix can be compacted. Append any unsealed suffix
  // in ordinal order with the same per-slot additions as the original pass.
  Sums local_sums() const {
    auto sums = prefix_sums_;
    sums[6] = double(count_);
    for (const auto& q : dense_) add(sums, q.moments);
    for (const auto& group : groups_)
      for (const auto& q : group.values) add(sums, q.moments);
    return sums;
  }

  double residual_sum(std::complex<double> projection,
                      const compression::NumericBound& bound) const {
    double residual = 0.;
    for (const auto& q : dense_)
      residual += compression::corrected_residual(q, projection, bound);
    for (const auto& group : groups_) {
      for (const auto& q : group.residuals) residual += q.corrected(projection, bound);
      for (const auto& q : group.values)
        residual += compression::corrected_residual(q, projection, bound);
    }
    return residual;
  }

  template <class F> void for_each_stored(F&& visit) const {
    require_full_records();
    for (const auto& q : dense_) visit(q);
    for (const auto& group : groups_)
      for (const auto& q : group.values) visit(q);
  }

  // Preserve direct context callers' dense, indexable view.
  std::vector<compression::BlockQuality> materialize() && {
    require_full_records();
    if (groups_.empty()) return std::move(dense_);
    std::vector<compression::BlockQuality> result(count_);
    const auto width = count_ / groups_.size();
    for (std::size_t i = 0; i < groups_.size(); ++i) {
      const auto& values = groups_[i].values;
      std::copy(values.begin(), values.end(), result.begin() + i * width);
    }
    return result;
  }

 private:
  friend class StageQualityState;
  static void add(Sums& sums, const compression::QualityMoments& m) noexcept {
    sums[0] += m.n;
    sums[1] += m.o;
    sums[2] += m.d_re;
    sums[3] += m.d_im;
    sums[4] += m.e;
    sums[5] += double(m.nonfinite != 0);
  }

  void require_full_records() const {
    if (compacted_)
      throw std::logic_error("compqsim: full records requested from reduction-only stage");
  }

  // Invalid discarded moments must still invalidate the residual, even
  // if adding other groups would hide a negative individual norm.
  struct ResidualRecord {
    double n;
    std::complex<double> projection;
    double residual;
    std::complex<double> overlap;

    explicit ResidualRecord(const compression::BlockQuality& q)
        : n(compression::valid_quality_moments(q.moments)
                ? q.moments.n
                : std::numeric_limits<double>::quiet_NaN()),
          projection(q.projection),
          residual(q.residual),
          overlap(q.residual_overlap) {}

    double corrected(std::complex<double> p, const compression::NumericBound& bound) const {
      compression::BlockQuality q{};
      q.moments.n = n;
      q.projection = projection;
      q.residual = residual;
      q.residual_overlap = overlap;
      return compression::corrected_residual(q, p, bound);
    }
  };
  static_assert(sizeof(ResidualRecord) == 48, "ResidualRecord must be 48 bytes");

  struct Group {
    std::vector<compression::BlockQuality> values;
    std::vector<std::uint8_t> written;
    std::vector<ResidualRecord> residuals;
    bool skipped = false;

    std::uint64_t values_bytes() const noexcept {
      return values.capacity() * sizeof(compression::BlockQuality) + written.capacity();
    }
  };
  std::size_t count_ = 0;
  std::vector<compression::BlockQuality> dense_;
  std::vector<Group> groups_;
  std::uint64_t allocated_ = 0;
  Sums prefix_sums_{};
  bool compacted_ = false;
};

class StageQualityState {
 public:
  struct StageConfig {
    std::size_t held_blocks = 0;
    std::uint64_t blocks_per_group = 0;
    int rank_count = 1;
    bool exact = true;
    // 本阶段执行几何;未设(valid()==false)时按普通调度以 rank_count 合成。
    StageSchedule schedule;
    // Sparse allocation is allowed under a quota only because begin_stage
    // reserves the simultaneous descriptor/residual/active-group bound.
    bool allow_sparse = false;
    bool reduce_only = false;
  };

  // Keep the original upfront reservation for bounded and exact trials.
  // For lossy groups, keep one descriptor per group and reserve a bound
  // that holds for every arrival order: every group may retain its full
  // records, plus one group may additionally hold residuals while it is
  // being sealed.
  template <typename RequireHostCapacity>
  void begin_stage(const StageConfig& config,
                   RequireHostCapacity&& require_host_capacity) {
    collect_quality_ = false;
    compact_ = false;
    reserved_bytes_ = 0;
    next_ordinal_ = 0;
    held_trial_blocks_ = config.held_blocks;
    stage_blocks_per_group_ = config.blocks_per_group;
    stage_rank_count_ = config.rank_count;
    schedule_ = config.schedule.valid()
        ? config.schedule
        : ordinary_stage_schedule(0, config.rank_count, ExecutorPolicy::kRoundRobin);
    group_bound_ = false;
    if (held_trial_blocks_ > records_.dense_.max_size()) {
      throw std::length_error(
          "compqsim: trial quality stage size exceeds the vector limit");
    }
    if (config.allow_sparse && !config.exact && stage_blocks_per_group_ >= 8 &&
        held_trial_blocks_ / stage_blocks_per_group_ >= 2 &&
        held_trial_blocks_ % stage_blocks_per_group_ == 0) {
      const auto groups = held_trial_blocks_ / stage_blocks_per_group_;
      const bool compact_possible = config.reduce_only && groups >= 4;
      const auto checked_product = [](std::uint64_t a, std::uint64_t b) {
        if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a)
          throw std::length_error("compqsim: trial quality reservation overflows");
        return a * b;
      };
      const auto checked_add = [](std::uint64_t a, std::uint64_t b) {
        if (b > std::numeric_limits<std::uint64_t>::max() - a)
          throw std::length_error("compqsim: trial quality reservation overflows");
        return a + b;
      };
      const std::uint64_t residual_bytes =
          sizeof(StageQualityRecords::ResidualRecord);
      // finish_group() disables compaction permanently on the first
      // out-of-order arrival, after which every remaining group retains
      // full records. The only order-independent bound is therefore the
      // full-record retention for all held blocks plus the residual array
      // of the one group that may be sealing at the same time.
      const std::uint64_t retained_per_block = sizeof(compression::BlockQuality) + 1;
      const std::uint64_t active_bytes =
          compact_possible
              ? checked_product(stage_blocks_per_group_, residual_bytes)
              : 0;
      const std::uint64_t reserve =
          checked_add(checked_add(checked_product(groups, sizeof(StageQualityRecords::Group)),
                                  checked_product(held_trial_blocks_, retained_per_block)),
                      active_bytes);
      reserved_bytes_ = reserve;
      require_host_capacity(reserve);
      records_ = {};
      records_.count_ = held_trial_blocks_;
      records_.groups_.resize(groups);
      compact_ = compact_possible;
      // The sparse path does not use the dense written bitmap. Release any
      // capacity retained from a previous exact/dense stage instead of
      // letting it leak into this stage's host_bytes() outside the reserve.
      std::vector<std::uint8_t>().swap(quality_written_);
      exact_trial_ = false;
      collect_quality_ = true;
      return;
    }
    if (!records_.groups_.empty()) records_ = {};
    records_.count_ = held_trial_blocks_;
    // Per-array charging: retained capacity charges zero; growth charges the
    // complete new buffer because assign keeps old and new storage alive at
    // the allocation peak.
    const auto charge = [](std::size_t capacity, std::size_t held,
                           std::size_t elem) {
      return capacity < held ? std::uint64_t(held) * elem : std::uint64_t{0};
    };
    const std::uint64_t additional =
        charge(records_.dense_.capacity(), held_trial_blocks_,
               sizeof(compression::BlockQuality)) +
        charge(quality_written_.capacity(), held_trial_blocks_,
               sizeof(std::uint8_t));
    if (additional) require_host_capacity(additional);
    records_.dense_.assign(held_trial_blocks_, compression::BlockQuality{});
    quality_written_.assign(held_trial_blocks_, std::uint8_t{0});
    reserved_bytes_ = host_bytes();
    exact_trial_ = config.exact;
    collect_quality_ = true;
  }

  std::uint64_t reserved_bytes() const noexcept { return reserved_bytes_; }

  void set_seal_peak_hook(std::function<void()> hook) { seal_peak_hook_ = std::move(hook); }

  bool collecting() const noexcept { return collect_quality_; }
  bool exact() const noexcept { return exact_trial_; }
  bool bound() const noexcept { return group_bound_; }
  std::uint64_t blocks_per_group() const noexcept {
    return stage_blocks_per_group_;
  }

  std::uint64_t host_bytes() const noexcept {
    return records_.host_bytes() +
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
    const auto ordinal = schedule_.local_ordinal(group);
    if (ordinal >= held_trial_blocks_ / stage_blocks_per_group_) {
      throw std::logic_error("compqsim: group quality slice outside held blocks");
    }
    if (records_.groups_.empty()) {
      const auto begin = ordinal * stage_blocks_per_group_;
      bound_data_ = records_.dense_.data() + begin;
      bound_written_ = quality_written_.data() + begin;
    } else {
      auto& page = allocate_group(ordinal);
      bound_data_ = page.values.data();
      bound_written_ = page.written.data();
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
    for (std::uint64_t i = 0; i < stage_blocks_per_group_; ++i) {
      if (!bound_written_[i]) {
        throw std::logic_error(incomplete);
      }
    }
  }

  // Clears only the active binding; written markers stay set (abort-only,
  // no same-stage group retry guarantee).
  void clear_group_binding() noexcept { group_bound_ = false; }

  // Called after orbit finalization. Paired owners have already copied
  // their quality snapshot; a later mate never writes back into this slice.
  void finish_group() {
    require_bound_slice_written("compqsim: group quality not fully written");
    if (compact_) {
      const auto ordinal = schedule_.local_ordinal(bound_group_);
      if (ordinal != next_ordinal_) {
        compact_ = false;  // Preserve original reduction order for the suffix.
      } else {
        auto& page = records_.groups_[ordinal];
        page.residuals.reserve(page.values.size());
        for (const auto& q : page.values) {
          StageQualityRecords::add(records_.prefix_sums_, q.moments);
          page.residuals.emplace_back(q);
        }
        // Both arrays are live here. Count the residuals before releasing
        // the old arrays so host_bytes() reports the conversion peak.
        records_.allocated_ +=
            page.residuals.capacity() * sizeof(StageQualityRecords::ResidualRecord);
        if (seal_peak_hook_) seal_peak_hook_();
        records_.allocated_ -= page.values_bytes();
        std::vector<compression::BlockQuality>().swap(page.values);
        std::vector<std::uint8_t>().swap(page.written);
        records_.compacted_ = true;
        ++next_ordinal_;
      }
    }
    clear_group_binding();
  }

  void write_bound(std::uint64_t rank, const compression::BlockQuality& quality) {
    if (!group_bound_ || rank >= stage_blocks_per_group_)
      throw std::logic_error("compqsim: trial quality offset outside held blocks");
    mark_written(bound_written_[rank]);
    bound_data_[rank] = quality;
  }

  compression::BlockQuality* bound_slice_data() noexcept {
    return group_bound_ ? bound_data_ : nullptr;
  }

  void write_zero(std::uint64_t group, std::size_t count) {
    if (!collect_quality_ || exact_trial_ || stage_rank_count_ < 1 ||
        count > stage_blocks_per_group_) {
      throw std::logic_error(
          "compqsim: skipped Zero quality is outside the active lossy trial");
    }
    if (!count) return;
    const auto ordinal = schedule_.local_ordinal(group);
    if (ordinal >= held_trial_blocks_ / stage_blocks_per_group_)
      throw std::logic_error("compqsim: trial quality offset outside held blocks");
    std::uint8_t* flags;
    if (records_.groups_.empty()) {
      flags = quality_written_.data() + ordinal * stage_blocks_per_group_;
    } else {
      auto& page = records_.groups_[ordinal];
      if (count == stage_blocks_per_group_ && page.values.empty() &&
          page.residuals.empty() && !page.skipped) {
        page.skipped = true;
        if (compact_ && ordinal == next_ordinal_) ++next_ordinal_;
        return;
      }
      flags = allocate_group(ordinal).written.data();
    }
    // Unwritten slots are value-initialized at allocation.
    for (std::size_t i = 0; i < count; ++i) mark_written(flags[i]);
  }

  compression::unified_window::Moments bound_moments(
      std::uint64_t first_slot, std::size_t count) const {
    if (!group_bound_) {
      throw std::logic_error("unified window statistics missing");
    }
    if (first_slot > stage_blocks_per_group_ || count > stage_blocks_per_group_ - first_slot) {
      throw std::logic_error("unified window statistics missing");
    }
    compression::unified_window::Moments moments;
    for (std::uint64_t i = first_slot; i < first_slot + count; ++i) {
      moments.add(bound_data_[i].moments);
    }
    return moments;
  }

  std::vector<compression::BlockQuality> take() {
    return take_for_reduction().materialize();
  }

  StageQualityRecords take_for_reduction() {
    if (group_bound_) {
      throw std::logic_error("compqsim: trial quality taken with an active group");
    }
    std::size_t written = 0;
    for (const auto flag : quality_written_) written += flag;
    for (const auto& group : records_.groups_) {
      if (group.skipped) written += stage_blocks_per_group_;
      else if (!group.residuals.empty()) written += group.residuals.size();
      else for (const auto flag : group.written) written += flag;
    }
    if (written != held_trial_blocks_) {
      throw std::logic_error("compqsim: trial quality incomplete");
    }
    auto result = std::move(records_);
    records_ = {};
    // Ownership of the whole stage moves to the result. Release the marker
    // capacity too, so the next stage starts from a known empty state and
    // its reservation covers every byte it will retain.
    std::vector<std::uint8_t>().swap(quality_written_);
    reserved_bytes_ = 0;
    collect_quality_ = false;
    held_trial_blocks_ = 0;
    return result;
  }

 private:
  StageQualityRecords::Group& allocate_group(std::size_t ordinal) {
    auto& group = records_.groups_[ordinal];
    if (group.skipped || !group.residuals.empty())
      throw std::logic_error("compqsim: trial quality written twice");
    if (group.values.empty()) {
      StageQualityRecords::Group candidate;
      candidate.values.resize(stage_blocks_per_group_);
      candidate.written.resize(stage_blocks_per_group_);
      records_.allocated_ += candidate.values_bytes();
      group = std::move(candidate);
    }
    return group;
  }

  static void mark_written(std::uint8_t& flag) {
    if (flag) throw std::logic_error("compqsim: trial quality written twice");
    flag = 1;
  }

  bool compact_ = false;
  std::function<void()> seal_peak_hook_;
  std::uint64_t reserved_bytes_ = 0;
  std::uint64_t next_ordinal_ = 0;
  StageSchedule schedule_;
  bool collect_quality_ = false;
  bool exact_trial_ = false;
  std::size_t held_trial_blocks_ = 0;
  std::uint64_t stage_blocks_per_group_ = 0;
  int stage_rank_count_ = 1;
  StageQualityRecords records_;
  std::vector<std::uint8_t> quality_written_;
  bool group_bound_ = false;
  std::uint64_t bound_group_ = 0;
  compression::BlockQuality* bound_data_ = nullptr;
  std::uint8_t* bound_written_ = nullptr;
};

}  // namespace compqsim
