#pragma once

#include "build_config.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <tuple>
#include <utility>
#include <vector>

#include "backend/native_plan_limits.hpp"
#include "planner/pauli_orbit_plan.hpp"
#include "compression/envelope_format.hpp"
#include "compression/stage_fidelity.hpp"
#include "planner/gate_semantics.hpp"
#include "planner/planner.hpp"
#include "runtime/distribution.hpp"
#include "runtime/packet_forecast.hpp"

namespace compqsim::schedule_cost {

// Units are full read/write passes over a 32-block group. With two banks,
// a resident successor decodes while we publish the previous output.
// A streamed/aliased successor has to load before the producer can start.
double pipeline_cost(double count, double load, double gate, double store, bool resident);

struct Cost {
  double work = 0;
  std::array<double, 2> movement{};  // estimated local host spill traffic, in batches
  double gate_passes = 0.;  // unhidden volume, before overlap discounts
  WorkspaceMode workspace = WorkspaceMode::kAuto;
  std::array<double, 2> exchange{};  // weighted inter-rank MPI traffic, in batches
  // Projected cross-node payload and headers per rank, in 16 MiB units.
  std::array<double, 2> remote{};
  std::uint8_t codec_batch_cap = 0;

  // Rank cuts by the existing throughput model. Only pay for the second
  // bank on the winning cut when the estimated overlap covers its cost.
  bool pipeline_amortized = false;
  WorkspaceMode execution_workspace() const noexcept {
    return workspace == WorkspaceMode::kPipeline && !pipeline_amortized
               ? WorkspaceMode::kSingle : workspace;
  }
};

// Measured DCU release overhead per 16 MiB, expressed in streaming passes.
// Use one charge for additional banks and for comparing different cuts.
inline constexpr double kReleasePassesPerUnit = 24.;
inline constexpr double kTransferPassesPerUnit = 20.;

inline double exposed_overlap(double serial, double pipelined, double moved) {
  return std::max(0., serial - pipelined) * std::clamp(moved, 0., 1.);
}

// A transition is useful only inside a consecutive run on this rank. Count
// all stages, including those using two logical banks after a physical fold.
struct PipelineReuse {
  double transitions = 0.;

  void observe(double active, double run, double units) noexcept {
    // 16 MiB units. At or below 32 MiB a typical group fits in a single
    // codec batch. Treat such short handoffs conservatively.
    if (units > 2. && run > 1.) transitions += active * (1. - 1. / run);
  }

  bool worthwhile(const Cost& single, const Cost& dual, double bank_units) const noexcept {
    // Never buy overlap with extra projected host traffic in either
    // the nominal or stressed model. Physical admission remains mandatory.
    for (std::size_t k = 0; k < single.movement.size(); ++k)
      if (dual.movement[k] > single.movement[k]) return false;

    // DCU calibration in the same pass units as work. Require sustained
    // reuse and charge a fixed setup cost plus a size-dependent release cost.
    constexpr double kMinTransitions = 16.;
    constexpr double kSetupPasses = 128.;
    return transitions > kMinTransitions &&
           single.work - dual.work > kSetupPasses + kReleasePassesPerUnit * bank_units;
  }
};

// A zero successor breaks prefetch. The low consecutive variable Outer
// bits determine run length. Orbit order visits the flip pivot first.
double active_run(std::uint64_t outer, std::uint64_t prior, std::uint64_t flip);

// Offline BW150 calibration, in units of a large streaming gate pass per
// 16 MiB. Shared by all ranks; never profile or select by circuit identity.
// A pinned upload/download takes ~570/440 us against ~25 us for a pass.
// Weight nominal and stressed packet densities equally, only on spill or exchange.
double price(const Cost& cost);

// Only break near ties. For small transfers the verification and permutation
// overhead can outweigh even a large percentage saving. Keep both spill
// estimates, the stress case and the allocated bank count conservative.
inline bool prefer_remote_savings(const Cost& trial, const Cost& current) {
  if (trial.execution_workspace() != current.execution_workspace() ||
      trial.remote[0] + 1. > current.remote[0] ||
      trial.remote[0] > .60 * current.remote[0] ||
      trial.remote[1] > current.remote[1] ||
      trial.exchange[0] >= current.exchange[0] ||
      trial.exchange[1] > current.exchange[1]) return false;
  for (unsigned k : {0u, 1u})
    if (trial.movement[k] > current.movement[k]) return false;
  return price(trial) <= 1.03 * price(current);
}

// A wider workspace may eliminate codec passes while doing more gate
// work on previously skipped groups. Rank it against the streamed plan
// under both nominal prices and a stress case that charges one extra
// pass per additional gate pass. This is a heuristic, not admission.
double wide_price(const Cost& trial, const Cost& streamed);

// Persistent host packets are uploaded into scratch, never counted twice
// as old resident data. Only a later stage pays the reload.
struct Residency {
  double resident = 0, on_host = 0;
  double advance(double output, double group, double room, double temporary) {
    const double peak = std::min(resident + output, std::max(resident, output) + group);
    const double upload = on_host;
    const double discarded = std::clamp(peak + temporary - room, 0., temporary);
    on_host = std::clamp(peak - room, 0., output);
    resident = output - on_host;
    return upload + on_host + discarded;
  }
};

// Round-robin ownership uses the low group bits. For 2^k ranks, matching
// these k ordered bit positions gives one independent equality per change
// (a missing high group bit is zero). Model payload as uniform over block
// addresses. For other rank counts use the uniform mixing approximation.
double moved_fraction(std::uint64_t before, std::uint64_t after, unsigned ranks);

struct MovedFractions {
  double intra = 0.;
  double inter = 0.;
};

namespace detail {

using compqsim::detail::ceil_log2_u32;
using compqsim::detail::floor_log2_u32;
using compqsim::detail::is_power_of_two_u32;

inline unsigned differing_low_bits(std::uint64_t a, std::uint64_t b, unsigned count) noexcept {
  unsigned changes = 0;
  for (unsigned i = 0; i < count; ++i) {
    if ((a & -a) != (b & -b)) ++changes;
    a &= a - 1;
    b &= b - 1;
  }
  return changes;
}

inline std::uint64_t drop_low_bits(std::uint64_t x, unsigned count) noexcept {
  for (unsigned i = 0; i < count && x != 0; ++i) x &= x - 1;
  return x;
}

inline unsigned differing_high_bits(std::uint64_t a, std::uint64_t b, unsigned count) noexcept {
  const auto next_high = [](std::uint64_t& mask) noexcept -> std::uint64_t {
    if (!mask) return 0;
    for (int bit = 63; bit >= 0; --bit) {
      const std::uint64_t v = std::uint64_t{1} << static_cast<unsigned>(bit);
      if (mask & v) {
        mask &= ~v;
        return v;
      }
    }
    return 0;
  };
  unsigned changes = 0;
  for (unsigned i = 0; i < count; ++i) {
    if (next_high(a) != next_high(b)) ++changes;
  }
  return changes;
}

inline std::uint64_t drop_high_bits(std::uint64_t x, unsigned count) noexcept {
  for (unsigned i = 0; i < count && x != 0; ++i) {
    for (int bit = 63; bit >= 0; --bit) {
      const std::uint64_t v = std::uint64_t{1} << static_cast<unsigned>(bit);
      if (x & v) {
        x &= ~v;
        break;
      }
    }
  }
  return x;
}

// Each row describes a parity of block-address bits. For an address to
// stay put all row differences must vanish together. Swapping two slots,
// for example, adds just one independent constraint, not two.
inline unsigned difference_rank(const std::vector<std::uint64_t>& a,
                                const std::vector<std::uint64_t>& b,
                                std::size_t n) noexcept {
  SupportImage::Basis basis;
  unsigned rank = 0;
  for (std::size_t i = 0; i < n; ++i) rank += basis.add(a[i] ^ b[i]);
  return rank;
}

}  // namespace detail

MovedFractions moved_fractions(std::uint64_t before, std::uint64_t after,
                                      PlacementMode before_mode,
                                      PlacementMode after_mode,
                                      unsigned ranks,
                                      const ClusterTopology* topology);

MovedFractions moved_fractions(std::uint64_t before, std::uint64_t after,
                                      bool before_hier, bool after_hier,
                                      unsigned ranks,
                                      const ClusterTopology* topology);

// Placement-aware moved fractions between two stage schedules: when both
// stages carry provable power-of-two rank-slot expressions (placement_bits
// included), the fraction is exact (1 - 2^-d over independent changes, split
// into node/local parts for homogeneous multi-node topologies); otherwise
// it falls back to the analytic mask-based moved_fractions above.
MovedFractions moved_fractions_for_schedules(
    const StateLayout& layout, const std::vector<std::uint32_t>& before_inner,
    const StageSchedule& before, const std::vector<std::uint32_t>& after_inner,
    const StageSchedule& after, unsigned ranks, const ClusterTopology* topology);

// A span determines both its minimal inner mask and the preceding mixing
// mask. Cache fusion quotes only during planning of this one circuit.
struct TrafficKey {
  std::size_t first_op = 0;
  std::size_t last_op = 0;
  std::uint64_t inner = 0;
  std::uint64_t prior_outer = 0;
  bool operator<(const TrafficKey& o) const noexcept {
    return std::tie(first_op, last_op, inner, prior_outer) <
           std::tie(o.first_op, o.last_op, o.inner, o.prior_outer);
  }
};

// 绑定单一不可变 Circuit 实例的分析期缓存:
// - 寿命严格限定在所绑定 Circuit 的不可变分析期内,禁止默认构造、临时电路绑定、拷贝或移动;
// - 所有查询方法直接使用已绑定的 *circuit_,不再接受重复 Circuit 参数;
// - 缓存容器私有化,Contract 构建下校验绑定电路的不可变契约(门数/比特数指纹),Release 零额外开销;
// - 电路化简或重排后必须为新电路构造独立的 TrafficCache。
class TrafficCache {
 public:
  static constexpr std::size_t kMaskStride = 64;
  static constexpr std::size_t kSupportStride = 32;

  explicit TrafficCache(const Circuit& circuit) noexcept
      : circuit_(&circuit),
        bound_num_qubits_(circuit.num_qubits),
        bound_op_count_(circuit.ops.size()) {}
  TrafficCache(const Circuit&&) = delete;
  TrafficCache(const TrafficCache&) = delete;
  TrafficCache& operator=(const TrafficCache&) = delete;
  TrafficCache(TrafficCache&&) = delete;
  TrafficCache& operator=(TrafficCache&&) = delete;

  const Circuit& bound_circuit() const noexcept { return *circuit_; }
  bool bound_to(const Circuit& circuit) const noexcept { return circuit_ == &circuit; }

  std::map<TrafficKey, double>& quotes() noexcept { return quotes_; }
  const std::map<TrafficKey, double>& quotes() const noexcept { return quotes_; }
  const std::vector<pauli_orbit::Mask>& mask_checkpoints() const noexcept {
    return mask_checkpoints_;
  }
  const std::vector<Support>& support_checkpoints() const noexcept {
    return support_checkpoints_;
  }

  void assert_bound(const Circuit& circuit) const {
    if (circuit_ != &circuit) {
      throw std::logic_error(
          "TrafficCache used with a Circuit different from the one it is bound to");
    }
    assert_immutable();
  }

  pauli_orbit::Mask mask_at(std::size_t gate) const {
    ensure_masks();
    const std::size_t cp = gate / kMaskStride;
    pauli_orbit::Mask mask = mask_checkpoints_[cp];
    for (std::size_t i = cp * kMaskStride; i < gate && mask.known; ++i) {
      mask.known = pauli_orbit::transport(mask, circuit_->ops[i]);
    }
    return mask;
  }

  Support support_at(std::size_t gate) const {
    ensure_supports();
    const std::size_t cp = gate / kSupportStride;
    Support sup = support_checkpoints_[cp];
    for (std::size_t i = cp * kSupportStride; i < gate && !sup.saturated(); ++i) {
      sup.apply(circuit_->ops[i]);
    }
    return sup;
  }

  std::vector<pauli_orbit::Mask> stage_masks(const ExecutionPlan& plan) const {
    assert_immutable();
    if (!circuit_->num_qubits || circuit_->num_qubits > kMaxQubits ||
        circuit_->num_qubits != plan.layout.num_qubits)
      throw std::invalid_argument(
          "Pauli orbit probe requires valid qubits and matching plan geometry");
    ensure_masks();
    std::vector<pauli_orbit::Mask> result;
    result.reserve(plan.stages.size());
    std::size_t prev = 0;
    for (const Stage& stage : plan.stages) {
      if (stage.last_op < prev || stage.last_op > circuit_->ops.size())
        throw std::logic_error("Pauli orbit probe received invalid native gate cuts");
      prev = stage.last_op;
      result.push_back(mask_at(stage.last_op));
    }
    return result;
  }

 private:
  void assert_immutable() const {
    if constexpr (kContractChecks) {
      if (circuit_->num_qubits != bound_num_qubits_ ||
          circuit_->ops.size() != bound_op_count_) {
        throw std::logic_error(
            "TrafficCache bound Circuit was mutated after cache construction");
      }
    }
  }

  void ensure_masks() const {
    assert_immutable();
    if (!mask_checkpoints_.empty()) return;
    const std::size_t op_count = circuit_->ops.size();
    const std::size_t num_qubits = circuit_->num_qubits;
    mask_checkpoints_.reserve(op_count / kMaskStride + 1);
    const std::uint64_t all_bits = num_qubits == 64 ? ~std::uint64_t{0}
                                                    : (std::uint64_t{1} << num_qubits) - 1;
    pauli_orbit::Mask mask{0, all_bits, 0, true};
    mask_checkpoints_.push_back(mask);
    for (std::size_t i = 0; i < op_count; ++i) {
      if (mask.known) mask.known = pauli_orbit::transport(mask, circuit_->ops[i]);
      const std::size_t next = i + 1;
      if (next % kMaskStride == 0) mask_checkpoints_.push_back(mask);
    }
  }

  void ensure_supports() const {
    assert_immutable();
    if (!support_checkpoints_.empty()) return;
    const std::size_t op_count = circuit_->ops.size();
    const std::size_t num_qubits = circuit_->num_qubits;
    support_checkpoints_.reserve(op_count / kSupportStride + 1);
    Support support(static_cast<unsigned>(num_qubits));
    support_checkpoints_.push_back(support);
    for (std::size_t i = 0; i < op_count; ++i) {
      if (!support.saturated()) support.apply(circuit_->ops[i]);
      const std::size_t next = i + 1;
      if (next % kSupportStride == 0) support_checkpoints_.push_back(support);
    }
  }

  const Circuit* circuit_;
  std::size_t bound_num_qubits_;
  std::size_t bound_op_count_;
  mutable std::map<TrafficKey, double> quotes_;
  mutable std::vector<pauli_orbit::Mask> mask_checkpoints_;
  mutable std::vector<Support> support_checkpoints_;
};
// The single pricing path: every caller prices the plan it will actually
// execute (workspace/bank admission included), so search and final
// selection cannot diverge.
Cost estimate(const Circuit& circuit, const ExecutionPlan& p, const NativePlanLimits& limits,
              const Options& options, unsigned ranks, TrafficCache& quotes,
              bool execution_price = false);

double refine_candidate(const Circuit& circuit, ExecutionPlan& p, const NativePlanLimits& limits,
                        const Options& options, unsigned ranks);

// Check a selected layout without feeding handoff risk into the cut search.
bool pipeline_fits_handoffs(const Circuit& circuit, const ExecutionPlan& plan,
                            const NativePlanLimits& limits, const Options& options,
                            unsigned ranks);

ExecutionPlan select(const Circuit& circuit, const Options& options, int ranks,
                            const NativePlanLimits& limits);

// Full-circuit three-state alias selection (Off / WithinGroupOnly / Full) over
// the given fixed stage cuts. Keeps the simplest mode on equal predicted cost.
ExecutionPlan select_alias_mode(const Circuit& circuit, const ExecutionPlan& plan,
                                       const NativePlanLimits& limits, const Options& options,
                                       unsigned ranks, TrafficCache& quotes);

// 执行计划与可选重排电路的绑定交付值类型:
// - 无指向自身成员的裸指针,天然移动安全;
// - 无重排时 reordered 为空,不复制原始电路;
// - 无额外动态分配或 shared_ptr。
struct SelectedPlan {
  ExecutionPlan plan;
  std::optional<Circuit> reordered;

  const Circuit& effective_circuit(const Circuit& original) const& noexcept {
    return reordered ? *reordered : original;
  }
  const Circuit& effective_circuit(const Circuit&) const&& = delete;
  const Circuit& effective_circuit(const Circuit&&) const& = delete;
};

}  // namespace compqsim::schedule_cost
