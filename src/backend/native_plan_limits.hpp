// Native 规划限额的独立声明头(自 execution_context.hpp 拆出):
// 规划器(schedule_cost)只需限额结构与求值入口,不必拉入整个执行
// 契约(17 头)。实现仍在 HIP 会话 TU(native_plan_limits /
// native_stage_traffic)与 CPU stub。
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "core/schedule_math.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

// Interleaved native planning with a common device budget across ranks. The context still admits the
// selected plan against current physical memory and all caller quotas.
struct NativePlanLimits {
  std::uint64_t usable;  // after fixed scratch, before banks, aliases and packets
  std::size_t metadata_per_block;
  std::size_t reload_per_block = 0;
  double exchange_multiplier = 1.;  // inter-node MPI transfer cost relative to local PCIe spill
  double inter_node_exchange_multiplier = 4.;  // inter-node MPI transfer cost relative to local PCIe spill
  std::shared_ptr<const ClusterTopology> topology;

  // The common room already excludes the default codec scratch. A wider
  // probe may consume more of it, but must never spend rank-local headroom.
  static constexpr unsigned kWideBlock = 18;
  std::uint64_t wide_surcharge = 0;

  unsigned group_cap() const {
    // Search ceiling only. Check actual banks and alias storage for each cut.
    const auto amplitudes = usable / sizeof(std::complex<float>);
    unsigned cap = kDefaultGroupQubits;
    while ((amplitudes >> cap) > 1) ++cap;
    return cap;
  }
};
NativePlanLimits native_plan_limits(const Options& options, bool norm_audit);
std::uint64_t native_stage_traffic(const Stage& stage, const StateLayout& layout,
                                   std::uint64_t prior_mixing);

}  // namespace compqsim
