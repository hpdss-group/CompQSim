// HipExecutionContext 容量规划辅助(纯计算):几何、批量宽度选择、第二
// 工作区决策与常驻内存画像,以及审计能量核模板。由 execution_context.hip
// 在 compqsim 作用域以 using namespace 引入,其余翻译单元按需包含。
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/workspace_layout.hpp"
#include "compression/block_format.hpp"

namespace compqsim {
namespace context_planning {

// Single source of truth for the execution-context resident memory estimate.
struct ContextMemoryProfile {
  std::uint64_t workspace_bytes = 0;
  std::uint64_t io_bytes = 0;
  std::uint64_t codec_device_bytes = 0;
  std::uint64_t codec_host_bytes = 0;
  std::uint64_t structure_device_bytes = 0;
  std::uint64_t structure_host_bytes = 0;
  std::uint64_t pinned_host_bytes = 0;
  std::uint64_t diagnostic_device_bytes = 0;
  std::uint64_t alias_device_bytes = 0;
  std::uint64_t alias_reload_bytes = 0;
  std::size_t alias_blocks = 0;
  bool alias_owner_snapshot = false;
  std::size_t structure_capacity = 0;
  std::uint64_t device_bytes(bool second_bank) const {
    return workspace_bytes * (second_bank ? 2 : 1) + io_bytes +
        codec_device_bytes + structure_device_bytes + diagnostic_device_bytes +
        alias_device_bytes + alias_reload_bytes;
  }
  std::uint64_t host_bytes() const {
    return pinned_host_bytes + codec_host_bytes + structure_host_bytes;
  }
};

// 计划几何的唯一计算点(构造器与内存估算共用):块宽校验、工作集位宽
// 与振幅数。同一输入快照必得同一几何与同一拒绝(异常消息不变)。
struct ContextGeometry {
  std::uint32_t block_qubits = 0;
  std::uint64_t block_amplitudes = 0;
  std::uint32_t ws_qubits = 0;
  std::uint64_t ws_amplitudes = 0;
};

inline ContextGeometry context_geometry(const ExecutionPlan& plan) {
  ContextGeometry geometry;
  geometry.block_qubits = plan.layout.block_qubits;
  if (geometry.block_qubits >= 29)
    throw std::invalid_argument("compqsim: FP32 Raw block exceeds the u32 payload limit");
  geometry.block_amplitudes = std::uint64_t{1} << geometry.block_qubits;
  geometry.ws_qubits = geometry.block_qubits;
  for (const Stage& stage : plan.stages)
    geometry.ws_qubits = std::max(
        geometry.ws_qubits,
        geometry.block_qubits + static_cast<std::uint32_t>(stage.inner.size()));
  if (geometry.ws_qubits >= 61)
    throw std::invalid_argument("compqsim: workspace byte size overflows");
  geometry.ws_amplitudes = std::uint64_t{1} << geometry.ws_qubits;
  return geometry;
}

// 批宽选择的唯一搜索:几何上限与回退规则单点定义;可行性谓词由调用方
// 注入(构造器:准入物理量+Host 容量;公开估算:预算房间),两处口径不变。
inline std::size_t select_batch_width_for(
    bool lossy, double fidelity_budget, std::uint64_t block_amplitudes,
    std::uint64_t ws_amplitudes, const std::function<bool(std::size_t)>& fits) {
  using backend::hip::PlanarCodec;
  if (!lossy || fidelity_budget == 0.0) return 0;
  // Multichunk blocks use the dedicated directory path without batch slots.
  if (block_amplitudes > (std::uint64_t{1} << 16)) return 0;
  const auto limit = std::min<std::uint64_t>(ws_amplitudes / block_amplitudes,
                                             PlanarCodec::kNativeBatchBlocks);
  for (std::size_t width = limit; width >= 4; width /= 2)
    if (fits(width)) return width;
  return 2;  // 小工作集仍需至少两槽(后续分配点会干净拒绝)
}

inline bool plan_has_successor(const ExecutionPlan& plan, std::size_t ranks) {
  return std::any_of(plan.stages.begin(), plan.stages.end(), [&](const Stage& stage) {
    return (plan.layout.num_blocks() >> stage.inner.size()) > ranks;
  });
}

// A second bank needs more than one group on at least one rank. Use the
// same eligibility test during preflight and actual allocation.
inline bool use_second_bank(const ExecutionPlan& plan, std::size_t ranks, const Options& options,
                            const ContextMemoryProfile& profile,
                            const std::function<bool(std::uint64_t)>& fits_total) {
  if (!compression::is_lossy_codec(options.codec) || options.fidelity_error_budget == 0.)
    return false;
  const auto base = profile.device_bytes(false);
  if (profile.workspace_bytes > std::numeric_limits<std::uint64_t>::max() - base ||
      !fits_total(base + profile.workspace_bytes))
    return false;
  return plan_has_successor(plan, ranks);
}

struct AliasWorkspaceRequirement {
  std::size_t blocks = 0;
  bool owner_snapshot = false;
  std::size_t reload_blocks = 0;
};

// Single source of truth for the Alias workspace covered by budget admission:
// execution eligibility is derived from the same stage masks and scheduling
// predicate used by prepare_stage. Without masks (standalone/query contexts)
// retain the conservative legacy footprint.
inline AliasWorkspaceRequirement alias_workspace_requirement(
    const Options& options, const ExecutionPlan& plan, std::size_t rank_count,
    const std::vector<pauli_orbit::Mask>* orbit_masks, std::uint64_t layout_b,
    std::uint64_t ws_amplitudes, std::uint64_t block_amplitudes) {
  AliasWorkspaceRequirement requirement;
  if (orbit_masks == nullptr) {
    if (layout_b != 16) return requirement;
    requirement.blocks = static_cast<std::size_t>(ws_amplitudes / block_amplitudes);
    requirement.owner_snapshot =
        rank_count == 1 && plan_has_successor(plan, rank_count);
    requirement.reload_blocks = requirement.blocks;
    return requirement;
  }
  const bool interleaved = options.fidelity_layout == FidelityLayout::kInterleaved;
  std::size_t first_alias_stage = plan.stages.size();
  for (std::size_t si = 0; si < plan.stages.size(); ++si) {
    const pauli_orbit::Mask mask =
        si < orbit_masks->size() ? (*orbit_masks)[si] : pauli_orbit::Mask{};
    const auto schedule = pauli_orbit::stage_alias_schedule(
        plan.layout, plan.stages[si].inner, mask, si, plan.stages.size(),
        static_cast<int>(rank_count), interleaved);
    const std::size_t blocks_per_group =
        std::size_t{1} << plan.stages[si].inner.size();
    const bool trial_active = layout_b == 16 && schedule.group_order &&
                              (schedule.group_xor != 0 || schedule.slot_xor != 0);
    if (trial_active) {
      requirement.blocks = std::max(requirement.blocks, blocks_per_group);
      requirement.owner_snapshot =
          requirement.owner_snapshot || schedule.group_xor != 0;
    }
    if (trial_active || schedule.cross_card)
      first_alias_stage = std::min(first_alias_stage, si);
  }
  // Aliases committed in a stage may be reloaded by any later stage's group.
  if (first_alias_stage < plan.stages.size()) {
    for (std::size_t si = first_alias_stage + 1; si < plan.stages.size(); ++si)
      requirement.reload_blocks = std::max(
          requirement.reload_blocks, std::size_t{1} << plan.stages[si].inner.size());
  }
  return requirement;
}

inline ContextMemoryProfile estimate_context_profile(
    const Options& options, const ExecutionPlan& plan, std::size_t batch_width,
    bool norm_audit, std::size_t rank_count = 1,
    const std::vector<pauli_orbit::Mask>* orbit_masks = nullptr) {
  ContextMemoryProfile profile;
  const auto workspace_layout = workspace_layout_for_options(options);
  const auto geometry = context_geometry(plan);
  const std::uint32_t layout_b = geometry.block_qubits;
  const std::uint64_t block_amplitudes = geometry.block_amplitudes;
  const std::uint64_t raw_block_bytes = block_amplitudes * sizeof(float2);
  profile.workspace_bytes = geometry.ws_amplitudes * sizeof(float2);
  const bool lossy = compression::is_lossy_codec(options.codec);
  if (lossy) {
    profile.io_bytes = raw_block_bytes * std::max<std::size_t>(1, batch_width);
    profile.codec_device_bytes = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes, workspace_layout, options.codec, batch_width);
    profile.codec_host_bytes = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes, workspace_layout, options.codec, batch_width);
  }
  if (lossy && options.fidelity_error_budget > 0.0 &&
      workspace_layout == WorkspaceLayout::kAoS && layout_b <= 16) {
    const auto alias = alias_workspace_requirement(
        options, plan, rank_count, orbit_masks, layout_b,
        geometry.ws_amplitudes, block_amplitudes);
    if (layout_b == 16) {
      profile.alias_blocks = alias.blocks;
      profile.alias_owner_snapshot = alias.owner_snapshot;
      profile.alias_device_bytes = backend::hip::orbit_alias::Trial::estimate_device_bytes(
          profile.alias_blocks, profile.alias_owner_snapshot);
    }
    if (batch_width >= 2 && alias.reload_blocks) {
      const auto reload_blocks = std::min<std::size_t>(alias.reload_blocks, batch_width);
      profile.alias_reload_bytes =
          reload_blocks * sizeof(backend::hip::orbit_reload::BatchItem);
    }
  }
  if (lossy && options.fidelity_error_budget > 0.0 &&
      workspace_layout == WorkspaceLayout::kAoS && layout_b == 16) {
    profile.structure_capacity =
        std::min<std::size_t>(32, std::max<std::size_t>(1, batch_width));
    profile.structure_device_bytes =
        backend::hip::NativeStructureCodec::device_bytes(profile.structure_capacity);
    profile.structure_host_bytes =
        backend::hip::NativeStructureCodec::host_bytes(profile.structure_capacity);
  }
  profile.pinned_host_bytes = raw_block_bytes * 4;
  if (norm_audit) profile.diagnostic_device_bytes = sizeof(double);
  return profile;
}

constexpr unsigned kAuditThreads = 256;

template <WorkspaceLayout Layout>
__global__ void audit_energy_kernel(backend::hip::ConstComplexView input,
                                    std::uint64_t count, double* out) {
  __shared__ double shared[kAuditThreads];
  double local = 0.0;
  for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    const auto v = backend::hip::load<Layout>(input, i);
    local += double(v.x) * v.x + double(v.y) * v.y;
  }
  shared[threadIdx.x] = local;
  __syncthreads();
  for (unsigned stride = kAuditThreads / 2; stride; stride >>= 1) {
    if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
    __syncthreads();
  }
  if (!threadIdx.x) out[blockIdx.x] = shared[0];
}

}  // namespace context_planning
}  // namespace compqsim
