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
#include "backend/hip/session/batch_width_selection.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/complex_view.hpp"
#include "planner/pauli_orbit_plan.hpp"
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
  std::uint64_t alias_host_bytes = 0;
  std::uint64_t prior_host_bytes = 0;  // frozen stage product-prior table
  std::uint64_t alias_reload_bytes = 0;
  std::size_t alias_blocks = 0;       // 解码/快照存储容量(块数)
  std::size_t alias_slots = 0;        // 比较/测量元数据容量(最大组槽数)
  bool alias_owner_snapshot = false;  // 任一阶段需完整 Owner 快照(跨组)
  std::size_t structure_capacity = 0;
  std::uint64_t device_bytes(bool second_bank) const {
    return workspace_bytes * (second_bank ? 2 : 1) + io_bytes +
        codec_device_bytes + structure_device_bytes + diagnostic_device_bytes +
        alias_device_bytes + alias_reload_bytes;
  }
  std::uint64_t host_bytes() const {
    return pinned_host_bytes + codec_host_bytes + structure_host_bytes +
           alias_host_bytes + prior_host_bytes;
  }
};

// 计划几何的唯一计算点(构造器与内存估算共用):块宽校验、工作集位宽
// 与振幅数。同一输入快照必得同一几何与同一拒绝(异常消息不变)。
struct ContextGeometry {
  std::uint32_t block_qubits = 0;
  std::uint64_t block_amplitudes = 0;
  WorkspaceShape workspace{};
  std::uint32_t ws_qubits = 0;
  std::uint64_t ws_amplitudes = 0;
};

inline ContextGeometry context_geometry(const ExecutionPlan& plan) {
  ContextGeometry geometry;
  geometry.block_qubits = plan.layout.block_qubits;
  if (geometry.block_qubits >= 29)
    throw std::invalid_argument("compqsim: FP32 Raw block exceeds the u32 payload limit");
  geometry.block_amplitudes = std::uint64_t{1} << geometry.block_qubits;
  geometry.workspace = workspace_shape(plan);
  geometry.ws_qubits = geometry.workspace.qubits;
  if (geometry.ws_qubits >= 61)
    throw std::invalid_argument("compqsim: workspace byte size overflows");
  geometry.ws_amplitudes = std::uint64_t{1} << geometry.ws_qubits;
  return geometry;
}

constexpr unsigned kAuditThreads = 256;
constexpr unsigned kAuditMaxBlocks = 256;

// 批宽选择的唯一搜索已抽到 batch_width_selection.hpp(不带设备核,
// 宿主侧可单测);此处仅包含,不再定义。

inline constexpr std::uint64_t kMaxStagingSlotBytes = std::uint64_t{32} << 20;

inline constexpr std::uint64_t staging_slot_bytes(std::uint64_t raw_block_bytes) noexcept {
  return raw_block_bytes < kMaxStagingSlotBytes ? raw_block_bytes : kMaxStagingSlotBytes;
}

inline ContextMemoryProfile estimate_context_profile(
    const Options& options, const ExecutionPlan& plan, std::size_t batch_width,
    bool norm_audit, std::size_t rank_count = 1) {
  ContextMemoryProfile profile;
  const auto workspace_layout = workspace_layout_for_options(options);
  const auto geometry = context_geometry(plan);
  const std::uint64_t block_amplitudes = geometry.block_amplitudes;
  const std::uint64_t raw_block_bytes = block_amplitudes * sizeof(float2);
  profile.workspace_bytes = geometry.ws_amplitudes * sizeof(float2);
  const bool lossy = (options.codec == "native");
  if (lossy) {
    profile.io_bytes = raw_block_bytes * std::max<std::size_t>(1, batch_width);
    profile.codec_device_bytes = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes, workspace_layout, compression::representation_for_options_codec(options.codec), batch_width);
    profile.codec_host_bytes = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes, workspace_layout, compression::representation_for_options_codec(options.codec), batch_width);
  }
  if (lossy && options.fidelity_error_budget > 0.0) {
    const std::size_t structure_cap =
        backend::hip::structure_geometry_supported(block_amplitudes)
            ? std::min<std::size_t>(backend::hip::PlanarCodec::kNativeBatchBlocks,
                                    std::max<std::size_t>(1, batch_width))
            : 0;
    const std::size_t scratch =
        std::max({batch_width, structure_cap, std::size_t{1}});
    const auto alias = pauli_orbit::alias_workspace_requirement(
        plan, plan.stage_decisions, geometry.workspace, scratch);
    profile.alias_blocks = alias.storage_blocks;
    profile.alias_slots = alias.slots;
    profile.alias_owner_snapshot = alias.owner_snapshot;
    profile.alias_device_bytes = backend::hip::orbit_alias::Trial::estimate_device_bytes(
        profile.alias_slots, profile.alias_blocks,
        static_cast<std::size_t>(block_amplitudes));
    profile.alias_host_bytes = backend::hip::orbit_alias::Trial::estimate_host_bytes(
        profile.alias_slots, static_cast<std::size_t>(block_amplitudes));
    if (batch_width >= 2 && alias.reload_blocks) {
      const auto reload_blocks = std::min<std::size_t>(alias.reload_blocks, batch_width);
      profile.alias_reload_bytes =
          reload_blocks * sizeof(backend::hip::orbit_reload::BatchItem);
    }
  }
  if (lossy && options.fidelity_error_budget > 0.0 &&
      backend::hip::structure_geometry_supported(block_amplitudes)) {
    profile.structure_capacity =
        std::min<std::size_t>(backend::hip::PlanarCodec::kNativeBatchBlocks,
                              std::max<std::size_t>(1, batch_width));
    profile.structure_device_bytes =
        backend::hip::NativeStructureCodec::device_bytes(
            profile.structure_capacity, static_cast<unsigned>(block_amplitudes),
            workspace_layout == WorkspaceLayout::kAoS);
    profile.structure_host_bytes =
        backend::hip::NativeStructureCodec::host_bytes(
            profile.structure_capacity, static_cast<unsigned>(block_amplitudes));
    // The frozen stage-prior table lives exactly as long as the
    // structure codec, so it shares this block's condition.
    profile.prior_host_bytes = stage_product_prior_accounting_bytes(
        plan.stages.size(), geometry.block_qubits);
  }
  profile.pinned_host_bytes = staging_slot_bytes(raw_block_bytes) * 4;
  if (norm_audit) profile.diagnostic_device_bytes = kAuditMaxBlocks * sizeof(double);
  return profile;
}

struct ContextAllocation {
  ContextMemoryProfile profile;
  std::size_t batch_width = 0;
  bool second_bank = false;
};

// Preflight and construction must choose the same width and bank count for the
// same room, while respecting plan.config.workspace across all block widths.
template <class FitsDevice, class FitsHost>
inline ContextAllocation select_context_allocation(
    const Options& options, const ExecutionPlan& plan, const ContextGeometry& geometry,
    bool norm_audit, std::size_t ranks,
    FitsDevice fits_device, FitsHost fits_host) {
  const bool lossy = (options.codec == "native");
  const bool controlled = lossy && options.fidelity_error_budget > 0.0;
  const auto mode = plan.config.workspace;
  const bool overlap = controlled && geometry.workspace.max_groups > ranks &&
                       mode != WorkspaceMode::kSingle;
  if (mode == WorkspaceMode::kPipeline && !overlap)
    throw std::invalid_argument("compqsim: pipeline requires consecutive groups per rank");

  if (mode == WorkspaceMode::kPipeline) {
    const auto fits_pipeline = [&](std::size_t width) {
      const auto profile = estimate_context_profile(
          options, plan, width, norm_audit, ranks);
      const auto base = profile.device_bytes(false);
      return profile.workspace_bytes <= std::numeric_limits<std::uint64_t>::max() - base &&
             fits_device(base + profile.workspace_bytes) &&
             fits_host(profile.host_bytes());
    };
    const std::size_t width = select_batch_width_for(
        lossy, options.fidelity_error_budget, geometry.block_amplitudes,
        geometry.ws_amplitudes, fits_pipeline, plan.config.codec_batch_cap);
    const auto profile = estimate_context_profile(
        options, plan, width, norm_audit, ranks);
    const auto base = profile.device_bytes(false);
    const bool second =
        profile.workspace_bytes <= std::numeric_limits<std::uint64_t>::max() - base &&
        fits_device(base + profile.workspace_bytes);
    if (!second)
      throw std::runtime_error("compqsim: planned pipeline exceeds current device capacity");
    return {profile, width, true};
  }

  const auto fits_single = [&](std::size_t width) {
    const auto profile = estimate_context_profile(
        options, plan, width, norm_audit, ranks);
    return fits_device(profile.device_bytes(false)) && fits_host(profile.host_bytes());
  };
  const std::size_t width = select_batch_width_for(
      lossy, options.fidelity_error_budget, geometry.block_amplitudes,
      geometry.ws_amplitudes, fits_single, plan.config.codec_batch_cap);
  const auto profile = estimate_context_profile(
      options, plan, width, norm_audit, ranks);
  const auto base = profile.device_bytes(false);
  const bool second =
      overlap &&
      profile.workspace_bytes <= std::numeric_limits<std::uint64_t>::max() - base &&
      fits_device(base + profile.workspace_bytes);
  // Never trade an eligible second bank for a wider 64-block certificate over 32.
  if (overlap && !second && width > backend::hip::PlanarCodec::kBaseBatchBlocks) {
    const std::size_t base_width = backend::hip::PlanarCodec::kBaseBatchBlocks;
    const auto base_profile = estimate_context_profile(
        options, plan, base_width, norm_audit, ranks);
    const auto base_dev = base_profile.device_bytes(false);
    if (base_profile.workspace_bytes <= std::numeric_limits<std::uint64_t>::max() - base_dev &&
        fits_device(base_dev + base_profile.workspace_bytes) &&
        fits_host(base_profile.host_bytes())) {
      return {base_profile, base_width, true};
    }
  }
  return {profile, width, second};
}

}  // namespace context_planning
}  // namespace compqsim
