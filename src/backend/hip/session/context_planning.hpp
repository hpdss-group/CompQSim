// HipExecutionContext 容量规划辅助(纯计算):几何、批量宽度选择、第二
// 工作区决策与常驻内存画像,以及审计能量核模板。由 execution_context.hip
// 在 compqsim 作用域以 using namespace 引入,其余翻译单元按需包含。
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/pauli_orbit_plan.hpp"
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
  std::size_t alias_owner_blocks = 0;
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
  WorkspaceShape workspace{};
  std::uint64_t ws_amplitudes = 0;
};

inline ContextGeometry context_geometry(const ExecutionPlan& plan) {
  ContextGeometry geometry;
  geometry.block_qubits = plan.layout.block_qubits;
  if (geometry.block_qubits >= 29)
    throw std::invalid_argument("compqsim: FP32 Raw block exceeds the u32 payload limit");
  geometry.block_amplitudes = std::uint64_t{1} << geometry.block_qubits;
  geometry.workspace = workspace_shape(plan);
  if (geometry.workspace.qubits >= 61)
    throw std::invalid_argument("compqsim: workspace byte size overflows");
  geometry.ws_amplitudes = std::uint64_t{1} << geometry.workspace.qubits;
  return geometry;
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
    const auto alias = pauli_orbit::alias_workspace_requirement(
        plan, geometry.workspace, rank_count, orbit_masks);
    if (layout_b == 16) {
      profile.alias_blocks = alias.blocks;
      profile.alias_owner_blocks = alias.owner_blocks;
      profile.alias_device_bytes = backend::hip::orbit_alias::Trial::estimate_device_bytes(
          profile.alias_blocks, profile.alias_owner_blocks);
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
        std::max<std::size_t>(1, batch_width);
    profile.structure_device_bytes =
        backend::hip::NativeStructureCodec::device_bytes(profile.structure_capacity);
    profile.structure_host_bytes =
        backend::hip::NativeStructureCodec::host_bytes(profile.structure_capacity);
  }
  profile.pinned_host_bytes = raw_block_bytes * 4;
  if (norm_audit) profile.diagnostic_device_bytes = sizeof(double);
  return profile;
}

struct ContextAllocation {
  ContextMemoryProfile profile;
  std::size_t batch_width;
  bool second_bank;
};

// Preflight and construction must choose the same width for the same room.
// Never trade an eligible second bank for a wider certificate.
template<class FitsDevice, class FitsHost>
ContextAllocation select_context_allocation(
    const Options& options, const ExecutionPlan& plan, const ContextGeometry& geometry,
    bool norm_audit, std::size_t ranks, const std::vector<pauli_orbit::Mask>* orbit_masks,
    FitsDevice fits_device, FitsHost fits_host) {
  using backend::hip::PlanarCodec;
  const bool controlled = compression::is_lossy_codec(options.codec) &&
                          options.fidelity_error_budget > 0.;
  const auto mode = plan.config.workspace;
  const bool overlap = controlled && geometry.workspace.max_groups > ranks &&
                       mode != WorkspaceMode::kSingle;
  if (mode == WorkspaceMode::kPipeline && !overlap)
    throw std::invalid_argument("compqsim: pipeline requires consecutive groups per rank");
  std::size_t width = 0;
  if (controlled && geometry.block_qubits <= 16) {
    const auto slots = geometry.ws_amplitudes / geometry.block_amplitudes;
    width = std::clamp<std::uint64_t>(slots, 2, PlanarCodec::kNativeBatchBlocks);
  }
  for (;;) {
    const auto profile = estimate_context_profile(options, plan, width, norm_audit, ranks, orbit_masks);
    const auto base = profile.device_bytes(false);
    const bool second = overlap &&
        profile.workspace_bytes <= std::numeric_limits<std::uint64_t>::max() - base &&
        fits_device(base + profile.workspace_bytes);
    const bool keep_overlap = !overlap || second ||
        (mode == WorkspaceMode::kAuto && width <= PlanarCodec::kBaseBatchBlocks);
    if (mode == WorkspaceMode::kPipeline && width <= 2 && !second)
      throw std::runtime_error("compqsim: planned pipeline exceeds current device capacity");
    // Return the minimum profile even if it will fail explicit admission.
    if (width <= 2 || (keep_overlap && fits_device(base) && fits_host(profile.host_bytes())))
      return {profile, width, second};
    width /= 2;
  }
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
