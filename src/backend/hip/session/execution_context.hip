// ExecutionContext 的 HIP 实现:工作集、流与编解码缓冲的唯一资源所有者。
//
// 资源:设备置位 + 生产流 + 工作集缓冲(计划最大位宽一次分配)
// + 预算允许时的第二工作集与独立门流。
// + 有界双缓冲 pinned staging(H2D/D2H 各 2 槽,事件保护复用)。
// Raw 载荷保持 AoS 字节序;SoA 工作态仅在上传/持久化边界转换。
// 有损包按块元数据分派，通用压缩使用编码时的重建预览与质量统计。
//
// 设备预算 = 工作集 + 编码 IO 设备缓冲 + Codec 设备临时;
// 私有分配先计入全局占用准入;同时核对实际空闲与保留余量。
// 保留余量 = max(64 MiB, 总显存 5%);超限抛 std::invalid_argument 并列明细。
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/reload_block.hpp"
#include "backend/workspace_layout.hpp"
#include "build_config.hpp"
#include "compression/quality/alias_selection.hpp"
#include "compression/quality/window_encoder.hpp"
#include "compression/block_format.hpp"
#include "compression/native_packet.hpp"
#include "compression/compression_env.hpp"
#include "compression/quality/budget_ledger.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/native_orbit_alias.hpp"

#include "backend/hip/codec/planar_device_buffer.hpp"
#include "compression/envelope_format.hpp"
#include "backend/hip/codec/native_structure_codec.hpp"
#include "backend/hip/hip_error.hpp"
#include "backend/hip/session/pinned_staging.hpp"
#include "backend/hip/session/workspace_banks.hpp"
#include "backend/hip/session/stage_quality_state.hpp"
#include "backend/hip/session/context_planning.hpp"
#include "backend/hip/codec/codec_session.hpp"

namespace compqsim {
namespace {

using namespace context_planning;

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

class HipExecutionContext : public ExecutionContext {
 public:
#include "backend/hip/session/execution_context_lifecycle.inc"
#include "backend/hip/session/execution_context_quality.inc"
#include "backend/hip/session/execution_context_codec.inc"
#include "backend/hip/session/execution_context_audit.inc"
#include "backend/hip/session/execution_context_internals.inc"
};

}  // namespace

ContextMemoryEstimate estimate_context_memory(
    const Options& options, const ExecutionPlan& plan,
    const ContextMemorySnapshot& snapshot, bool norm_audit,
    const std::vector<pauli_orbit::Mask>* orbit_masks) {
  ContextMemoryEstimate result;
  const auto geometry = context_geometry(plan);
  const std::uint32_t b = geometry.block_qubits;
  const std::uint64_t block_amplitudes = geometry.block_amplitudes;
  const bool lossy = (options.codec == "native");
  // 房间全部来自调用方显式快照;未绑定设备时为总预算合法性上界(见头注释)。
  const std::uint64_t device_room = snapshot.device_room_bytes;
  const std::uint64_t host_room = snapshot.host_room_bytes;

  const std::uint64_t ws_amplitudes = geometry.ws_amplitudes;
  const auto multigroup = plan_has_multigroup(plan, b);
  const auto fits = [&](std::size_t width) {
    const auto profile = estimate_context_profile(
        options, plan, width, norm_audit, snapshot.rank_count, orbit_masks);
    return profile.device_bytes(false) <= device_room &&
           profile.host_bytes() <= host_room;
  };
  const std::size_t width = select_batch_width_for(
      lossy, options.fidelity_error_budget, block_amplitudes, ws_amplitudes, fits);
  const auto profile = estimate_context_profile(
      options, plan, width, norm_audit, snapshot.rank_count, orbit_masks);
  const bool second_bank = decide_second_bank(
      lossy, options.fidelity_error_budget, multigroup, snapshot.rank_count == 1,
      profile.workspace_bytes, profile.device_bytes(false),
      [&](std::uint64_t total) { return total <= device_room; });
  result.device_bytes = profile.device_bytes(second_bank);
  result.host_bytes = profile.host_bytes();
  return result;
}

std::unique_ptr<ExecutionContext> create_execution_context(
    const Options& options, const ExecutionPlan& plan,
    const std::vector<compression::TemplateHintRecipe>& template_hints,
    const compression::RuntimeSwitches& runtime_switches, std::size_t rank_count,
    const std::vector<pauli_orbit::Mask>* orbit_masks) {
  return std::make_unique<HipExecutionContext>(
      options, plan, template_hints, runtime_switches, rank_count, orbit_masks);
}

std::unique_ptr<QueryContext> create_query_context(const Options& options,
                                                      const StateLayout& layout) {
  ExecutionPlan plan;
  plan.layout = layout;
  return std::make_unique<HipExecutionContext>(
      options, plan, std::vector<compression::TemplateHintRecipe>{},
      compression::RuntimeSwitches{});
}

}  // namespace compqsim
