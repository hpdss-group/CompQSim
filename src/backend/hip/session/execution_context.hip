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
#include "backend/gate_group.hpp"
#include "backend/hip/gate/executor.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/reload_block.hpp"
#include "backend/workspace_layout.hpp"
#include "build_config.hpp"
#include "compression/alias_selection.hpp"
#include "compression/block_format.hpp"
#include "compression/compression_env.hpp"
#include "compression/window_budget_ledger.hpp"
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

class HipExecutionContext : public ExecutionContext {
 public:
#include "backend/hip/session/execution_context_lifecycle.inc"
#include "backend/hip/session/execution_context_quality.inc"
#include "backend/hip/session/execution_context_codec.inc"
#include "backend/hip/session/execution_context_audit.inc"
#include "backend/hip/session/execution_context_internals.inc"
};

}  // namespace

std::uint64_t native_stage_traffic(const Stage& stage, const StateLayout& layout,
                                   std::uint64_t prior_mixing) {
  BlockGroupIterator groups(layout, stage.inner);
  std::complex<double> phase{1., 0.};
  const PreparedGateGroup prepared(stage, layout.block_qubits, &phase);
  std::uint64_t selectors = 0;
  for (const auto& op : stage.ops)
    for (auto bit : op.select_bits)
      if (bit != kNoSelectBit && (prior_mixing & (std::uint64_t{1} << bit)))
        selectors |= std::uint64_t{1} << groups.outer_bit_position(bit);

  // Each group covers 1/group_count of the state. Average over the distinct
  // selectors, using four complementary pairs if there are more than eight.
  std::uint64_t traffic = 0;
  const auto visit = [&](std::uint64_t group) {
    prepared.submit(groups, group, [&](const PreparedGate* gates, std::size_t n, unsigned width) {
      traffic += backend::hip::fused_gate_traffic(gates, n, width);
    });
  };
  if (__builtin_popcountll(selectors) <= 3) {
    for (auto set = selectors;; set = (set - 1) & selectors) {
      visit(set);
      if (!set) break;
    }
    return traffic * (8 >> __builtin_popcountll(selectors));
  }
  for (unsigned i = 0; i < 4; ++i) {
    const auto sample = (i * 0x9e3779b97f4a7c15ULL) & selectors;
    visit(sample);
    visit(selectors ^ sample);
  }
  return traffic;
}

NativePlanLimits native_plan_limits(const Options& options, bool norm_audit) {
  hip_check(hipSetDevice(options.device_id), "select device for group planning");
  std::size_t free = 0, total = 0;
  hip_check(hipMemGetInfo(&free, &total), "query workspace capacity");
  auto room = memory::physical_room(free, total);
  if (options.device_memory_budget_mb) {
    const memory::DeviceUsage usage{
        memory::MemoryManager::instance().device_occupied_bytes(options.device_id),
        std::uint64_t(options.device_memory_budget_mb) << 20};
    room = std::min(room, usage.room_bytes());
  }
  ExecutionPlan block;
  block.layout = StateLayout(16, 16);
  const std::vector<pauli_orbit::Mask> no_aliases;
  const auto profile = context_planning::estimate_context_profile(
      options, block, backend::hip::PlanarCodec::kNativeBatchBlocks, norm_audit, 1, &no_aliases);
  const auto fixed = profile.device_bytes(false) - profile.workspace_bytes;
  return {room > fixed ? room - fixed : 0,
          backend::hip::orbit_alias::Trial::estimate_device_bytes(1, false)};
}

ContextMemoryEstimate estimate_context_memory(
    const Options& options, const ExecutionPlan& plan,
    const ContextMemorySnapshot& snapshot, bool norm_audit,
    const std::vector<pauli_orbit::Mask>* orbit_masks) {
  ContextMemoryEstimate result;
  const auto geometry = context_geometry(plan);
  const std::uint32_t b = geometry.block_qubits;
  const std::uint64_t block_amplitudes = geometry.block_amplitudes;
  const bool lossy = compression::is_lossy_codec(options.codec);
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
