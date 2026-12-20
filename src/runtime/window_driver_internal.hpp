// 窗口驱动内部分工接口(window_driver / window_pipeline / window_alias
// 三个翻译单元共用):StageMode 与阶段包计数是跨单元的事实类型,其余为
// 别名取包与窗口流水线的内部入口。不进公开 API。
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/gate_group.hpp"
#include "planner/pauli_orbit_plan.hpp"
#include "communication/exchange.hpp"
#include "compqsim/options.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "core/layout.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"
#include "state/orbit_alias_table.hpp"

namespace compqsim::window_detail {

// 每 stage 的执行语义(由 codec 与当期 proposal 一次确定):
// Raw 原地更新;NativeExact 走候选+认证但不做有损编码;NativeLossy 另含预算支出。
enum class StageMode { kRaw, kNativeExact, kNativeLossy };

struct StagePacketTotals {
  std::uint64_t bytes = 0;
  std::uint64_t retained_streams = 0;
  double max_bound = 0.0;

  void add(const compression::BlockMeta& meta) {
    bytes += compression::exact_packet_bytes(meta);
    // Publication-point stream count from the final (post-alias) metadata.
    retained_streams += compression::retained_native_streams(meta);
    if (const auto* stream = std::get_if<compression::InterleavedParams>(&meta.params))
      max_bound = std::max(max_bound, stream->error_bound);
  }
};

// 定向 owner 取包(每 (owner, requester) 对至多一份,holder 直发):
// 集体 begin() 的发送意图由各 rank 从同一请求序列导出,调用序恒匹配。
std::vector<compression::CompressedBlock> fetch_owner_blocks(
    CompressedState& source_state, const StageDistribution& distribution, int me,
    communication::BlockExchange& exchange,
    const std::vector<std::pair<BlockId, int>>& requests);

// Stage 起始别名表(每 Native R>1 stage 按目标 rank 路由相关记录,空表也走集体)。
std::vector<orbit_alias_table::Record> build_alias_table(
    CompressedState& state, const StageDistribution& current,
    const StageDistribution& next_distribution);

// 单 stage 窗口流水线参数束(阶段内恒定的不可变事实;可变状态仍归
// 流水线局部变量):原 16 参散装签名收敛于此,调用点单处构造。
// decision 为本阶段调度与 Trial 决策(全模式恒有普通或配对描述);
// registry 为阶段起始已送达登记(空指针 = 无登记命中)。
struct StageRunContext {
  const PreparedGateGroup& prep;
  const StageDistribution& current;
  CompressedState& state;
  CompressedState& destination;
  const Options& options;
  ExecutionContext& context;
  communication::BlockExchange& exchange;
  const WindowScheduler& scheduler;
  std::size_t si = 0;
  StageMode mode = StageMode::kRaw;
  const pauli_orbit::StageScheduleDecision& decision;
  const OwnerRegistry* registry = nullptr;
  const std::vector<std::pair<BlockId, BlockId>>* alias_table = nullptr;
  const char* trace_path = nullptr;
};

// 单 stage 窗口流水线:准入/输入交换/组计算/Alias 决议/发布/撤销。
StagePacketTotals run_window_pipeline(const BlockGroupIterator& it, StageRunContext& run);

}  // namespace compqsim::window_detail
