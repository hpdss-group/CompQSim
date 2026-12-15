// 窗口驱动内部分工接口(window_driver / window_pipeline / window_alias
// 三个翻译单元共用):StageMode 与阶段包计数是跨单元的事实类型,其余为
// 别名取包/测量与窗口流水线的内部入口。不进公开 API。
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/gate_group.hpp"
#include "backend/pauli_orbit_plan.hpp"
#include "communication/exchange.hpp"
#include "compqsim/options.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "core/layout.hpp"
#include "runtime/distribution.hpp"
#include "runtime/native_orbit_schedule.hpp"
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
    bytes += compression::envelope_header_size(meta) + meta.payload_len;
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

// 跨卡 Alias 候选测量:逐槽解析 owner 并在单块缓冲中旋转测量,产出升序提案。
std::vector<compression::AliasProposal> measure_cross_card_candidates(
    const std::vector<compression::CompressedBlock>& outputs,
    const CompressedState& destination,
    const std::vector<compression::CompressedBlock>& window_owners,
    const CrossCardAliasPlan& cross_card, const BlockGroupIterator& it,
    const CompressedState& state, ExecutionContext& context, int me,
    std::uint64_t bpg, std::uint64_t group, std::uint64_t window_first_group);

// Stage 起始全局别名表(每 Native R>1 stage 全体收集,空表也走集体)。
std::vector<orbit_alias_table::Record> build_alias_table(CompressedState& state);

// 单 stage 窗口流水线:准入/输入交换/组计算/Alias 决议/发布/撤销。
StagePacketTotals run_window_pipeline(
    const BlockGroupIterator& it, const PreparedGateGroup& prep,
    const StageDistribution& current, CompressedState& state,
    CompressedState& destination, const Options& options, ExecutionContext& context,
    communication::BlockExchange& exchange, const WindowScheduler& scheduler,
    std::size_t si, StageMode mode,
    const pauli_orbit::GroupSchedule* group_order,
    const CrossCardAliasPlan* cross_card,
    const std::vector<std::pair<BlockId, BlockId>>* alias_table,
    const char* trace_path);

}  // namespace compqsim::window_detail
