// 窗口驱动内部分工接口(window_driver / window_pipeline / window_alias
// 三个翻译单元共用):StageMode 与阶段包计数是跨单元的事实类型,其余为
// 别名取包与窗口流水线的内部入口。不进公开 API。
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/gate_group.hpp"
#include "planner/execution_plan.hpp"
#include "planner/pauli_orbit_plan.hpp"
#include "communication/exchange.hpp"
#include "compqsim/options.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "core/layout.hpp"
#include "runtime/distribution.hpp"
#include "runtime/stage_route.hpp"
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

// Stage 起始别名表(每 Native R>1 stage 按目标 rank 路由相关记录,空表也走集体)。
std::vector<orbit_alias_table::Record> build_alias_table(
    CompressedState& state, const StageDistribution& current,
    const StageDistribution& next_distribution);

// Transfers between adjacent paired stages. The next stage can consume
// packets only after the producer has passed its normal commit checks.
// 测试专用跨阶段预取观察器(内部符号,不进公开 API,无热路径同步)。
struct StagePrefetchObserver {
  struct HandoffKey {
    std::size_t producer_stage = 0;
    BlockId block = 0;
    int dst_rank = -1;
    bool operator==(const HandoffKey& o) const noexcept {
      return producer_stage == o.producer_stage && block == o.block && dst_rank == o.dst_rank;
    }
    bool operator<(const HandoffKey& o) const noexcept {
      if (producer_stage != o.producer_stage) return producer_stage < o.producer_stage;
      if (block != o.block) return block < o.block;
      return dst_rank < o.dst_rank;
    }
  };
  struct PacketKey {
    std::size_t producer_stage = 0;
    BlockId block = 0;
    bool operator==(const PacketKey& o) const noexcept {
      return producer_stage == o.producer_stage && block == o.block;
    }
    bool operator<(const PacketKey& o) const noexcept {
      if (producer_stage != o.producer_stage) return producer_stage < o.producer_stage;
      return block < o.block;
    }
  };

  std::uint64_t stages_started = 0;
  std::uint64_t packets_sent = 0;
  std::uint64_t packets_received = 0;
  std::uint64_t packets_consumed = 0;
  std::uint64_t duplicates_suppressed = 0;
  std::vector<std::size_t> started_stage_indices;
  std::vector<HandoffKey> sent_keys;
  std::vector<HandoffKey> suppressed_keys;
  std::vector<PacketKey> received_keys;
  std::vector<PacketKey> consumed_keys;
};

void set_stage_prefetch_observer_for_test(StagePrefetchObserver* observer) noexcept;
StagePrefetchObserver* stage_prefetch_observer_for_test() noexcept;

struct StagePrefetch {
  const ExecutionPlan& plan;
  std::unordered_map<BlockId, int> sent;
  std::unordered_map<BlockId, compression::CompressedBlock> received;
};

// 单 stage 窗口流水线参数。decision 为本阶段调度与 Trial 决策。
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
  const StageAliasPlan* alias_plan = nullptr;
  const char* trace_path = nullptr;
  const StageRoute* route = nullptr;
  StagePrefetch* prefetch = nullptr;
};

// 单 stage 窗口流水线:准入/输入交换/组计算/Alias 决议/发布/撤销。
StagePacketTotals run_window_pipeline(const BlockGroupIterator& it, StageRunContext& run);

}  // namespace compqsim::window_detail
