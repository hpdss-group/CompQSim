// 窗口准入成本核算(纯计算):输入流量计划、逐组瞬态足迹与持久集中
// 前缀成本。集体决策(MIN/AND)留在 window_driver 的 admit_window。
#pragma once

#include <algorithm>
#include <cstdint>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "compqsim/options.hpp"
#include "communication/exchange.hpp"
#include "core/layout.hpp"
#include "core/types.hpp"
#include "runtime/distribution.hpp"
#include "runtime/source_retirement.hpp"
#include "runtime/stage_route.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"
#include "state/orbit_alias_table.hpp"

namespace compqsim {

// 阶段起始已送达登记:(owner, destRank) 在阶段开始已通过定向取包送达 dest。
// 普通窗口输入命中登记时跳过重复发送/接收(缓存副本计价保留在阶段起始增量),
// 未命中按普通迁移计价。由驱动按全局 Alias 表 + 分布纯函数生成,全 rank 一致。
struct OwnerRegistryHash {
  std::size_t operator()(const std::pair<BlockId, int>& k) const noexcept {
    std::uint64_t h =
        k.first ^ (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.second)) *
                   0x9e3779b97f4a7c15ull);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebull;
    h ^= h >> 31;
    return static_cast<std::size_t>(h);
  }
};
using OwnerRegistry = std::unordered_set<std::pair<BlockId, int>, OwnerRegistryHash>;

struct OwnerTransferEvent {
  BlockId owner = 0;
  int source = 0;
  int dst = 0;
  std::uint64_t trigger_visit = 0;
};

// Rank-local view of the stage alias table. First-touch owner transfers are
// triggered by the first window visiting the owner/alias group; routed kAlias
// metadata is synthesized locally at the destination from the 29-byte stage
// routing record, avoiding a repeated 41-byte window envelope.
struct StageAliasPlan {
  // Source rank: (alias, owner) pairs that register an owner read with
  // SourceRetirement (needs_alias_ref == true).
  std::vector<std::pair<BlockId, BlockId>> retirement_refs;
  // Destination rank: alias id -> routed record for local kAlias synthesis.
  std::unordered_map<BlockId, orbit_alias_table::Record> alias_metadata;
  // Unique first-touch owner transfer events relevant to this rank, sorted
  // by trigger_visit so per-window queries are a binary range scan.
  std::vector<OwnerTransferEvent> owner_events;
  // (owner, dst) keys whose received payload must be cached as remote alias
  // owner data on dst.
  std::unordered_set<std::pair<BlockId, int>, OwnerRegistryHash> cache_targets;
  // Destination rank: (last visit reading each cached owner, owner) sorted
  // by visit ascending (including its own group read when owner_dst == me).
  // The pipeline releases owners with a monotone cursor over this vector.
  std::vector<std::pair<std::uint64_t, BlockId>> cached_owner_last_reads;

  bool caches_owner_on(BlockId owner, int dst) const {
    return cache_targets.count({owner, dst}) != 0;
  }
  std::vector<OwnerTransferEvent> transfers_in_window(
      std::uint64_t visit_begin, std::uint64_t visit_end,
      const OwnerRegistry* delivered, int me) const;
};

struct WindowTransfer {
  BlockId id = 0;
  int dst = 0;
  bool owner_cache = false;      // destination caches this packet as alias owner
  bool local_synthesis = false;  // destination synthesizes kAlias metadata locally
};

struct WindowFlow {
  std::uint64_t expected_arrivals = 0;  // executor 角色:线格式到达的输入块数
  std::vector<communication::OutboundBlocks> outbound;  // 旧持有者 → executor
  std::vector<BlockId> sent_ids;  // 我作为旧持有者发出的块(发送完成后撤销)
  std::set<BlockId> local_input_ids;  // 源与 executor 都是我(不经线格式)
  // Unified (BlockId, dst) deduplicated transfer plan consumed by pricing,
  // exchange execution and lifetime management.
  std::vector<WindowTransfer> transfers;
  std::vector<BlockId> owner_arrival_ids;   // wire arrivals cached as owners
  std::vector<BlockId> synthesized_alias_ids;  // local metadata synthesis
  std::vector<std::pair<BlockId, int>> delivered_owner_keys;  // first-visit deliveries
  bool proven_zero = false;  // All ranks may bypass this entire exchange.
  bool local_zero = false;   // Skip only this executor's group, never its sends to peers.
};

// A static, alias-free route has one last reader per slot. Filter both
// endpoints with the same stage-wide proof, including on short windows.
inline WindowFlow plan_routed_input_flow(
    const BlockGroupIterator& it, const WindowSchedule& w, const StageRoute& route,
    const CompressedState& state, int me, const ZeroGroupCoverage* coverage,
    bool no_wire_traffic) {
  WindowFlow flow;
  if (!coverage && no_wire_traffic) return flow;
  flow.proven_zero = w.group_count() != 0;
  for (std::uint64_t i = 0; i < w.group_count(); ++i) {
    const auto g = w.group_at(i);
    const int dst = w.executor_at(i);
    if (coverage && coverage->complete(g)) {
      if (dst == me) flow.local_zero = true;
      continue;
    }
    flow.proven_zero = false;
    if (no_wire_traffic) continue;
    if (dst == me) {
      flow.expected_arrivals += it.blocks_per_group() - route.blocks_from(g, me);
    } else {
      communication::OutboundBlocks out;
      out.dst = dst;
      route.for_ids(it, g, me, [&](BlockId id) {
        out.blocks.push_back(&state.read_held(id));
        flow.sent_ids.push_back(id);
      });
      if (!out.blocks.empty()) flow.outbound.push_back(std::move(out));
    }
  }
  return flow;
}

// Stage 级本地索引(仅含本 rank 持有或须由本 rank 退休的块,O(num_blocks / R)):
// 按 (visit, slot, id) 升序,支持各窗口 O(local_in_window + bpg) 稀疏查询。
struct StageLocalIndex {
  // For a fixed visit, increasing slot bits occupy increasing inner bit
  // positions. Sorting by (visit,id) thus preserves (visit,slot,id) order.
  using Wide = std::pair<std::uint64_t, BlockId>;
  using PackedRows = std::vector<std::uint64_t>;
  using WideRows = std::vector<Wide>;
  using Rows = std::variant<PackedRows, WideRows>;

  Rows held;
  Rows retire_extra;  // Sorted, unique alias ids not already in held.

  static StageLocalIndex build(
      const BlockGroupIterator& it, const StageSchedule& schedule,
      const CompressedState& state,
      const std::vector<std::pair<BlockId, BlockId>>* alias_table = nullptr);

  template <class F>
  void for_window(const Rows& rows, std::uint64_t first, std::uint64_t last, F&& emit) const {
    const auto scan = [&](const auto& entries, auto visit, auto id) {
      const auto less = [&](const auto& key, std::uint64_t v) { return visit(key) < v; };
      auto pos = std::lower_bound(entries.begin(), entries.end(), first, less);
      const auto end = std::lower_bound(pos, entries.end(), last, less);
      for (; pos != end; ++pos) emit(visit(*pos), id(*pos));
    };
    if (const auto* packed = std::get_if<PackedRows>(&rows)) {
      // Compare decoded visits: shifting the exclusive end can overflow
      // even when the largest valid packed key fits exactly in 64 bits.
      scan(*packed, [&](std::uint64_t key) { return key >> id_bits_; },
           [&](std::uint64_t key) { return key & id_mask_; });
    } else {
      scan(std::get<WideRows>(rows), [](const Wide& key) { return key.first; },
           [](const Wide& key) { return key.second; });
    }
  }

 private:
  unsigned id_bits_ = 0;
  BlockId id_mask_ = 0;
};

// 输入交换的发送意图与流量对价(单计数):到达核对以 expected_arrivals
// 与交换后块数一致为准;发送意图持有指向本地持有块的非拥有指针,
// begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
StageAliasPlan build_stage_alias_plan(
    const std::vector<orbit_alias_table::Record>& alias_table,
    const StageDistribution& current, const StageDistribution& next,
    const BlockGroupIterator& it, const StageSchedule& schedule, int me);

WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me,
                           const OwnerRegistry* registry = nullptr,
                           const StageLocalIndex* local_index = nullptr,
                           const StageAliasPlan* alias_plan = nullptr);

// 单个阶段起始 owner 传输的峰值增量(RCCL 口径,计划 C6):arena 双向容量已在
// transport 创建时计价一次(不入窗口瞬态);接收侧计落点槽 round(payload) +
// 信封 + 分帧头;发送侧计信封(Host 临时)+ 分帧头(无 Host 降级拷贝)。
std::uint64_t owner_transfer_charge(std::uint64_t payload_bytes, std::uint64_t envelope,
                                    bool receiver);

// 每组瞬态对价:作为旧持有者的发送(实际载荷),作为 executor(至多一组)
// 的输入接收(上界)+ 输出暂存(capacity_bound,含 Raw 回退,不重复预约)。
// 线格式成帧(消息头摊销按每块最坏)与信封一并计入。登记命中的块不计
// 普通发送/接收份额(副本已在阶段起始计价并整阶段留存)。
std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state,
    std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const OwnerRegistry* registry = nullptr,
    const StageLocalIndex* local_index = nullptr,
    const StageAliasPlan* alias_plan = nullptr);

struct PersistentPrefixCost {
  // 执行期峰值必须容纳的新输出载荷完整块数与单块取整容量。新输出在旧块
  // 释放前分配,因此按块计价设备优先、剩余降级 Host,与写回分配同口径。
  std::uint64_t payload_blocks = 0;
  std::uint64_t block_capacity = 0;
  std::uint64_t host_only = 0;
};

// Snapshot the same per-group charges for every candidate prefix once.
std::vector<PersistentPrefixCost> persistent_prefix_costs(
    const BlockGroupIterator& it, const WindowSchedule& window, const StageDistribution& source,
    const CompressedState& state, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me, bool transactional,
    std::uint64_t pending_payload, std::uint64_t pending_meta,
    const OwnerRegistry* registry = nullptr,
    const StageLocalIndex* local_index = nullptr,
    const StageAliasPlan* alias_plan = nullptr,
    std::uint64_t current_staging_bytes = 0);

// Host 余量:预算为 0 时不限(返回 ∞),否则 max(预算-当前占用, 0)。
// occupied_delta 非零 = 对占用做假想调整(仅准入试算用,见 AdmissionInputs)。
// 准入预检/权威复核/取包计价同口径共用。
std::uint64_t host_room_bytes(const Options& options, std::int64_t occupied_delta = 0);

// 持久集中可容纳性:先扣除 Host 瞬态峰值,再按完整块计算设备层可接收
// 块数,剩余块必须在 Host 余量内(设备先行、溢出 Host 的可完成路径;
// Host 预算 0 = 不限)。上界在准入时点一次确定。
bool persistent_admissible(const PersistentPrefixCost& cost, const Options& options,
                           std::int64_t occupied_delta = 0);

// 纯本地准入计算(无集体、无 trace):瞬态最长可容纳前缀 → 持久前缀
// 截断 → 预取共存判定。集体决定(MIN/AND)留在 admit_window;本函数可
// 脱离 MPI 单测。
struct LocalAdmission {
  std::uint64_t width = 0;
  bool prefetch_ok = true;
  // 持久 Host 预算截断了瞬态已放行的宽度(零宽度或部分截断均是):
  // 驱动据此在既有集体之前执行一次本地回收并重算;其余原因不触发回收。
  bool host_pressure = false;
};

// 准入计算的共享输入包(阶段内恒定与逐准入需求统一):local_admission
// 与 admit_window 共用同一事实束,杜绝两处参数序漂移。
struct AdmissionInputs {
  const StageDistribution& source;
  CompressedState& state;
  const Options& options;
  std::uint64_t bpg = 0;
  std::uint64_t capacity_bound = 0;
  std::uint64_t window_budget = 0;
  int me = 0;
  std::uint64_t coexistence_bytes = 0;
  bool transactional = false;
  std::uint64_t pending_payload = 0;
  std::uint64_t pending_meta = 0;
  const OwnerRegistry* registry = nullptr;
  const StageLocalIndex* local_index = nullptr;
  const StageAliasPlan* alias_plan = nullptr;
  // 会话 transport 当前 pinned staging 占用(准入时由 pipeline 填入;默认 0)。
  std::uint64_t current_staging_bytes = 0;
  // 预取也可回收空闲主机块，只有正式准入可以释放空闲的 staging 缓冲。
  bool allow_staging_release = false;
  // 假想占用调整(仅 admit_window 的 staging 释放试算使用):释放 staging
  // 后账本占用将下降 current_staging_bytes,试算须把这一项与
  // current_staging_bytes=0 的增长计价同时计入,否则净收益恒为假阴性。
  std::int64_t host_occupied_delta = 0;
};

LocalAdmission local_admission(const BlockGroupIterator& it, const WindowSchedule& candidate,
                               const AdmissionInputs& in);

}  // namespace compqsim
