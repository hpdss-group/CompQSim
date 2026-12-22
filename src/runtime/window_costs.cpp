#include "runtime/window_costs.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>

#include "build_config.hpp"
#include "compression/envelope_format.hpp"
#include "core/device_bulk_transport.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/source_retirement.hpp"
#include "state/orbit_alias_table.hpp"
#include "runtime/window_admission.hpp"

namespace compqsim {

namespace {
// RCCL 计价常数(计划 C6):RCL1 目录帧头 36B(保守地按块计价);
// 未知元数据时信封上界 = 前缀 + 最大参数(alias 21B)= 41B。
constexpr std::uint64_t kDirectoryFrameBytes = 36;
constexpr std::uint64_t kMaxEnvelopeBytes =
    compression::kEnvelopePrefixSize + compression::kOrbitAliasParamsBytes;

std::uint64_t envelope_of(const compression::BlockMeta& meta) {
  return compression::envelope_header_size(meta);
}

bool registry_hit(const OwnerRegistry* registry, BlockId id, int dest) {
  return registry != nullptr && registry->count({id, dest}) != 0;
}

template <typename OnHeld>
void for_each_window_held(const BlockGroupIterator& it, const WindowSchedule& window,
                          const StageDistribution& source, std::uint64_t bpg, int me,
                          const StageLocalIndex* local_index, OnHeld&& on_held) {
  if (local_index != nullptr) {
    const auto held_range =
        StageLocalIndex::range(local_index->held, window.visit_begin(), window.visit_end());
    for (std::size_t k = held_range.first; k < held_range.second; ++k) {
      const auto& entry = local_index->held[k];
      const auto i = entry.visit - window.visit_begin();
      on_held(i, window.executor_at(i), entry.id);
    }
    return;
  }
  for (std::uint64_t i = 0; i < window.group_count(); ++i) {
    const std::uint64_t g = window.group_at(i);
    const int executor = window.executor_at(i);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      if (source.holder(id) == me) on_held(i, executor, id);
    }
  }
}

template <typename OnLocalGroup>
void for_each_window_local_group(const BlockGroupIterator& it, const WindowSchedule& window,
                                 std::uint64_t bpg, int me,
                                 const StageLocalIndex* local_index,
                                 OnLocalGroup&& on_local_group) {
  if (local_index != nullptr) {
    if (const auto local_idx = window.local_index(me)) {
      const std::uint64_t g = window.group_at(*local_idx);
      for (std::uint64_t r = 0; r < bpg; ++r) on_local_group(*local_idx, it.block_id(g, r));
    }
    return;
  }
  for (std::uint64_t i = 0; i < window.group_count(); ++i) {
    if (window.executor_at(i) != me) continue;
    const std::uint64_t g = window.group_at(i);
    for (std::uint64_t r = 0; r < bpg; ++r) on_local_group(i, it.block_id(g, r));
  }
}

struct WindowPlanEntry {
  BlockId id = 0;
  int dst = 0;
  bool owner_cache = false;
  bool local_synthesis = false;
  bool outbound = false;
  bool inbound = false;
  // Direction provenance: an entry can arise as an ordinary input transfer,
  // as a first-touch owner event, or both (ordinary wins pricing, matching
  // the historical covered-set dedup). Positions are per-provenance minima.
  bool ordinary_outbound = false;
  bool owner_outbound = false;
  bool ordinary_inbound = false;
  bool owner_inbound = false;
  std::uint64_t outbound_position = ~std::uint64_t{0};
  std::uint64_t owner_position = ~std::uint64_t{0};
};

// One block of this rank's local (executor) group in the window, classified
// once by the planner for all pricing consumers.
struct PlannedLocalBlock {
  std::uint64_t position = 0;
  BlockId id = 0;
  bool held_here = false;
  bool registry_hit = false;
  bool local_synthesis = false;
};

// Unified per-window transfer planner: ordinary block inputs, owner cache
// transfers (first visit) and locally synthesized kAlias metadata collapse into
// one (BlockId, dst) deduplicated set. Shared by pricing and execution.
class WindowTransferPlanner {
 public:
  WindowTransferPlanner(const BlockGroupIterator& it, const WindowSchedule& window,
                        const StageDistribution& source, const CompressedState& state,
                        std::uint64_t bpg, int me, const OwnerRegistry* registry,
                        const StageLocalIndex* local_index,
                        const StageAliasPlan* alias_plan)
      : it_(it), window_(window), source_(source), state_(state), bpg_(bpg), me_(me),
        registry_(registry), local_index_(local_index), alias_plan_(alias_plan),
        owner_events_(alias_plan_
                          ? alias_plan_->transfers_in_window(
                                window.visit_begin(), window.visit_end(), registry, me)
                          : std::vector<OwnerTransferEvent>{}) {}

  void run() {
    // 1) Held blocks on this rank that target a remote executor.
    for_each_window_held(it_, window_, source_, bpg_, me_, local_index_,
                         [&](std::uint64_t i, int executor, BlockId id) {
                           if (executor == me_) {
                             local_input_.insert(id);
                             return;
                           }
                           if (alias_plan_ != nullptr &&
                               state_.read_held(id).meta.representation ==
                                   compression::Representation::kAlias) {
                             // Destination synthesizes metadata from the 29B
                             // routed record; no wire envelope in the window.
                             return;
                           }
                           if (registry_hit(registry_, id, executor)) return;
                           auto& entry = entry_for(id, executor);
                           entry.outbound = true;
                           entry.ordinary_outbound = true;
                           entry.outbound_position =
                               std::min(entry.outbound_position,
                                        static_cast<std::uint64_t>(i));
                           if (alias_plan_ && alias_plan_->caches_owner_on(id, executor))
                             entry.owner_cache = true;
                         });
    // 2) Local groups on this rank: identify arrivals, cache hits and local
    // kAlias synthesis.
    for_each_window_local_group(it_, window_, bpg_, me_, local_index_,
                                [&](std::uint64_t i, BlockId id) {
                                  PlannedLocalBlock local;
                                  local.position = i;
                                  local.id = id;
                                  local.held_here = source_.holder(id) == me_;
                                  local.registry_hit = registry_hit(registry_, id, me_);
                                  if (alias_plan_ && alias_plan_->alias_metadata.count(id) != 0 &&
                                      source_.holder(id) != me_) {
                                    local.local_synthesis = true;
                                    local_blocks_.push_back(local);
                                    auto& entry = entry_for(id, me_);
                                    entry.local_synthesis = true;
                                    synthesized_.insert(id);
                                    return;
                                  }
                                  local_blocks_.push_back(local);
                                  if (source_.holder(id) == me_) {
                                    local_input_.insert(id);
                                    return;
                                  }
                                  if (registry_hit(registry_, id, me_)) {
                                    local_input_.insert(id);
                                    return;
                                  }
                                  auto& entry = entry_for(id, me_);
                                  entry.inbound = true;
                                  entry.ordinary_inbound = true;
                                  if (alias_plan_ && alias_plan_->caches_owner_on(id, me_))
                                    entry.owner_cache = true;
                                });
    // 3) First-visit owner transfers triggered in this window.
    for (const auto& event : owner_events_) {
      if (event.trigger_visit < window_.visit_begin() ||
          event.trigger_visit >= window_.visit_end())
        continue;
      const std::uint64_t pos = event.trigger_visit - window_.visit_begin();
      auto& entry = entry_for(event.owner, event.dst);
      entry.owner_cache = true;
      entry.owner_position = std::min(entry.owner_position, pos);
      if (event.source == me_ && event.dst != me_) {
        entry.outbound = true;
        entry.owner_outbound = true;
      }
      if (event.dst == me_ && event.source != me_) {
        entry.inbound = true;
        entry.owner_inbound = true;
      }
    }
  }

  const std::map<std::pair<BlockId, int>, WindowPlanEntry>& entries() const {
    return entries_;
  }
  const std::set<BlockId>& local_inputs() const { return local_input_; }
  const std::set<BlockId>& synthesized() const { return synthesized_; }
  const std::vector<PlannedLocalBlock>& local_blocks() const { return local_blocks_; }

 private:
  WindowPlanEntry& entry_for(BlockId id, int dst) {
    const auto key = std::make_pair(id, dst);
    auto [it, inserted] = entries_.try_emplace(key, WindowPlanEntry{});
    if (inserted) {
      it->second.id = id;
      it->second.dst = dst;
    }
    return it->second;
  }

  const BlockGroupIterator& it_;
  const WindowSchedule& window_;
  const StageDistribution& source_;
  const CompressedState& state_;
  std::uint64_t bpg_;
  int me_;
  const OwnerRegistry* registry_;
  const StageLocalIndex* local_index_;
  const StageAliasPlan* alias_plan_;
  std::vector<OwnerTransferEvent> owner_events_;
  std::vector<PlannedLocalBlock> local_blocks_;
  std::map<std::pair<BlockId, int>, WindowPlanEntry> entries_;
  std::set<BlockId> local_input_;
  std::set<BlockId> synthesized_;
};

}  // namespace

StageAliasPlan build_stage_alias_plan(
    const std::vector<orbit_alias_table::Record>& alias_table,
    const StageDistribution& current, const StageDistribution& next,
    const BlockGroupIterator& it, const StageSchedule& schedule, int me) {
  StageAliasPlan plan;
  std::map<std::pair<BlockId, int>, OwnerTransferEvent> events;
  std::unordered_map<BlockId, std::uint64_t> last_read;
  for (const auto& record : alias_table) {
    if (record.alias >= current.iterator().layout().num_blocks() ||
        record.owner >= current.iterator().layout().num_blocks() ||
        record.alias == record.owner)
      throw std::runtime_error("compqsim: invalid orbit alias record in stage plan");
    const int source = current.holder(record.owner);
    const int owner_dst = next.holder(record.owner);
    const int alias_dst = next.holder(record.alias);
    const bool needs_ref = needs_alias_ref(source, owner_dst, alias_dst);
    const auto alias_visit = schedule.visit_index(it.locate(record.alias).group);
    const auto owner_visit = schedule.visit_index(it.locate(record.owner).group);
    // needs_ref readers register with SourceRetirement and read the owner
    // from the source, so the transfer (when the alias destination differs)
    // fires at the alias visit; cached-owner readers (no ref) may fire at
    // whichever of the alias/owner groups is visited first.
    const std::uint64_t trigger_visit =
        needs_ref ? alias_visit : std::min(alias_visit, owner_visit);
    if (source == me && needs_ref)
      plan.retirement_refs.emplace_back(record.alias, record.owner);
    if (source != alias_dst) {
      plan.cache_targets.insert({record.owner, alias_dst});
      const auto key = std::make_pair(record.owner, alias_dst);
      auto found = events.find(key);
      if (found == events.end()) {
        events.emplace(key, OwnerTransferEvent{record.owner, source, alias_dst,
                                               trigger_visit});
      } else {
        found->second.trigger_visit =
            std::min(found->second.trigger_visit, trigger_visit);
      }
    }
    if (alias_dst == me) {
      if (current.holder(record.alias) != me)
        plan.alias_metadata.emplace(record.alias, record);
      if (source != me) {
        auto& last = last_read[record.owner];
        last = std::max(last, alias_visit);
        if (owner_dst == me) last = std::max(last, owner_visit);
      }
    }
  }
  for (const auto& [key, event] : events) {
    if (event.source == me || event.dst == me)
      plan.owner_events.push_back(event);
  }
  std::sort(plan.owner_events.begin(), plan.owner_events.end(),
            [](const OwnerTransferEvent& a, const OwnerTransferEvent& b) {
              if (a.trigger_visit != b.trigger_visit)
                return a.trigger_visit < b.trigger_visit;
              if (a.owner != b.owner) return a.owner < b.owner;
              return a.dst < b.dst;
            });
  plan.cached_owner_last_reads.reserve(last_read.size());
  for (const auto& [owner, visit] : last_read)
    plan.cached_owner_last_reads.emplace_back(visit, owner);
  std::sort(plan.cached_owner_last_reads.begin(), plan.cached_owner_last_reads.end());
  return plan;
}

std::vector<OwnerTransferEvent> StageAliasPlan::transfers_in_window(
    std::uint64_t visit_begin, std::uint64_t visit_end,
    const OwnerRegistry* delivered, int me) const {
  // owner_events is sorted by trigger_visit: binary-search the window range
  // instead of scanning the whole stage table per window.
  const auto by_visit = [](const OwnerTransferEvent& event, std::uint64_t visit) {
    return event.trigger_visit < visit;
  };
  const auto range_begin =
      std::lower_bound(owner_events.begin(), owner_events.end(), visit_begin, by_visit);
  const auto range_end =
      std::lower_bound(owner_events.begin(), owner_events.end(), visit_end, by_visit);
  std::vector<OwnerTransferEvent> result;
  for (auto event = range_begin; event != range_end; ++event) {
    if ((event->source != me && event->dst != me)) continue;
    if (delivered && delivered->count({event->owner, event->dst}) != 0) continue;
    result.push_back(*event);
  }
  return result;
}

StageLocalIndex StageLocalIndex::build(
    const BlockGroupIterator& it, const StageSchedule& schedule,
    const CompressedState& state,
    const std::vector<std::pair<BlockId, BlockId>>* alias_table) {
  StageLocalIndex idx;
  state.for_each_held([&](BlockId id, const compression::CompressedBlock&) {
    const auto loc = it.locate(id);
    idx.held.push_back(StageLocalIndex::Entry{schedule.visit_index(loc.group), loc.slot, id});
  });
  const auto entry_less = [](const StageLocalIndex::Entry& a,
                             const StageLocalIndex::Entry& b) {
    if (a.visit != b.visit) return a.visit < b.visit;
    if (a.slot != b.slot) return a.slot < b.slot;
    return a.id < b.id;
  };
  std::sort(idx.held.begin(), idx.held.end(), entry_less);
  if (alias_table != nullptr) {
    std::vector<StageLocalIndex::Entry> cand;
    cand.reserve(alias_table->size());
    for (const auto& [alias_id, owner] : *alias_table) {
      (void)owner;
      const auto loc = it.locate(alias_id);
      cand.push_back(
          StageLocalIndex::Entry{schedule.visit_index(loc.group), loc.slot, alias_id});
    }
    std::sort(cand.begin(), cand.end(), entry_less);
    cand.erase(std::unique(cand.begin(), cand.end(),
                           [](const StageLocalIndex::Entry& a,
                              const StageLocalIndex::Entry& b) { return a.id == b.id; }),
               cand.end());
    // 与 held 同为 (visit,slot,id) 升序:同 id 必同 locate(同三元组),
    // 双指针归并滤除已持有项,余下恰为退休集合的 alias-only 部分。
    const auto entry_eq = [](const StageLocalIndex::Entry& a,
                             const StageLocalIndex::Entry& b) {
      return a.visit == b.visit && a.slot == b.slot && a.id == b.id;
    };
    std::size_t h = 0;
    for (const auto& entry : cand) {
      while (h < idx.held.size() && entry_less(idx.held[h], entry)) ++h;
      if (h < idx.held.size() && entry_eq(idx.held[h], entry)) continue;
      idx.retire_extra.push_back(entry);
    }
  }
  return idx;
}

std::pair<std::size_t, std::size_t> StageLocalIndex::range(
    const std::vector<Entry>& entries, std::uint64_t visit_begin,
    std::uint64_t visit_end) noexcept {
  const auto by_visit = [](const Entry& entry, std::uint64_t visit) {
    return entry.visit < visit;
  };
  const auto begin = std::lower_bound(entries.begin(), entries.end(), visit_begin, by_visit);
  const auto end = std::lower_bound(entries.begin(), entries.end(), visit_end, by_visit);
  return {static_cast<std::size_t>(begin - entries.begin()),
          static_cast<std::size_t>(end - entries.begin())};
}

// 输入交换的发送意图与流量对价(单计数):
//   到达核对以 expected_arrivals 与交换后块数一致为准;缺哪块由随后
//   按组绑定的按 id 查找指出。发送意图持有指向本地持有块的非拥有指针:
//   begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
//   登记命中(owner 已由首触随窗送达 executor)的块跳过发送与到达计数,
//   输入由接收端 Owner 缓存提供。统一 (BlockId, dst) 去重计划同时覆盖
//   普通输入、首触 Owner 传输与已路由 kAlias 元数据本地合成。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me, const OwnerRegistry* registry,
                           const StageLocalIndex* local_index,
                           const StageAliasPlan* alias_plan) {
  if constexpr (!kContractChecks) {
    // Both the source distribution and the scheduler assign every block to rank zero.
    if (state.shard_size() == 1) return {};
  }
  WindowFlow flow;
  WindowTransferPlanner planner(it, window, source, state, bpg, me, registry, local_index,
                                alias_plan);
  planner.run();
  std::map<int, communication::OutboundBlocks> by_dst;
  for (const auto& [key, entry] : planner.entries()) {
    WindowTransfer transfer;
    transfer.id = entry.id;
    transfer.dst = entry.dst;
    transfer.owner_cache = entry.owner_cache;
    transfer.local_synthesis = entry.local_synthesis;
    flow.transfers.push_back(transfer);
    if (entry.local_synthesis) continue;
    if (entry.outbound) {
      by_dst[entry.dst].blocks.push_back(&state.read_held(entry.id));
      if (!entry.owner_cache ||
          alias_plan == nullptr ||
          !alias_plan->caches_owner_on(entry.id, entry.dst))
        flow.sent_ids.push_back(entry.id);
      if (entry.owner_cache) flow.delivered_owner_keys.emplace_back(entry.id, entry.dst);
    }
    if (entry.inbound) {
      ++flow.expected_arrivals;
      if (entry.owner_cache) {
        flow.owner_arrival_ids.push_back(entry.id);
        flow.delivered_owner_keys.emplace_back(entry.id, me);
      }
    }
  }
  for (const BlockId id : planner.synthesized()) flow.synthesized_alias_ids.push_back(id);
  if constexpr (kContractChecks) flow.local_input_ids = planner.local_inputs();
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    flow.outbound.push_back(std::move(out));
  }
  return flow;
}

// ---- 窗口准入(③口径:瞬态完整预约 + 执行后持久集中)----

std::uint64_t owner_transfer_charge(std::uint64_t payload_bytes, std::uint64_t envelope,
                                    bool receiver) {
  if (receiver) {
    const std::uint64_t rounded =
        payload_bytes == 0 ? 0 : memory::MemoryManager::round_capacity(payload_bytes);
    return rounded + envelope + kDirectoryFrameBytes;
  }
  return envelope + kDirectoryFrameBytes;
}

std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state,
    std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const OwnerRegistry* registry, const StageLocalIndex* local_index,
    const StageAliasPlan* alias_plan) {
  WindowTransferPlanner planner(it, window, source, state, bpg, me, registry, local_index,
                                alias_plan);
  planner.run();
  std::vector<std::uint64_t> footprints(static_cast<std::size_t>(window.group_count()), 0);
  for (const auto& local : planner.local_blocks()) {
    auto& bytes = footprints[static_cast<std::size_t>(local.position)];
    bytes += capacity_bound + kMaxEnvelopeBytes;
    if (local.held_here && !local.registry_hit) {
      // Held by me and executed by me: only the RCCL envelope temp is
      // transient (payload stays in its pool slot; arena pre-charged).
      bytes += envelope_of(state.read_held(local.id).meta);
    } else if (!local.held_here && !local.registry_hit && !local.local_synthesis) {
      bytes += capacity_bound + kMaxEnvelopeBytes;
    }
  }
  for (const auto& [key, entry] : planner.entries()) {
    if (entry.local_synthesis) continue;
    const auto at = [&](std::uint64_t pos) -> std::uint64_t& {
      return footprints[static_cast<std::size_t>(pos)];
    };
    if (entry.outbound && entry.ordinary_outbound) {
      at(entry.outbound_position) += envelope_of(state.read_held(entry.id).meta);
    } else if (entry.outbound && entry.owner_outbound) {
      const auto& block = state.read_held(entry.id);
      at(entry.owner_position) +=
          owner_transfer_charge(block.meta.payload_len, envelope_of(block.meta), false);
    }
    if (entry.inbound && entry.owner_inbound && !entry.ordinary_inbound) {
      at(entry.owner_position) +=
          owner_transfer_charge(capacity_bound, kMaxEnvelopeBytes, true);
    }
  }
  return footprints;
}

// Snapshot the same per-group charges for every candidate prefix once.
std::vector<PersistentPrefixCost> persistent_prefix_costs(
    const BlockGroupIterator& it, const WindowSchedule& window, const StageDistribution& source,
    const CompressedState& state, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me, bool transactional,
    std::uint64_t pending_payload, std::uint64_t pending_meta,
    const OwnerRegistry* registry, const StageLocalIndex* local_index,
    const StageAliasPlan* alias_plan, std::uint64_t current_staging_bytes) {
  const std::uint64_t rounded_capacity = memory::MemoryManager::round_capacity(capacity_bound);
  const std::uint64_t pending_blocks =
      pending_payload == 0 ? 0 : (pending_payload - 1) / rounded_capacity + 1;
  // 落点槽(round_capacity)+信封+块头;不再叠加 capacity_bound 上界
  // (同一落点在容量估算中已由 rounded_capacity 覆盖,旧 MPI 口径重复计价)。
  const std::uint64_t inbound_host_charge = kMaxEnvelopeBytes + rounded_capacity +
      sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
  WindowTransferPlanner planner(it, window, source, state, bpg, me, registry, local_index,
                                alias_plan);
  planner.run();
  const auto w = static_cast<std::size_t>(window.group_count());
  std::vector<std::uint64_t> delta_peak(w, 0), delta_host(w, 0), delta_staging(w, 0);
  for (const auto& local : planner.local_blocks()) {
    const auto idx = static_cast<std::size_t>(local.position);
    const bool replaces_block = !transactional && state.is_held(local.id);
    ++delta_peak[idx];
    if (!replaces_block)
      delta_host[idx] += memory::kBlockMetaOverheadBytes;
    if (!local.held_here && !local.registry_hit && !local.local_synthesis) {
      delta_host[idx] += inbound_host_charge;
      delta_staging[idx] += capacity_bound;  // 入边落 Host 时的最坏 staging 需求
    }
  }
  for (const auto& [key, entry] : planner.entries()) {
    if (entry.local_synthesis) continue;
    if (entry.outbound) {
      const auto& block = state.read_held(entry.id);
      const auto idx = static_cast<std::size_t>(
          entry.ordinary_outbound ? entry.outbound_position : entry.owner_position);
      // RCCL 发送无 Host 降级拷贝:仅信封临时计入持久 Host 增量。
      delta_host[idx] += envelope_of(block.meta);
      if (block.payload.tier == MemoryTier::kHost && block.meta.payload_len > 0) {
        delta_staging[idx] += block.meta.payload_len;  // Host 出边经 pinned staging H2D
      }
    }
    if (entry.inbound && entry.owner_inbound && !entry.ordinary_inbound) {
      delta_host[static_cast<std::size_t>(entry.owner_position)] += inbound_host_charge;
      delta_staging[static_cast<std::size_t>(entry.owner_position)] += capacity_bound;
    }
  }
  std::vector<PersistentPrefixCost> prefixes;
  prefixes.reserve(w);
  std::uint64_t peak_blocks = pending_blocks;
  std::uint64_t host_only = pending_meta;
  std::uint64_t prefix_staging = 0;
  for (std::size_t i = 0; i < w; ++i) {
    peak_blocks += delta_peak[i];
    host_only += delta_host[i];
    prefix_staging += delta_staging[i];
    std::uint64_t prefix_host = host_only;
    if (state.shard_size() > 1 && prefix_staging > 0) {
      // pinned staging 增量:min(8MiB, 前缀 staging 需求) 超出已持有的部分才计入。
      const std::uint64_t need = std::min(std::uint64_t{8} << 20, prefix_staging);
      prefix_host += bulk::staging_growth(need, current_staging_bytes);
    }
    prefixes.push_back({peak_blocks, rounded_capacity, prefix_host});
  }
  return prefixes;
}

// 持久集中可容纳性:after ≤ 设备余量 + Host 余量(设备先行、溢出 Host
// 的可完成路径;Host 预算 0 = 不限)。上界在准入时点一次确定。
std::uint64_t host_room_bytes(const Options& options, std::int64_t occupied_delta) {
  if (options.host_memory_budget_mb == 0)
    return std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  const std::uint64_t occupied =
      memory::MemoryManager::instance().host_usage().occupied_bytes();
  const std::uint64_t adjusted =
      occupied_delta >= 0
          ? occupied + static_cast<std::uint64_t>(occupied_delta)
          : occupied > static_cast<std::uint64_t>(-occupied_delta)
                ? occupied - static_cast<std::uint64_t>(-occupied_delta)
                : 0;
  return budget > adjusted ? budget - adjusted : 0;
}

bool persistent_admissible(const PersistentPrefixCost& cost, const Options& options,
                           std::int64_t occupied_delta) {
  auto& manager = memory::MemoryManager::instance();
  if (options.host_memory_budget_mb != 0) {
    // 已超预算时零新增需求也不能误判为可接受(host_room 饱和为 0)。
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    const std::uint64_t occupied = manager.host_usage().occupied_bytes();
    const std::uint64_t adjusted =
        occupied_delta >= 0
            ? occupied + static_cast<std::uint64_t>(occupied_delta)
            : occupied > static_cast<std::uint64_t>(-occupied_delta)
                  ? occupied - static_cast<std::uint64_t>(-occupied_delta)
                  : 0;
    if (adjusted > budget) return false;
  }
  std::uint64_t host_room = host_room_bytes(options, occupied_delta);
  const std::uint64_t host_peak = cost.host_only;
  if (host_peak > host_room) return false;
  host_room -= host_peak;
  if (cost.payload_blocks == 0) return true;
  if (cost.block_capacity == 0) return false;
  const std::uint64_t device_blocks =
      manager.device_admissible_blocks(options.device_id, options.device_memory_budget_mb,
                                       cost.block_capacity, cost.payload_blocks);
  const std::uint64_t host_blocks = cost.payload_blocks - device_blocks;
  if (host_blocks == 0) return true;
  // Idle host slots reusable at the Raw block capacity are also reused by
  // allocate_payload for the (smaller-or-equal) encoded payload: Host
  // best-fit shares match_upper_bound with admission, so a credited slot
  // adds no new occupied bytes at allocation either. Only additional
  // physical slots must fit in the remaining Host room (peak coexistence).
  const std::uint64_t reusable_host =
      manager.reusable_payload_slots(MemoryTier::kHost, cost.block_capacity);
  const std::uint64_t new_host_blocks =
      host_blocks - std::min(host_blocks, reusable_host);
  return new_host_blocks <= host_room / cost.block_capacity;
}

// ---- 阶段准入纯函数(自 window_driver/window_pipeline 移入本 TU,使
// CPU-only 构建可单测;集体决策 admit_window 仍在驱动层) ----

LocalAdmission local_admission(const BlockGroupIterator& it, const WindowSchedule& candidate,
                               const AdmissionInputs& in) {
  const StageDistribution& source = in.source;
  CompressedState& state = in.state;
  const Options& options = in.options;
  const std::uint64_t bpg = in.bpg;
  const std::uint64_t capacity_bound = in.capacity_bound;
  const std::uint64_t window_budget = in.window_budget;
  const int me = in.me;
  const std::uint64_t coexistence_bytes = in.coexistence_bytes;
  const bool transactional = in.transactional;
  const std::uint64_t pending_payload = in.pending_payload;
  const std::uint64_t pending_meta = in.pending_meta;
  const OwnerRegistry* registry = in.registry;
  const StageLocalIndex* local_index = in.local_index;
  const StageAliasPlan* alias_plan = in.alias_plan;
  const bool check_transient = window_budget != 0 || kContractChecks;
  const bool check_persistent =
      options.host_memory_budget_mb != 0 || kContractChecks;
  std::uint64_t w = candidate.group_count();
  std::vector<std::uint64_t> footprints;
  if (check_transient) {
    footprints = transient_footprints(it, candidate, source, state, bpg,
                                      capacity_bound, me, registry, local_index,
                                      alias_plan);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  const std::uint64_t transient_width = w;
  if (check_persistent) {
    const auto costs = persistent_prefix_costs(it, candidate.prefix(w), source, state,
                                               bpg, capacity_bound, me,
                                               transactional, pending_payload, pending_meta,
                                               registry, local_index, alias_plan,
                                               in.current_staging_bytes);
    while (w > 0 && !persistent_admissible(costs[w - 1], options, in.host_occupied_delta)) --w;
  }
  // Any persistent truncation (not only a zero width) may be caused by
  // reclaimable idle pool / pinned staging counted in the host ledger;
  // the driver retries once after reclaiming instead of silently
  // degrading the window width.
  const bool host_pressure = options.host_memory_budget_mb != 0 && w < transient_width;
  // Width uses MIN and prefetch uses AND; packed lexicographic MIN is not
  // a component-wise reduction. Include current and next transient allocations.
  bool pf = true;
  if (window_budget != 0) {
    // Persistent admission may shorten w, but the same prefix retains its
    // executors and per-group footprints.
    const auto next_bytes = std::accumulate(footprints.begin(), footprints.begin() + w,
                                            std::uint64_t{0});
    pf = coexistence_bytes <= window_budget && next_bytes <= window_budget - coexistence_bytes;
  }
  return {w, pf, host_pressure};
}

}  // namespace compqsim
