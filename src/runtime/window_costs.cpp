#include "runtime/window_costs.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

#include "build_config.hpp"
#include "communication/wire_format.hpp"
#include "memory/memory_manager.hpp"
#include "state/orbit_alias_table.hpp"
#include "runtime/window_admission.hpp"
#include "runtime/window_driver.hpp"

namespace compqsim {

namespace {
bool registry_hit(const OwnerRegistry* registry, BlockId id, int dest) {
  return registry != nullptr && registry->count({id, dest}) != 0;
}
}  // namespace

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
//   登记命中(owner 已在阶段开始送达 executor)的块跳过发送与到达计数,
//   输入由接收端 Owner 缓存提供。
namespace {

// 统一遍历窗口内“本 rank 持有块”与“本 rank 执行组块”两类访问，消除
// local_index != nullptr 与 nullptr 两套镜像业务循环。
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

}  // namespace

WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me, const OwnerRegistry* registry,
                           const StageLocalIndex* local_index) {
  if constexpr (!kContractChecks) {
    // Both the source distribution and the scheduler assign every block to rank zero.
    if (state.shard_size() == 1) return {};
  }
  WindowFlow flow;
  std::map<int, communication::OutboundBlocks> by_dst;
  for_each_window_held(it, window, source, bpg, me, local_index,
                       [&](std::uint64_t /*i*/, int executor, BlockId id) {
                         const bool hit = registry_hit(registry, id, executor);
                         if (hit || executor == me) {
                           if constexpr (kContractChecks) {
                             if (executor == me) flow.local_input_ids.insert(id);
                           }
                         } else {
                           by_dst[executor].blocks.push_back(&state.read_held(id));
                           flow.sent_ids.push_back(id);
                         }
                       });
  for_each_window_local_group(it, window, bpg, me, local_index,
                              [&](std::uint64_t /*i*/, BlockId id) {
                                if (source.holder(id) == me) return;
                                if (registry_hit(registry, id, me)) {
                                  if constexpr (kContractChecks) flow.local_input_ids.insert(id);
                                } else {
                                  ++flow.expected_arrivals;  // 远端旧持有者发给我
                                }
                              });
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    flow.outbound.push_back(std::move(out));
  }
  return flow;
}

// ---- 窗口准入(③口径:瞬态完整预约 + 执行后持久集中)----

std::uint64_t owner_transfer_charge(std::uint64_t payload_bytes, std::uint64_t envelope,
                                    bool receiver, bool sender_device_tier) {
  const std::uint64_t rounded =
      payload_bytes == 0 ? 0 : memory::MemoryManager::round_capacity(payload_bytes);
  if (receiver) return payload_bytes + rounded + envelope;
  return payload_bytes + envelope + (sender_device_tier ? rounded : 0);
}

std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state,
    std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const OwnerRegistry* registry, const StageLocalIndex* local_index) {
  const std::uint64_t envelope = communication::kPacketBlockOverheadBytes;
  std::vector<std::uint64_t> footprints(static_cast<std::size_t>(window.group_count()), 0);
  for_each_window_held(it, window, source, bpg, me, local_index,
                       [&](std::uint64_t i, int executor, BlockId id) {
                         if (!registry_hit(registry, id, executor)) {
                           footprints[static_cast<std::size_t>(i)] +=
                               state.read_held(id).meta.payload_len + envelope;
                         }
                       });
  for_each_window_local_group(it, window, bpg, me, local_index,
                              [&](std::uint64_t i, BlockId id) {
                                auto& bytes = footprints[static_cast<std::size_t>(i)];
                                bytes += capacity_bound + envelope;
                                if (source.holder(id) != me && !registry_hit(registry, id, me)) {
                                  bytes += capacity_bound + envelope;
                                }
                              });
  return footprints;
}

// Snapshot the same per-group charges for every candidate prefix once.
std::vector<PersistentPrefixCost> persistent_prefix_costs(
    const BlockGroupIterator& it, const WindowSchedule& window, const StageDistribution& source,
    const CompressedState& state, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me, bool transactional,
    std::uint64_t pending_payload, std::uint64_t pending_meta,
    const OwnerRegistry* registry, const StageLocalIndex* local_index) {
  const std::uint64_t rounded_capacity = memory::MemoryManager::round_capacity(capacity_bound);
  const std::uint64_t envelope = communication::kPacketBlockOverheadBytes;
  const std::uint64_t pending_blocks =
      pending_payload == 0 ? 0 : (pending_payload - 1) / rounded_capacity + 1;
  const auto w = static_cast<std::size_t>(window.group_count());
  std::vector<std::uint64_t> delta_peak(w, 0), delta_host(w, 0);
  for_each_window_held(it, window, source, bpg, me, local_index,
                       [&](std::uint64_t i, int executor, BlockId id) {
                         if (executor != me && !registry_hit(registry, id, executor)) {
                           const auto& block = state.read_held(id);
                           if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
                             delta_host[static_cast<std::size_t>(i)] +=
                                 memory::MemoryManager::round_capacity(block.meta.payload_len);
                           delta_host[static_cast<std::size_t>(i)] +=
                               block.meta.payload_len + envelope;
                         }
                       });
  for_each_window_local_group(it, window, bpg, me, local_index,
                              [&](std::uint64_t i, BlockId id) {
                                const auto idx = static_cast<std::size_t>(i);
                                const bool held_here = source.holder(id) == me;
                                const bool hit = registry_hit(registry, id, me);
                                const bool replaces_block = !transactional && state.is_held(id);
                                ++delta_peak[idx];
                                if (!replaces_block)
                                  delta_host[idx] += memory::kBlockMetaOverheadBytes;
                                if (!held_here && !hit) {
                                  delta_host[idx] += capacity_bound + envelope + rounded_capacity +
                                                     sizeof(compression::CompressedBlock) +
                                                     4 * sizeof(void*);
                                }
                              });
  std::vector<PersistentPrefixCost> prefixes;
  prefixes.reserve(w);
  std::uint64_t peak_blocks = pending_blocks;
  std::uint64_t host_only = pending_meta;
  for (std::size_t i = 0; i < w; ++i) {
    peak_blocks += delta_peak[i];
    host_only += delta_host[i];
    prefixes.push_back({peak_blocks, rounded_capacity, host_only});
  }
  return prefixes;
}

// 持久集中可容纳性:after ≤ 设备余量 + Host 余量(设备先行、溢出 Host
// 的可完成路径;Host 预算 0 = 不限)。上界在准入时点一次确定。
std::uint64_t host_room_bytes(const Options& options) {
  if (options.host_memory_budget_mb == 0)
    return std::numeric_limits<std::uint64_t>::max();
  const std::uint64_t budget = options.host_memory_budget_mb << 20;
  const std::uint64_t occupied =
      memory::MemoryManager::instance().host_usage().occupied_bytes();
  return budget > occupied ? budget - occupied : 0;
}

bool stage_owner_fetch_admissible(std::uint64_t increment, const Options& options) {
  return increment <= host_room_bytes(options);
}

bool persistent_admissible(const PersistentPrefixCost& cost, const Options& options) {
  auto& manager = memory::MemoryManager::instance();
  std::uint64_t host_room = host_room_bytes(options);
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

StageOwnerPricing price_stage_owners(
    const std::vector<orbit_alias_table::Record>& alias_table,
    const StageDistribution& current, const StageDistribution& next, const CompressedState& state,
    const Options& options, const StateLayout& layout, int me) {
  StageOwnerPricing pricing;
  // 请求在构造端按首次出现顺序去重一次:计价与后续定向传输读同一份
  // 序列;窗口请求按组内互异块 id 生成,两个生成端都保证 (owner,
  // requester) 唯一,传输端不再二次去重。
  OwnerRegistry seen_requests;
  seen_requests.reserve(alias_table.size());
  for (const auto& entry : alias_table) {
    const int executor = next.holder(entry.alias);
    if (current.holder(entry.owner) == executor) {
      // Locally served read: the executor reloads the owner from the
      // owner holder's source state, so retirement must gate on it.
      pricing.local_refs.emplace_back(entry.alias, entry.owner);
    } else {
      // Remote read: discharged by the targeted transfer below.
      if (seen_requests.insert({entry.owner, executor}).second)
        pricing.requests.emplace_back(entry.owner, executor);
    }
  }
  if (options.host_memory_budget_mb != 0 && !pricing.requests.empty()) {
    const std::uint64_t envelope = communication::kPacketBlockOverheadBytes;
    // Options.representation 经校验仅 native/raw,二者编码上界恒为整块字节数。
    const std::uint64_t cap = layout.block_bytes();
    std::uint64_t increment = 0;
    for (const auto& [owner, requester] : pricing.requests) {
      const int holder = current.holder(owner);
      if (requester == me && holder != me) {
        increment += owner_transfer_charge(cap, envelope, true, false);
      } else if (holder == me && requester != me && state.is_held(owner)) {
        const auto& owner_block = state.read_held(owner);
        increment += owner_transfer_charge(
            owner_block.meta.payload_len, envelope, false,
            owner_block.payload.tier == MemoryTier::kDevice);
      }
    }
    pricing.increment = increment;
    std::uint64_t room = host_room_bytes(options);
    if (increment > room) {
      memory::MemoryManager::instance().reclaim_idle(false);
      room = host_room_bytes(options);
    }
    if (increment > room)
      pricing.error = "alias owner fetch exceeds the host budget";
  }
  pricing.registry = std::move(seen_requests);
  return pricing;
}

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
  const bool check_transient = window_budget != 0 || kContractChecks;
  const bool check_persistent =
      options.host_memory_budget_mb != 0 || kContractChecks;
  std::uint64_t w = candidate.group_count();
  std::vector<std::uint64_t> footprints;
  if (check_transient) {
    footprints = transient_footprints(it, candidate, source, state, bpg,
                                      capacity_bound, me, registry, local_index);
    w = longest_admissible_prefix(footprints, window_budget);
  }
  if (check_persistent) {
    const auto costs = persistent_prefix_costs(it, candidate.prefix(w), source, state,
                                               bpg, capacity_bound, me,
                                               transactional, pending_payload, pending_meta,
                                               registry, local_index);
    while (w > 0 && !persistent_admissible(costs[w - 1], options)) --w;
  }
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
  return {w, pf};
}

}  // namespace compqsim
