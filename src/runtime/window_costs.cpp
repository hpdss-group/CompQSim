#include "runtime/window_costs.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "build_config.hpp"
#include "communication/wire_format.hpp"
#include "memory/memory_manager.hpp"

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
  if (local_index == nullptr) {
    for (std::uint64_t i = 0; i < window.group_count(); ++i) {
      const std::uint64_t g = window.group_at(i);
      const int executor = window.executor_at(i);
      for (std::uint64_t r = 0; r < bpg; ++r) {
        const BlockId id = it.block_id(g, r);
        const int src = source.holder(id);
        const bool hit = registry_hit(registry, id, executor);
        if (hit) {
          if constexpr (kContractChecks) {
            if (executor == me) flow.local_input_ids.insert(id);
          }
          continue;
        }
        if (src == me && executor == me) {
          if constexpr (kContractChecks) flow.local_input_ids.insert(id);
        } else if (src == me) {
          by_dst[executor].blocks.push_back(&state.read_held(id));
          flow.sent_ids.push_back(id);
        } else if (executor == me) {
          ++flow.expected_arrivals;  // 远端旧持有者发给我
        }
      }
    }
  } else {
    const auto held_range = StageLocalIndex::range(local_index->held, window.visit_begin(),
                                                   window.visit_end());
    for (std::size_t k = held_range.first; k < held_range.second; ++k) {
      const auto& entry = local_index->held[k];
      const auto i = entry.visit - window.visit_begin();
      const int executor = window.executor_at(i);
      const bool hit = registry_hit(registry, entry.id, executor);
      if (hit) {
        if constexpr (kContractChecks) {
          if (executor == me) flow.local_input_ids.insert(entry.id);
        }
      } else if (executor == me) {
        if constexpr (kContractChecks) flow.local_input_ids.insert(entry.id);
      } else {
        by_dst[executor].blocks.push_back(&state.read_held(entry.id));
        flow.sent_ids.push_back(entry.id);
      }
    }
    if (const auto local_idx = window.local_index(me)) {
      const std::uint64_t g = window.group_at(*local_idx);
      for (std::uint64_t r = 0; r < bpg; ++r) {
        const BlockId id = it.block_id(g, r);
        if (source.holder(id) != me) {
          if (registry_hit(registry, id, me)) {
            if constexpr (kContractChecks) flow.local_input_ids.insert(id);
          } else {
            ++flow.expected_arrivals;
          }
        }
      }
    }
  }
  for (auto& [dst, out] : by_dst) {
    out.dst = dst;
    flow.outbound.push_back(std::move(out));
  }
  return flow;
}

// ---- 窗口准入(③口径:瞬态完整预约 + 执行后持久集中)----

std::uint64_t owner_transfer_charge(std::uint64_t payload_bytes, std::uint64_t envelope,
                                    bool receiver, bool sender_device_tier) {
  if (receiver)
    return payload_bytes + memory::MemoryManager::round_capacity(payload_bytes) + envelope;
  return payload_bytes + envelope +
         (sender_device_tier ? memory::MemoryManager::round_capacity(payload_bytes) : 0);
}

std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state,
    std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const OwnerRegistry* registry, const StageLocalIndex* local_index) {
  const std::uint64_t envelope = communication::kPacketBlockOverheadBytes;
  if (local_index != nullptr) {
    std::vector<std::uint64_t> footprints(static_cast<std::size_t>(window.group_count()), 0);
    const auto held_range = StageLocalIndex::range(local_index->held, window.visit_begin(),
                                                   window.visit_end());
    for (std::size_t k = held_range.first; k < held_range.second; ++k) {
      const auto& entry = local_index->held[k];
      const auto i = entry.visit - window.visit_begin();
      const int executor = window.executor_at(i);
      if (!registry_hit(registry, entry.id, executor)) {
        footprints[static_cast<std::size_t>(i)] +=
            state.read_held(entry.id).meta.payload_len + envelope;
      }
    }
    if (const auto local_idx = window.local_index(me)) {
      const std::uint64_t g = window.group_at(*local_idx);
      auto& bytes = footprints[static_cast<std::size_t>(*local_idx)];
      for (std::uint64_t r = 0; r < bpg; ++r) {
        const BlockId id = it.block_id(g, r);
        bytes += capacity_bound + envelope;
        if (source.holder(id) != me && !registry_hit(registry, id, me)) {
          bytes += capacity_bound + envelope;
        }
      }
    }
    return footprints;
  }
  std::vector<std::uint64_t> footprints;
  footprints.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t i = 0; i < window.group_count(); ++i) {
    const std::uint64_t g = window.group_at(i);
    std::uint64_t bytes = 0;
    const int executor = window.executor_at(i);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool held_here = source.holder(id) == me;
      const bool hit = registry_hit(registry, id, executor);
      if (held_here && !hit) {
        bytes += state.read_held(id).meta.payload_len + envelope;  // 发送(实际)
      }
      if (executor == me) {
        bytes += capacity_bound + envelope;  // 接收(上界)或输出暂存
        if (!held_here && !hit) {
          bytes += capacity_bound + envelope;  // 远端输入的接收
        }
      }
    }
    footprints.push_back(bytes);
  }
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
      pending_payload == 0 ? 0
                           : (pending_payload - 1) / rounded_capacity + 1;
  if (local_index != nullptr) {
    const auto w = static_cast<std::size_t>(window.group_count());
    std::vector<std::uint64_t> delta_peak(w, 0), delta_host(w, 0);
    const auto held_range = StageLocalIndex::range(local_index->held, window.visit_begin(),
                                                   window.visit_end());
    for (std::size_t k = held_range.first; k < held_range.second; ++k) {
      const auto& entry = local_index->held[k];
      const auto i = static_cast<std::size_t>(entry.visit - window.visit_begin());
      const int executor = window.executor_at(i);
      if (executor != me && !registry_hit(registry, entry.id, executor)) {
        const auto& block = state.read_held(entry.id);
        if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
          delta_host[i] += memory::MemoryManager::round_capacity(block.meta.payload_len);
        delta_host[i] += block.meta.payload_len + envelope;
      }
    }
    if (const auto local_idx = window.local_index(me)) {
      const std::uint64_t g = window.group_at(*local_idx);
      const auto li = static_cast<std::size_t>(*local_idx);
      for (std::uint64_t r = 0; r < bpg; ++r) {
        const BlockId id = it.block_id(g, r);
        const bool held_here = source.holder(id) == me;
        const bool hit = registry_hit(registry, id, me);
        const bool replaces_block = !transactional && state.is_held(id);
        ++delta_peak[li];
        if (!replaces_block) delta_host[li] += memory::kBlockMetaOverheadBytes;
        if (!held_here && !hit) {
          delta_host[li] += capacity_bound + envelope + rounded_capacity +
                            sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
        }
      }
    }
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
  std::vector<PersistentPrefixCost> prefixes;
  prefixes.reserve(static_cast<std::size_t>(window.group_count()));
  std::uint64_t peak_blocks = pending_blocks;
  std::uint64_t host_only = pending_meta;
  for (std::uint64_t i = 0; i < window.group_count(); ++i) {
    const std::uint64_t g = window.group_at(i);
    const bool execute_here = window.executor_at(i) == me;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool held_here = source.holder(id) == me;
      const bool hit = registry_hit(registry, id, window.executor_at(i));
      if (execute_here) {
        const bool replaces_block = !transactional && state.is_held(id);
        // New outputs are allocated while the old blocks are still live; the
        // peak includes every new output block and old capacity is not reused
        // for admission.
        ++peak_blocks;
        if (!replaces_block)
          host_only += memory::kBlockMetaOverheadBytes;
        if (!held_here && !hit) {
          // The incoming frame and decoded payload coexist until complete().
          // 登记命中副本的帧已在阶段起始计价,此处不重复扣除。
          host_only += capacity_bound + envelope + rounded_capacity +
                       sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
        }
      } else if (held_here && !hit) {
        const auto& block = state.read_held(id);
        if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
          host_only += memory::MemoryManager::round_capacity(block.meta.payload_len);
        host_only += block.meta.payload_len + envelope;
      }
    }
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

}  // namespace compqsim
