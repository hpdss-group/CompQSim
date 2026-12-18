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

// 输入交换的发送意图与流量对价(单计数):
//   到达核对以 expected_arrivals 与交换后块数一致为准;缺哪块由随后
//   按组绑定的按 id 查找指出。发送意图持有指向本地持有块的非拥有指针:
//   begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
//   登记命中(owner 已在阶段开始送达 executor)的块跳过发送与到达计数,
//   输入由接收端 Owner 缓存提供。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me, const OwnerRegistry* registry) {
  if constexpr (!kContractChecks) {
    // Both the source distribution and the scheduler assign every block to rank zero.
    if (state.shard_size() == 1) return {};
  }
  WindowFlow flow;
  std::map<int, communication::OutboundBlocks> by_dst;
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
        // 线格式从 Host 字节打包:Device 驻留块先降级(每块至多一次)。
        if (state.read_held(id).payload.tier == MemoryTier::kDevice) {
          state.host_materialize(id);
        }
        by_dst[executor].blocks.push_back(&state.read_held(id));
        flow.sent_ids.push_back(id);
      } else if (executor == me) {
        ++flow.expected_arrivals;  // 远端旧持有者发给我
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
    const CompressedState* destination, std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const OwnerRegistry* registry) {
  (void)destination;
  const std::uint64_t envelope = communication::kAliasEnvelopeBytes;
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
    const CompressedState& state, const CompressedState* destination, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me, bool transactional,
    std::uint64_t pending_payload, std::uint64_t pending_meta,
    const OwnerRegistry* registry) {
  (void)destination;
  const std::uint64_t rounded_capacity = memory::MemoryManager::round_capacity(capacity_bound);
  const std::uint64_t envelope = communication::kAliasEnvelopeBytes;
  std::vector<PersistentPrefixCost> prefixes;
  prefixes.reserve(static_cast<std::size_t>(window.group_count()));
  const std::uint64_t pending_blocks =
      pending_payload == 0 ? 0
                           : (pending_payload - 1) / rounded_capacity + 1;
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
  // Idle host slots of the exact rounded capacity are reused by
  // allocate_payload without adding new occupied bytes; only additional
  // physical slots must fit in the remaining Host room (peak coexistence).
  const std::uint64_t reusable_host =
      manager.reusable_payload_slots(MemoryTier::kHost, cost.block_capacity);
  const std::uint64_t new_host_blocks =
      host_blocks - std::min(host_blocks, reusable_host);
  return new_host_blocks <= host_room / cost.block_capacity;
}

}  // namespace compqsim
