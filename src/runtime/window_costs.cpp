#include "runtime/window_costs.hpp"

#include <algorithm>
#include <limits>

#include "build_config.hpp"
#include "communication/wire_format.hpp"
#include "compression/envelope_format.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim {

// 输入交换的发送意图与流量对价(单计数):
//   到达核对以 expected_arrivals 与交换后块数一致为准;缺哪块由随后
//   按组绑定的按 id 查找指出。发送意图持有指向本地持有块的非拥有指针:
//   begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me) {
  if constexpr (!kContractChecks) {
    // Both the source distribution and the scheduler assign every block to rank zero.
    if (state.shard_size() == 1) return {};
  }
  WindowFlow flow;
  std::map<int, communication::OutboundBlocks> by_dst;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const int src = source.holder(id);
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

// 每组瞬态对价:作为旧持有者的发送(实际载荷),作为 executor(至多一组)
// 的输入接收(上界)+ 输出暂存(capacity_bound,含 Raw 回退,不重复预约)。
// 线格式成帧(消息头摊销按每块最坏)与信封一并计入。
std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me, const CrossCardAliasPlan* cross_card) {
  const std::uint64_t envelope = communication::kMessageHeaderSize +
                                 compression::kEnvelopePrefixSize + compression::kOrbitAliasParamsBytes;
  std::vector<std::uint64_t> footprints;
  footprints.reserve(static_cast<std::size_t>(window.group_count()));
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    std::uint64_t bytes = 0;
    const int executor = window.executor(g);
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool held_here = source.holder(id) == me;
      if (held_here) {
        bytes += state.read_held(id).meta.payload_len + envelope;  // 发送(实际)
      }
      if (executor == me) {
        bytes += capacity_bound + envelope;  // 接收(上界)或输出暂存
        if (!held_here) {
          bytes += capacity_bound + envelope;  // 远端输入的接收
        }
      }
    }
    // 跨卡 Alias owner 取包(窗口入口整批 fetch,与普通输入共存):
    // owner 组已发布(groups < first_group)时,本窗每槽按配对 owner 计价——
    // executor 侧为接收上界(capacity_bound+帧,解码缓冲整窗持留),
    // 发送侧(holder≠executor)为实际载荷或上界。与 fetch 的 (owner,
    // requester) 去重相比此为上界,和其余瞬态项同一保守口径。
    if (cross_card != nullptr && cross_card->active && cross_card->distribution != nullptr &&
        window.first_group() > 0 && (g ^ cross_card->group_xor) < window.first_group()) {
      for (std::uint64_t r = 0; r < bpg; ++r) {
        const BlockId owner_id = it.block_id(g, r) ^ cross_card->block_xor;
        const int holder = cross_card->distribution->holder(owner_id);
        if (executor == me && holder != me) {
          bytes += capacity_bound + envelope;
        } else if (holder == me && executor != me) {
          bytes += (state.is_held(owner_id) ? state.read_held(owner_id).meta.payload_len
                                            : capacity_bound) +
                   envelope;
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
    const CompressedState& state, std::uint64_t bpg, std::uint64_t capacity_bound, int me,
    bool transactional, std::uint64_t pending_payload, std::uint64_t pending_meta) {
  const auto rounded_capacity = memory::MemoryManager::round_capacity(capacity_bound);
  const std::uint64_t envelope = communication::kMessageHeaderSize +
      compression::kEnvelopePrefixSize + compression::kOrbitAliasParamsBytes;
  std::vector<PersistentPrefixCost> prefixes;
  prefixes.reserve(static_cast<std::size_t>(window.group_count()));
  std::int64_t running = 0;
  std::uint64_t host_only = pending_meta;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const bool execute_here = window.executor(g) == me;
    std::int64_t delta = 0;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool held_here = source.holder(id) == me;
      if (execute_here) {
        const bool replaces_block = !transactional && state.is_held(id);
        const auto held_capacity = replaces_block ? state.read_held(id).payload.capacity : 0;
        delta += static_cast<std::int64_t>(rounded_capacity) - static_cast<std::int64_t>(held_capacity);
        if (!replaces_block)
          host_only += sizeof(compression::CompressedBlock) + sizeof(BlockId) + 4 * sizeof(void*);
        if (!held_here) {
          // The incoming frame and decoded payload coexist until complete().
          host_only += capacity_bound + envelope + rounded_capacity +
                       sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
        }
      } else if (held_here) {
        const auto& block = state.read_held(id);
        if (!transactional)
          delta -= static_cast<std::int64_t>(block.payload.capacity);
        if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
          host_only += memory::MemoryManager::round_capacity(block.meta.payload_len);
        host_only += block.meta.payload_len + envelope;
      }
    }
    // Released capacity can be reused by later groups. Clamp at each group.
    running = std::max(std::int64_t{0}, running + delta);
    prefixes.push_back({static_cast<std::uint64_t>(running) + pending_payload, host_only});
  }
  return prefixes;
}

// 持久集中可容纳性:after ≤ 设备余量 + Host 余量(设备先行、溢出 Host
// 的可完成路径;Host 预算 0 = 不限)。上界在准入时点一次确定。
bool persistent_admissible(const PersistentPrefixCost& cost, const Options& options) {
  auto& manager = memory::MemoryManager::instance();
  std::uint64_t device_room = 0;
  if (manager.has_device_allocator(options.device_id)) {
    device_room =
        manager.device_usage(options.device_id, options.device_memory_budget_mb).room_bytes();
  }
  std::uint64_t host_room = std::numeric_limits<std::uint64_t>::max();
  if (options.host_memory_budget_mb != 0) {
    const std::uint64_t used = manager.host_usage().occupied_bytes();
    const std::uint64_t budget = options.host_memory_budget_mb << 20;
    host_room = budget > used ? budget - used : 0;
  }
  if (cost.host_only > host_room) return false;
  host_room -= cost.host_only;
  const std::uint64_t total_room =
      device_room > std::numeric_limits<std::uint64_t>::max() - host_room
          ? std::numeric_limits<std::uint64_t>::max()
          : device_room + host_room;
  return cost.payload <= total_room;
}

}  // namespace compqsim
