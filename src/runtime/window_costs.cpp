#include "runtime/window_costs.hpp"
#include "runtime/window_contracts.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

#include "build_config.hpp"
#include "communication/wire_format.hpp"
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
std::uint64_t cross_card_workspace_bytes(std::uint64_t block_amplitudes) {
  return 3 * block_amplitudes * sizeof(StateAmplitude);
}

std::uint64_t cross_card_transfer_charge(std::uint64_t payload_bytes, std::uint64_t envelope,
                                         bool receiver, bool sender_device_tier) {
  if (receiver)
    return payload_bytes + memory::MemoryManager::round_capacity(payload_bytes) + envelope;
  return payload_bytes + envelope +
         (sender_device_tier ? memory::MemoryManager::round_capacity(payload_bytes) : 0);
}

namespace {

// 单个跨卡 owner 槽的共用事实(瞬态与持久两条计价路径共用):holder
// 分类、接收/发送方向与 destination 已发布块的来源选择。计价口径
// (上界/实际长/是否计降级拷贝)仍由各站点按自身规则决定,不在此合并。
struct CrossCardOwnerFact {
  bool receiver = false;  // executor==本rank 且 owner 在远端
  bool sender = false;    // 本rank 持有 owner 且 executor 是远端
  // destination 中已发布的 owner 块(仅发送侧查找;未发布口径不抛错,
  // owners_published 时缺失即由本函数报协议错误,与原两站点文案一致)。
  const compression::CompressedBlock* destination_owner = nullptr;
};

CrossCardOwnerFact cross_card_owner_fact(
    BlockId owner_id, const CrossCardAliasPlan& cross_card, bool executor_is_me, int me,
    std::uint64_t shard_size, const CompressedState* destination, bool owners_published) {
  CrossCardOwnerFact fact;
  if (shard_size <= 1) return fact;
  const int holder = cross_card.distribution->holder(owner_id);
  fact.receiver = executor_is_me && holder != me;
  fact.sender = !executor_is_me && holder == me;
  if (fact.sender) {
    if (destination != nullptr && destination->is_held(owner_id))
      fact.destination_owner = &destination->read_held(owner_id);
    if (owners_published && fact.destination_owner == nullptr)
      throw std::runtime_error(
          "compqsim: protocol: alias owner packet is not yet published: " +
          std::to_string(owner_id));
  }
  return fact;
}

}  // namespace

std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state,
    const CompressedState* destination, std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const CrossCardAliasPlan* cross_card, bool owners_published) {
  const std::uint64_t envelope = communication::kAliasEnvelopeBytes;
  std::vector<std::uint64_t> footprints;
  footprints.reserve(static_cast<std::size_t>(window.group_count()));
  const std::uint64_t shard_size =
      destination != nullptr ? destination->shard_size() : state.shard_size();
  bool workspace_charged = false;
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
    // 跨卡 Alias owner 配对(较早窗口已发布时本窗逐槽计价):
    // 远端传输仅 R>1——接收侧本地无法读取远端实际包长,用容量上界;
    // 发送侧(holder==本rank)按 destination 已发布实际包长,缺失为协议
    // 错误(owners_published 时);未发布(预取预估)用容量上界。
    // 本地候选工作区与 rank 数无关:executor==本rank 时整窗计一次三块数组
    // (记入首个符合组,峰值口径)。
    const std::vector<OwnerRequest> owner_requests(
        cross_card != nullptr
            ? cross_card_group_owner_requests(it, g, window.first_group(), *cross_card, executor)
            : std::vector<OwnerRequest>{});
    if (!owner_requests.empty()) {
      for (const auto& request : owner_requests) {
        const CrossCardOwnerFact fact = cross_card_owner_fact(
            request.owner, *cross_card, executor == me, me, shard_size, destination, owners_published);
        if (fact.receiver) {
          bytes += cross_card_transfer_charge(capacity_bound, envelope, true, false);
        } else if (fact.sender) {
          if (owners_published) {
            const auto& owner = *fact.destination_owner;
            bytes += cross_card_transfer_charge(owner.meta.payload_len, envelope, false,
                                                owner.payload.tier == MemoryTier::kDevice);
          } else {
            bytes += cross_card_transfer_charge(capacity_bound, envelope, false, true);
          }
        }
      }
      if (executor == me && !workspace_charged) {
        bytes += cross_card_workspace_bytes(it.layout().block_amplitudes());
        workspace_charged = true;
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
    const CrossCardAliasPlan* cross_card, bool owners_published) {
  const auto rounded_capacity = memory::MemoryManager::round_capacity(capacity_bound);
  const std::uint64_t envelope = communication::kAliasEnvelopeBytes;
  std::vector<PersistentPrefixCost> prefixes;
  prefixes.reserve(static_cast<std::size_t>(window.group_count()));
  const std::uint64_t pending_blocks =
      pending_payload == 0 ? 0
                           : (pending_payload - 1) / rounded_capacity + 1;
  std::uint64_t peak_blocks = pending_blocks;
  std::uint64_t host_only = pending_meta;
  const std::uint64_t shard_size =
      destination != nullptr ? destination->shard_size() : state.shard_size();
  std::uint64_t cross_received = 0;
  bool cross_workspace = false;
  for (std::uint64_t g = window.first_group(); g < window.end_group(); ++g) {
    const bool execute_here = window.executor(g) == me;
    for (std::uint64_t r = 0; r < bpg; ++r) {
      const BlockId id = it.block_id(g, r);
      const bool held_here = source.holder(id) == me;
      if (execute_here) {
        const bool replaces_block = !transactional && state.is_held(id);
        // New outputs are allocated while the old blocks are still live; the
        // peak includes every new output block and old capacity is not reused
        // for admission.
        ++peak_blocks;
        if (!replaces_block)
          host_only += memory::kBlockMetaOverheadBytes;
        if (!held_here) {
          // The incoming frame and decoded payload coexist until complete().
          host_only += capacity_bound + envelope + rounded_capacity +
                       sizeof(compression::CompressedBlock) + 4 * sizeof(void*);
        }
      } else if (held_here) {
        const auto& block = state.read_held(id);
        if (block.payload.tier == MemoryTier::kDevice && block.meta.payload_len)
          host_only += memory::MemoryManager::round_capacity(block.meta.payload_len);
        host_only += block.meta.payload_len + envelope;
      }
    }
    // 跨卡峰值增量:远端接收租约整窗持留(按容量上界,接收方本地不可读
    // 远端实际长)、本地三块数组(整窗一次)、发送侧 Device 降级拷贝
    // (按 destination 实际长;已发布却缺失同瞬态口径为协议错误)。
    const std::vector<OwnerRequest> owner_requests_p(
        cross_card != nullptr
            ? cross_card_group_owner_requests(it, g, window.first_group(), *cross_card,
                                              window.executor(g))
            : std::vector<OwnerRequest>{});
    if (!owner_requests_p.empty()) {
      if (execute_here) cross_workspace = true;
      for (const auto& request : owner_requests_p) {
        const CrossCardOwnerFact fact = cross_card_owner_fact(
            request.owner, *cross_card, execute_here, me, shard_size, destination, owners_published);
        if (fact.receiver) {
          cross_received += cross_card_transfer_charge(capacity_bound, envelope, true, false);
        } else if (fact.sender) {
          if (owners_published) {
            const auto& owner = *fact.destination_owner;
            cross_received += cross_card_transfer_charge(
                owner.meta.payload_len, envelope, false,
                owner.payload.tier == MemoryTier::kDevice && owner.meta.payload_len != 0);
          } else {
            const bool device_tier =
                fact.destination_owner == nullptr ||
                fact.destination_owner->payload.tier == MemoryTier::kDevice;
            cross_received +=
                cross_card_transfer_charge(capacity_bound, envelope, false, device_tier);
          }
        }
      }
    }
    const std::uint64_t cross_peak =
        cross_received +
        (cross_workspace ? cross_card_workspace_bytes(it.layout().block_amplitudes()) : 0);
    prefixes.push_back({peak_blocks, rounded_capacity, host_only, cross_peak});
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
  const std::uint64_t host_peak =
      cost.cross_peak > std::numeric_limits<std::uint64_t>::max() - cost.host_only
          ? std::numeric_limits<std::uint64_t>::max()
          : cost.host_only + cost.cross_peak;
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
