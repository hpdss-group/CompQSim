// 窗口准入成本核算(纯计算):输入流量计划、逐组瞬态足迹与持久集中
// 前缀成本。集体决策(MIN/AND)留在 window_driver 的 admit_window。
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compqsim/options.hpp"
#include "communication/exchange.hpp"
#include "core/layout.hpp"
#include "core/types.hpp"
#include "runtime/distribution.hpp"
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

struct WindowFlow {
  std::uint64_t expected_arrivals = 0;  // executor 角色:线格式到达的输入块数
  std::vector<communication::OutboundBlocks> outbound;  // 旧持有者 → executor
  std::vector<BlockId> sent_ids;  // 我作为旧持有者发出的块(发送完成后撤销)
  std::set<BlockId> local_input_ids;  // 源与 executor 都是我(不经线格式)
};

// Stage 级本地索引(仅含本 rank 持有或须由本 rank 退休的块,O(num_blocks / R)):
// 按 (visit, slot, id) 升序,支持各窗口 O(local_in_window + bpg) 稀疏查询。
struct StageLocalIndex {
  struct Entry {
    std::uint64_t visit = 0;
    std::uint64_t slot = 0;
    BlockId id = 0;
  };

  std::vector<Entry> held;  // 本 rank 当前 state 持有的全部块
  // alias_table 中本 rank 不持有的 alias_id(按 id 去重后与 held 取差),
  // 与 held 同序。退休集合 = held ∪ retire_extra,两段不相交、各 id
  // 恰一次;held 不再整份拷贝进退休集合(Raw 模式下旧实现纯浪费一倍)。
  std::vector<Entry> retire_extra;

  static StageLocalIndex build(
      const BlockGroupIterator& it, const StageSchedule& schedule,
      const CompressedState& state,
      const std::vector<std::pair<BlockId, BlockId>>* alias_table = nullptr);

  static std::pair<std::size_t, std::size_t> range(
      const std::vector<Entry>& entries, std::uint64_t visit_begin,
      std::uint64_t visit_end) noexcept;
};

// 输入交换的发送意图与流量对价(单计数):到达核对以 expected_arrivals
// 与交换后块数一致为准;发送意图持有指向本地持有块的非拥有指针,
// begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me,
                           const OwnerRegistry* registry = nullptr,
                           const StageLocalIndex* local_index = nullptr);

// 单个阶段起始 owner 传输的峰值增量(共用口径):接收侧帧载荷与解包租约同时
// 存活至 complete(),计 payload + round(payload) + envelope;发送侧
// 计发送帧(payload+envelope),Device 驻留还须计 Host 降级拷贝。
std::uint64_t owner_transfer_charge(std::uint64_t payload_bytes, std::uint64_t envelope,
                                    bool receiver, bool sender_device_tier);

// 每组瞬态对价:作为旧持有者的发送(实际载荷),作为 executor(至多一组)
// 的输入接收(上界)+ 输出暂存(capacity_bound,含 Raw 回退,不重复预约)。
// 线格式成帧(消息头摊销按每块最坏)与信封一并计入。登记命中的块不计
// 普通发送/接收份额(副本已在阶段起始计价并整阶段留存)。
std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state,
    std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const OwnerRegistry* registry = nullptr,
    const StageLocalIndex* local_index = nullptr);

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
    const StageLocalIndex* local_index = nullptr);

// Host 余量:预算为 0 时不限(返回 ∞),否则 max(预算-当前占用, 0)。
// 准入预检/权威复核/取包计价同口径共用。
std::uint64_t host_room_bytes(const Options& options);

// 持久集中可容纳性:先扣除 Host 瞬态峰值,再按完整块计算设备层可接收
// 块数,剩余块必须在 Host 余量内(设备先行、溢出 Host 的可完成路径;
// Host 预算 0 = 不限)。上界在准入时点一次确定。
bool persistent_admissible(const PersistentPrefixCost& cost, const Options& options);

// 阶段起始 owner 取包的权威复核:质量缓冲预订后以当前 Host 占用检查
// 取包峰值增量是否仍在余量内(与取包前的预检合并判断,非两次独立通过)。
bool stage_owner_fetch_admissible(std::uint64_t increment, const Options& options);

// 纯本地准入计算(无集体、无 trace):瞬态最长可容纳前缀 → 持久前缀
// 截断 → 预取共存判定。集体决定(MIN/AND)留在 admit_window;本函数可
// 脱离 MPI 单测。
struct LocalAdmission {
  std::uint64_t width = 0;
  bool prefetch_ok = true;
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
};

LocalAdmission local_admission(const BlockGroupIterator& it, const WindowSchedule& candidate,
                               const AdmissionInputs& in);

// 阶段起始跨卡 owner 计价(纯本地计算):别名表分类为本地引用(执行者
// 本地读 owner 源态)与远程请求(定向取回),并核算远程取回的新租约+帧
// 共存增量与 Host 预算 room 的判定。取包本身与预订集体仍由驱动在原
// 时点执行,本函数不发起交换。
struct StageOwnerPricing {
  std::vector<std::pair<BlockId, BlockId>> local_refs;
  std::vector<std::pair<BlockId, int>> requests;
  OwnerRegistry registry;  // 去重后的 (owner, dest) 登记,与 requests 同源同内容
  std::uint64_t increment = 0;
  std::string error;
};

StageOwnerPricing price_stage_owners(
    const std::vector<orbit_alias_table::Record>& alias_table,
    const StageDistribution& current, const StageDistribution& next, const CompressedState& state,
    const Options& options, const StateLayout& layout, int me);

}  // namespace compqsim
