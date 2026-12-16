// 窗口准入成本核算(纯计算):输入流量计划、逐组瞬态足迹与持久集中
// 前缀成本。集体决策(MIN/AND)留在 window_driver 的 admit_window。
#pragma once

#include <cstdint>
#include <set>
#include <vector>

#include "backend/pauli_orbit_plan.hpp"
#include "communication/exchange.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "core/types.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

// 跨卡 Alias 计划(准入计价与窗口执行共用同一份事实):掩码给出
// group/block/local 三级 xor 配对,distribution 为 owner 组的已发布分布。
struct CrossCardAliasPlan {
  bool active = false;
  pauli_orbit::Mask mask;
  std::uint64_t group_xor = 0;
  std::uint64_t block_xor = 0;
  std::uint64_t local_xor = 0;
  const StageDistribution* distribution = nullptr;
};

struct WindowFlow {
  std::uint64_t expected_arrivals = 0;  // executor 角色:线格式到达的输入块数
  std::vector<communication::OutboundBlocks> outbound;  // 旧持有者 → executor
  std::vector<BlockId> sent_ids;  // 我作为旧持有者发出的块(发送完成后撤销)
  std::set<BlockId> local_input_ids;  // 源与 executor 都是我(不经线格式)
};

// 输入交换的发送意图与流量对价(单计数):到达核对以 expected_arrivals
// 与交换后块数一致为准;发送意图持有指向本地持有块的非拥有指针,
// begin() 打包即拷贝;发送完成的块随后撤销(最后一次使用之后)。
WindowFlow plan_input_flow(const BlockGroupIterator& it, const WindowSchedule& window,
                           const StageDistribution& source, CompressedState& state,
                           std::uint64_t bpg, int me);

// Alias owner 配对谓词(生成与计价共用):owner 组来自较早窗口
// (严格小于本窗首组),才可能已发布并被取包/测量。与 rank 数无关——
// 单卡 b<16 同样进入本地候选测量并分配三块 Host 数组;远端传输在
// 计价处另叠加 R>1 与 holder!=executor 条件。
inline bool owner_from_earlier_window(const CrossCardAliasPlan* cross_card, std::uint64_t group,
                                      std::uint64_t first_group) {
  return cross_card != nullptr && cross_card->active && cross_card->distribution != nullptr &&
         ((group ^ cross_card->group_xor) < first_group);
}

// 本地候选测量的三块 Host 工作数组(input/owner_amps/reconstructed)
// 净容量,单块按振幅计;每本地执行窗口只计一次(组间释放)。
std::uint64_t cross_card_workspace_bytes(std::uint64_t block_amplitudes);

// 单个 owner 传输的峰值增量(共用口径):接收侧帧载荷与解包租约同时
// 存活至 complete(),计 payload + round(payload) + envelope;发送侧
// 计发送帧(payload+envelope),Device 驻留还须计 Host 降级拷贝。
std::uint64_t cross_card_transfer_charge(std::uint64_t payload_bytes, std::uint64_t envelope,
                                         bool receiver, bool sender_device_tier);

// 每组瞬态对价:作为旧持有者的发送(实际载荷),作为 executor(至多一组)
// 的输入接收(上界)+ 输出暂存(capacity_bound,含 Raw 回退,不重复预约)。
// 线格式成帧(消息头摊销按每块最坏)与信封一并计入。跨卡 owner:
// owners_published 为真时发送侧按 destination 实际包长计价、缺失即协议
// 错误;为假(预取预估,owner 尚未发布)用 capacity_bound 上界。
std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state,
    const CompressedState* destination, std::uint64_t bpg, std::uint64_t capacity_bound,
    int me, const CrossCardAliasPlan* cross_card = nullptr, bool owners_published = true);

struct PersistentPrefixCost {
  // 执行期峰值必须容纳的新输出载荷完整块数与单块取整容量。新输出在旧块
  // 释放前分配,因此按块计价设备优先、剩余降级 Host,与写回分配同口径。
  std::uint64_t payload_blocks = 0;
  std::uint64_t block_capacity = 0;
  std::uint64_t host_only = 0;
  // 窗内峰值增量(非持久):跨卡接收租约(整窗持留)+ 本地三块数组 +
  // 发送侧 Device->Host 降级拷贝,与持久成本同时存活时计入 Host 峰值。
  std::uint64_t cross_peak = 0;
};

// Snapshot the same per-group charges for every candidate prefix once.
std::vector<PersistentPrefixCost> persistent_prefix_costs(
    const BlockGroupIterator& it, const WindowSchedule& window, const StageDistribution& source,
    const CompressedState& state, const CompressedState* destination, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me, bool transactional,
    std::uint64_t pending_payload, std::uint64_t pending_meta,
    const CrossCardAliasPlan* cross_card = nullptr, bool owners_published = true);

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

}  // namespace compqsim
