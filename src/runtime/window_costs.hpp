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

// 每组瞬态对价:作为旧持有者的发送(实际载荷),作为 executor(至多一组)
// 的输入接收(上界)+ 输出暂存(capacity_bound,含 Raw 回退,不重复预约)。
std::vector<std::uint64_t> transient_footprints(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me,
    const CrossCardAliasPlan* cross_card = nullptr);

struct PersistentPrefixCost {
  std::uint64_t payload;
  std::uint64_t host_only;
};

// Snapshot the same per-group charges for every candidate prefix once.
std::vector<PersistentPrefixCost> persistent_prefix_costs(
    const BlockGroupIterator& it, const WindowSchedule& window,
    const StageDistribution& source, const CompressedState& state, std::uint64_t bpg,
    std::uint64_t capacity_bound, int me, bool transactional,
    std::uint64_t pending_payload, std::uint64_t pending_meta);

// 持久集中可容纳性:after ≤ 设备余量 + Host 余量(设备先行、溢出 Host
// 的可完成路径;Host 预算 0 = 不限)。上界在准入时点一次确定。
bool persistent_admissible(const PersistentPrefixCost& cost, const Options& options);

}  // namespace compqsim
