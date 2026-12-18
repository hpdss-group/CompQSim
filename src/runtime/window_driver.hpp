// 有界组窗口执行驱动:
// 每 Stage 按组序升序切窗口(每 executor 至多一组),窗口内
//   集体准入(最长可容纳前缀,Allreduce MIN/AND)
//   → 输入交换(当前 holder→executor,经 BlockExchange)
//   → 各 executor 复用 execute_group(编码进 → 编码出)
//   → executor 发布输出,成为下一分布的新 holder(无固定回送)
//   → Stage 完成不变量核对
// 输入交换以块数单计数核对收发集合(缺失/多余/重复均为计数不符,
// 两构建一致);缺哪块由 executor 侧按 id 查找指出。
// 窗口输入交换本身即同步点;Stage 屏障语义由交换边界承担(进入下一
// 窗口前本 rank 无未完成设备工作与通信请求)。
//
// 错误分类:
//   - std::invalid_argument = 协调性配置不可行(窗口预算/Host 预算),
//     各 rank 在安全点一致抛出,走普通异常路径;
//   - std::runtime_error = 协议类不可恢复错误(意外块/重复块),由
//     simulate 装配层转 MPI_Abort。
#pragma once

#include <complex>
#include <cstddef>
#include <string>

#include "backend/execution_context.hpp"
#include "backend/pauli_orbit_plan.hpp"
#include "communication/exchange.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/distribution.hpp"
#include "state/orbit_alias_table.hpp"
#include "runtime/window_costs.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

// 集体入口:所有 rank 以相同 plan/state 分片身份调用。state 的
// shard_rank/shard_size 即 MPI rank/size(由 simulate 装配层保证)。
// exchange 必须是与会话一致端点(MpiBlockExchange)。scheduler 提供
// executor 分配(装配层构造,测试可注入非默认策略;SPMD 前提:各 rank
// 一致)。窗口内阶段(输入交换/组计算/发布)共用同一份 WindowSchedule
// 不可变快照。
// 阶段边界采集回调(仅测试):每阶段认证提交后、下一阶段开始前以当前
// state 回调一次。默认空 = 生产路径不触发。
using StageCaptureFn = void (*)(void* user, std::size_t stage,
                                const CompressedState& state);

StageDistribution execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                         const Options& options, ExecutionContext& context,
                         communication::BlockExchange& exchange,
                         const WindowScheduler& scheduler,
                         const compression::RuntimeSwitches& switches,
                         const std::vector<pauli_orbit::Mask>* orbit_masks = nullptr,
                         std::complex<double>* common_phase = nullptr,
                         StageCaptureFn stage_capture = nullptr,
                         void* stage_capture_user = nullptr);

// 纯本地准入计算(无集体、无 trace):瞬态最长可容纳前缀 → 持久前缀
// 截断 → 预取共存判定。集体决定(MIN/AND)留在 admit_window;本函数可
// 脱离 MPI 单测。
struct LocalAdmission {
  std::uint64_t width = 0;
  bool prefetch_ok = true;
};

LocalAdmission local_admission(const BlockGroupIterator& it, const WindowSchedule& candidate,
                               const StageDistribution& source, CompressedState& state,
                               const Options& options,
                               std::uint64_t bpg, std::uint64_t capacity_bound,
                               std::uint64_t window_budget, int me,
                               std::uint64_t coexistence_bytes, bool transactional,
                               std::uint64_t pending_payload, std::uint64_t pending_meta,
                               const OwnerRegistry* registry = nullptr,
                               const StageLocalIndex* local_index = nullptr);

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

// Window admission result: the collectively admitted common window plus
// whether the next window's input exchange may coexist with current compute.
// Declared here (defined beside execute_distributed) so admission-boundary
// regression drivers can link compqsim_dist normally instead of including
// the driver translation unit.
struct AdmitResult {
  WindowSchedule window;      // 集体准入后的共同窗口
  bool prefetch_ok = false;   // 下一窗口输入交换可随当前计算共存
};

AdmitResult admit_window(const BlockGroupIterator& it, const StageSchedule& schedule,
                         std::uint64_t cursor, const WindowScheduler& scheduler,
                         const StageDistribution& source, CompressedState& state,
                         const Options& options, std::uint64_t bpg,
                         std::uint64_t capacity_bound, std::uint64_t window_budget,
                         int me, std::uint64_t coexistence_bytes,
                         std::size_t stage_index, bool transactional,
                         std::uint64_t pending_payload = 0, std::uint64_t pending_meta = 0,
                         const char* trace_path = nullptr,
                         const OwnerRegistry* registry = nullptr,
                         const StageLocalIndex* local_index = nullptr);

}  // namespace compqsim
