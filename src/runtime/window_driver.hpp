// 有界组窗口执行驱动。替代旧单进程 execute 外层循环:
// 每 Stage 按组序升序切窗口(每 executor 至多一组),窗口内
//   集体准入(最长可容纳前缀,Allreduce MIN)
//   → 输入交换(owner→executor,经 BlockExchange)
//   → 各 executor 复用 execute_group(编码进 → 编码出)
//   → 输出回送(executor→原 owner,固定回送)
//   → owner 校验归属 + 三段校验 → replace_block 提交
// 两次交换各以块数单计数核对收发集合(缺失/多余/重复均为计数不符,
// 两构建一致);缺哪块由 executor 侧按 id 查找指出。
// 窗口两次交换本身即同步点;Stage 屏障语义由交换边界承担(进入下一
// 窗口前本 rank 无未完成设备工作与通信请求)。
//
// 错误分类:
//   - std::invalid_argument = 协调性配置不可行(窗口预算/Host 预算),
//     各 rank 在安全点一致抛出,走普通异常路径;
//   - std::runtime_error = 协议类不可恢复错误(意外块/重复块),由
//     simulate 装配层转 MPI_Abort。
#pragma once

#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "compqsim/options.hpp"
#include "planner/execution_plan.hpp"
#include "runtime/distribution.hpp"
#include "runtime/window_scheduler.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

// 集体入口:所有 rank 以相同 plan/state 分片身份调用。state 的
// shard_rank/shard_size 即 MPI rank/size(由 simulate 装配层保证)。
// exchange 必须是与会话一致端点(MpiBlockExchange)。scheduler 提供
// executor 分配(装配层构造,测试可注入非默认策略;SPMD 前提:各 rank
// 一致)。窗口内四阶段(输入交换/组计算/输出回送/owner 提交)共用同一
// 份 WindowSchedule 不可变快照。
StageDistribution execute_distributed(const ExecutionPlan& plan, CompressedState& state,
                         const Options& options, ExecutionContext& context,
                         communication::BlockExchange& exchange,
                         const WindowScheduler& scheduler);

}  // namespace compqsim
