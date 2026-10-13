// Runtime:执行主线的组织者——资源生命周期、初始化协调、执行顺序、
// 失败边界与统计。不负责门索引算法(Executor)与压缩算法(Codec)。
//
// simulate() 主流程(先规划后分配,单上下文贯穿):
//   校验并解析配置 → 规划(生成期验证;单门不可容纳此时报错)
//   → 创建上下文并检查预算 → 流式初始化 → 执行 → 构造结果。
#pragma once

#include <array>
#include <vector>

#include "backend/execution_context.hpp"
#include "compqsim/options.hpp"
#include "core/layout.hpp"
#include "planner/execution_plan.hpp"
#include "state/compressed_state.hpp"

#include <vector>

namespace compqsim {

// 逐块流式初始化(分布式):各 rank 只构造自己持有的块
// (state 的分片身份决定块集;按 k 升序插入),零通信。块 0 的 owner
// 构造振幅 0 为 1 的块,其余 owner 构造全零块。Raw 恒等编码零设备操作;
// hipSZ 编码经上下文设备路径。任何时刻 Host 都不持有完整稠密态。
// 初始化轮误差界照记入 context.stats()。
void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context);

// Host 预算检查(持久载荷 + 元数据开销 + 当前 pending;0 预算 = 不检查)。
// 分布式下由调用方(驱动/装配)在安全点协调使用。
void check_host_budget(const CompressedState& state, const Options& options,
                       std::uint64_t pending_bytes, std::uint64_t block_count);

// Stage 执行准备(每 Stage 一次,先于任何提交):对模板中全部可能 Gate
// 效果预生成 PreparedGate。prepare_stage(stage, b) 的结果只与 stage 配对
// 使用(effect_index 按 stage.ops 下标);每组按 Outer 取值查表选择效果,
// 不为 Outer 组合预生成指数规模的门表。
struct StagePreparation {
  std::uint32_t ws_qubits = 0;                   // b + |inner|
  std::vector<PreparedGate> prepared;            // 本 Stage 全部可能 Gate 效果
  std::vector<std::array<int, 4>> effect_index;  // 每 op 每槽 → prepared 下标(-1 无)
};
StagePreparation prepare_stage(const Stage& stage, std::uint32_t block_qubits);

// 组执行(分布式执行的 executor 侧核心):
//   编码输入(按工作集槽位序 inputs[rank])→ 门执行 → 设备编码 → 回传,
//   返回更新块(槽位序,含新元数据与载荷)。
// 边界:不读取、不写入 CompressedState —— 持久分片提交(归属校验 +
// replace_block)归 owner 侧;返回前 context.synchronize() 已完成
// (载荷完成)。三段校验失败(长度不符/超容量上界/raw 非恒等)抛
// std::invalid_argument。容量校验上界 = max(请求 codec 上界, raw 块字节)
// (回退载荷是 raw 字节,可超过 hipSZ 上界)。
// 要求:inputs.size() == it.blocks_per_group(),且 inputs 按组内槽位序
// 给出(调用方负责 it.block_id(group, rank) ↔ inputs[rank] 对应)。
std::vector<compression::CompressedBlock> execute_group(
    const Stage& stage, const StagePreparation& prep, const BlockGroupIterator& it,
    std::uint64_t group, const Options& options, ExecutionContext& context,
    const std::vector<const compression::CompressedBlock*>& inputs,
    const std::vector<bool>* device_outputs = nullptr);

}  // namespace compqsim
