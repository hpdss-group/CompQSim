// Runtime:执行主线的组织者——资源生命周期、初始化协调、执行顺序、
// 失败边界与统计。不负责门索引算法(Executor)与压缩算法(Codec)。
//
// simulate() 主流程(先规划后分配,单上下文贯穿):
//   校验并解析配置 → 规划(生成期验证;单门不可容纳此时报错)
//   → 创建上下文并检查预算 → 流式初始化 → 执行 → 构造结果。
#pragma once

#include <cstdint>
#include <functional>

#include "backend/execution_context.hpp"
#include "compqsim/options.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

// 初始化预算门的压力回收回调(由分布式装配注入):在每次实际预算检查前
// 按本次待分配需求回收空闲池/闲置 staging,返回回收字节数。core 层不
// 依赖 MPI/transport 类型;无注入时初始化只做原池回收与预算检查。
using HostPressureReclaim =
    std::function<std::uint64_t(const Options&, std::uint64_t, std::uint64_t)>;

// 逐块流式初始化(分布式):各 rank 只构造自己持有的块
// (state 的分片身份决定块集;按 k 升序插入),零通信。块 0 的 owner
// 构造振幅 0 为 1 的块,其余 owner 构造全零块。Raw 恒等编码零设备操作;
// 有损编码经上下文设备路径。任何时刻 Host 都不持有完整稠密态。
// 初始化轮误差界照记入 context.stats()。
void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context,
                      const HostPressureReclaim* reclaim = nullptr);

// Host 预算检查(持久载荷 + 元数据开销 + 当前 pending;0 预算 = 不检查)。
// 分布式下由调用方(驱动/装配)在安全点协调使用。
void check_host_budget(const Options& options,
                       std::uint64_t pending_bytes, std::uint64_t block_count);

}  // namespace compqsim
