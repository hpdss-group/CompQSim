// Runtime:执行主线的组织者——资源生命周期、初始化协调、执行顺序、
// 失败边界与统计。不负责门索引算法(Executor)与压缩算法(Codec)。
//
// simulate() 主流程(先规划后分配,单上下文贯穿):
//   校验并解析配置 → 规划(生成期验证;单门不可容纳此时报错)
//   → 创建上下文并检查预算 → 流式初始化 → 执行 → 构造结果。
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "compqsim/options.hpp"
#include "core/buffer_handle.hpp"
#include "state/compressed_state.hpp"

namespace compqsim {

class ExecutionContext;
class StageDistribution;

// Use one policy for initialization, stage output and zero-only retirement.
// Budgeted runs charge directory pages (not one metadata entry per zero
// block) before publication; see initialize_state.
inline bool use_zero_directory(const Options& options, const StateLayout& layout) {
  return options.codec == "native" && layout.block_qubits <= 28 &&
         layout.num_blocks() >= (1u << 18);
}

// 初始化预算门的压力回收回调(由分布式装配注入):在每次实际预算检查前
// 按本次待分配需求回收空闲池/闲置 staging,返回回收字节数。core 层不
// 依赖 MPI/transport 类型;无注入时初始化只做原池回收与预算检查。
using HostPressureReclaim =
    std::function<std::uint64_t(const Options&, std::uint64_t)>;

// Joint maximum-coexistence cost of initialize_state for one rank, beyond
// the host usage already present when it is computed.
struct InitializationCost {
  std::uint64_t directory_bytes = 0;
  std::uint64_t explicit_metadata_bytes = 0;
  std::uint64_t persistent_payload_bytes = 0;
  std::uint64_t temporary_bytes = 0;

  std::uint64_t total() const noexcept {
    return directory_bytes + explicit_metadata_bytes + persistent_payload_bytes +
           temporary_bytes;
  }
};

// Move-only RAII plan produced by prepare_initialization() and consumed by
// initialize_state(). Holds device leases already acquired during placement
// so rejected plans release them automatically and publication never changes
// the admitted tier placement.
struct InitializationPlan {
  InitializationCost cost{};
  std::vector<BufferHandle> device_leases;
  bool preallocated_device = false;
  bool admitted = true;

  InitializationPlan() = default;
  ~InitializationPlan();
  InitializationPlan(const InitializationPlan&) = delete;
  InitializationPlan& operator=(const InitializationPlan&) = delete;
  InitializationPlan(InitializationPlan&& other) noexcept;
  InitializationPlan& operator=(InitializationPlan&& other) noexcept;
};

InitializationCost initialization_cost(const CompressedState& state, const Options& options,
                                       const StageDistribution* first = nullptr);

InitializationPlan prepare_initialization(const CompressedState& state, const Options& options,
                                          const HostPressureReclaim* reclaim = nullptr,
                                          const StageDistribution* first = nullptr);

// 逐块流式初始化(分布式):各 rank 只构造自己持有的块
// (默认轮转，或按首段计算归属直接生成)，零通信。块 0 的 owner
// 构造振幅 0 为 1 的块,其余 owner 构造全零块。Raw 恒等编码零设备操作;
// 有损编码经上下文设备路径。任何时刻 Host 都不持有完整稠密态。
// 初始化轮误差界照记入 context.stats()。
void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context, InitializationPlan plan,
                      const StageDistribution* first = nullptr);

void initialize_state(CompressedState& state, const Options& options,
                      ExecutionContext& context,
                      const HostPressureReclaim* reclaim = nullptr,
                      const StageDistribution* first = nullptr);

// Host 预算检查(持久载荷 + 元数据开销 + 当前 pending;0 预算 = 不检查)。
// 分布式下由调用方(驱动/装配)在安全点协调使用。
void check_host_budget(const Options& options,
                       std::uint64_t pending_bytes, std::uint64_t block_count);
void check_host_budget_metadata(const Options& options,
                                std::uint64_t pending_bytes, std::uint64_t metadata_bytes);

}  // namespace compqsim
