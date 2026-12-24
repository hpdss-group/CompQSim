// transport_setup: 会话级 DeviceBulkTransport 的无状态创建/重建 helper
// (simulate 与查询共用;不构成 registry —— ExecutionSession 唯一持有,
// 本模块只负责"建什么/何时重建"的共同决策与账本登记)。
//
// 共同决策(计划 C9):键 = (world_size, device_id, 物理标识);
// 全体 AND 判定"无需重建";任一 rank 变化则全体 close 后重建。
// 预算变化不重建(只按实际占用重验,不足一致拒绝);设备变化才重建。
// 创建失败(容量不足/工厂失败/账本超限)经 AND 票全体一致拒绝并回滚
// (comm+arena+ledger 不留半套)。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>

#include "compqsim/options.hpp"

namespace compqsim {
namespace runtime {

struct SessionTransportRequest {
  int device_id = -1;                     // 已解析设备(R>1 时须 ≥0)
  std::uint64_t device_memory_budget_mb = 0;  // 0 = 自动
  std::uint64_t fixed_context_bytes = 0;      // 最小计划估算的固定上下文
  std::uint64_t min_workspace_bytes = 0;      // 最小工作区
  std::uint64_t staging_cap_bytes = std::uint64_t{8} << 20;  // ≤8MiB(计划 C6)
  // 内部工厂注入(测试小容量):覆盖公式结果,仍强制 C ≥ 16*(R-1) 地板。
  std::optional<std::uint64_t> arena_capacity_override;
};

struct SessionTransportStatus {
  bool ready = false;          // 本 rank 可进入后续阶段(R==1 恒 true)
  bool has_transport = false;  // 会话已安装真实 transport(R>1)
  std::uint64_t arena_capacity = 0;
  std::uint64_t tile_bytes = 0;
};

// 设备物理唯一性集体检查(启动序步骤 3d):节点内物理标识 Allgather +
// 世界 AND 去重;重复/绑定失败全体一致抛 UniformConfigError。
// 独立可测(CPU+MPI 契约测试以替身设备标识驱动)。
void verify_device_uniqueness(int device_id, int local_rank);

// 确保会话 transport 就绪。R==1:本地 no-op 返回 ready(不创建任何资源)。
// R>1 一致拒绝路径抛 UniformConfigError(全体同结论)。
SessionTransportStatus ensure_session_transport(const SessionTransportRequest& request);

namespace detail {
// 测试注入变体:仅 uid 生成可替换(以具体错误文本驱动根因广播回归);
// 其余流程与 ensure_session_transport 完全一致(同一集体调用序)。
SessionTransportStatus ensure_session_transport_with_uid_gen(
    const SessionTransportRequest& request,
    std::function<std::array<std::byte, 128>()> uid_fn);
}  // namespace detail

// 显式释放会话 transport(账本注销 + 析构);无安装时 no-op。
void release_session_transport();

// 释放闲置 pinned staging(无集体调用):无 transport、租约被占用或容量为
// 零时返回 false 不做任何事;实际释放返回 true。释放失败是 HIP/账本致命
// 错误,直接作业级终止(本 rank 单独返回会与后续集体调用错位)。
bool release_idle_staging();

// 安全点 Host 预算压力回收(无集体调用):先回收 Host 空闲池,仍超预算且
// staging 空闲可释放时才释放 staging;返回实际回收字节数(池 + staging)。
// 预算为 0(不限)时零动作返回 0。不隐藏在任何纯查询函数内。
std::uint64_t reclaim_host_pressure(const Options& options,
                                    std::uint64_t pending_bytes = 0,
                                    std::uint64_t block_count = 0);

}  // namespace runtime
}  // namespace compqsim
