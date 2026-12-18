// Options:运行配置。生产执行路径唯一 = HIP + MPI 分布式引擎;CPU 解释器
// 只作为测试参考存在,因此不再有 backend 选择字段。
//
// 字段语义(0 值 = 使用默认,见 planner::resolve_plan_config 与 runtime):
//   - device_id:-1 = auto(进入执行/查询上下文前一次性解析:可见设备数
//     == 1 → 设备 0;否则 local rank;见 runtime/device_binding.hpp);
//     ≥ 0 = 显式覆盖(校验 < 可见设备数)。默认 -1。
//   - block_qubits:持久分块位宽 b;0 ⇒ min(n, 16)。
//   - group_qubits:工作集总位宽上限(= b + 额外高位数);0 ⇒ 通常为 min(n, 22)，Native AoS 可按设备容量与执行代价自动选宽。
//     工作集字节 = 8 * 2^group_qubits。
//   - codec:默认 native，使用 CompQSim 原生压缩。"raw" 供内部精确
//     存储、回退与参考计算使用。
//   - fidelity_strategy / fidelity_layout:triangle 或 RSS，AoS 或 SoA，
//     恰好四种组合；默认 triangle/AoS。
//   - fidelity_error_budget:唯一的无量纲误差预算；目标 H = 1 - budget。
//     控制器直接使用此预算。原生路径要求正预算；精确存储显式使用 raw 编解码器。
//   - device_memory_budget_mb:设备显存预算(MiB);0 ⇒ 按设备当前空闲。
//   - host_memory_budget_mb:Host 内存预算(MiB):会话内本 rank 的 Host 层
//     总占用(持久载荷池+池空闲保留+pinned staging+查询缓存+查询解码
//     临时空间);超限时先回收池空闲保留再判定。0 = 不检查。判定按本
//     rank 分片,在初始化后、每个窗口提交点及查询分配前检查;0 ⇒ 不检查,
//     仅统计峰值。
//   - aggregate_blocks / aggregate_bytes:通信打包阈值(K 块 / 整条消息
//     字节上限 B,含消息头与全部块信封;单块可超 B 独立成包)。纯性能
//     参数,不影响数值结果、不进计划指纹。
//   - window_host_budget_mb:有界组窗口的 Host 缓冲预算(MiB);0 ⇒ 不限
//     (窗口仅受每 executor 一组的结构性约束)。纯性能参数。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace compqsim {

// Triangle bounds accumulated direction error; RSS is an empirical model.
enum class FidelityStrategy { kTriangle, kRss };
// Layout of the gate working state and its matching native packet stream.
enum class FidelityLayout { kPlanar, kInterleaved };

struct Options {
  int device_id = -1;
  std::size_t block_qubits = 0;
  std::size_t group_qubits = 0;
  std::string codec = "native";
  double fidelity_error_budget = .001;
  FidelityLayout fidelity_layout = FidelityLayout::kInterleaved;
  FidelityStrategy fidelity_strategy = FidelityStrategy::kTriangle;
  std::size_t device_memory_budget_mb = 0;
  std::size_t host_memory_budget_mb = 0;
  std::size_t aggregate_blocks = 8;
  std::uint64_t aggregate_bytes = std::uint64_t{4} << 20;  // 4 MiB
  std::size_t window_host_budget_mb = 0;
  // Optional phase-template hints file. Empty = no logical template hints.
  // The file content participates in the cross-rank startup digest.
  std::string template_hints_path;

  double fidelity_target() const noexcept { return 1.0 - fidelity_error_budget; }

  // 校验配置(纯静态检查,不依赖电路规模);非法时抛 std::invalid_argument。
  void validate() const;
};

}  // namespace compqsim
