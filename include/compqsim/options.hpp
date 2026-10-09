// Options:运行配置。生产执行路径唯一 = HIP(ADR 0004/0005);CPU 解释器
// 只作为测试参考存在,因此不再有 backend 选择字段。
//
// 字段语义(0 值 = 使用默认,见 planner::resolve_plan_config 与 runtime):
//   - block_qubits:持久分块位宽 b;0 ⇒ min(n, 16)。
//   - group_qubits:工作集总位宽上限(= b + 额外高位数);0 ⇒ min(n, 22)。
//     工作集字节 = 16 * 2^group_qubits。
//   - codec:块编码格式,"raw" | "hipsz"。
//   - abs_error_bound:仅 codec=="hipsz" 时有效,每实分量的绝对误差界
//     (严格界,不是相对界);必须 > 0 且有限。
//   - device_memory_budget_mb:设备显存预算(MiB);0 ⇒ 按设备当前空闲。
//   - host_memory_budget_mb:Host 内存预算(MiB);0 ⇒ 不检查,仅统计峰值。
#pragma once

#include <cstddef>
#include <string>

namespace compqsim {

struct Options {
  int device_id = 0;
  std::size_t block_qubits = 0;
  std::size_t group_qubits = 0;
  std::string codec = "raw";
  double abs_error_bound = 0.0;
  std::size_t device_memory_budget_mb = 0;
  std::size_t host_memory_budget_mb = 0;

  // 校验配置(纯静态检查,不依赖电路规模);非法时抛 std::invalid_argument。
  void validate() const;
};

}  // namespace compqsim
