#include "runtime/device_binding.hpp"

#include <stdexcept>
#include <string>

#include "runtime/errors.hpp"

namespace compqsim {

// 设备解析的错误边界(ADR 0009):device_count 是本 rank 的本地设备
// 状态,依赖它的失败(无可见设备 / 序号越界 / auto 无卡可绑)可能只发生
// 在一个 rank → std::runtime_error,simulate() 执行区统一 Abort,不做
// 归约。仅纯参数守卫(device_id 取值非法、auto 模式 local_rank 非法)是
// 各 rank 一致的一致配置类 → UniformConfigError 普通返回(CLI rc=2)。
int resolve_device_id(int requested, int device_count, int local_rank) {
  if (device_count < 1) {
    throw std::runtime_error("compqsim: resolve_device_id: no visible devices");
  }
  if (requested >= 0) {
    if (requested >= device_count) {
      throw std::runtime_error("compqsim: device_id " + std::to_string(requested) +
                               " out of range (visible devices: " +
                               std::to_string(device_count) + ")");
    }
    return requested;
  }
  if (requested != -1) {
    throw UniformConfigError("device_id must be -1 (auto) or a non-negative device ordinal");
  }
  if (device_count == 1) {
    return 0;  // 每进程一张可见卡:调度器已完成隔离
  }
  if (local_rank < 0) {
    throw UniformConfigError("resolve_device_id: local rank must be non-negative in auto mode");
  }
  if (local_rank >= device_count) {
    throw std::runtime_error("compqsim: local rank " + std::to_string(local_rank) +
                             " has no device (visible devices: " +
                             std::to_string(device_count) +
                             "); one rank per device is required");
  }
  return local_rank;
}

}  // namespace compqsim
