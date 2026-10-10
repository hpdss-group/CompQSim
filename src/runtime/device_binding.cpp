#include "runtime/device_binding.hpp"

#include <string>

#include "runtime/errors.hpp"

namespace compqsim {

// 设备解析失败 = 一致配置类(ADR 0009):UniformConfigError 普通返回
//(继承 invalid_argument,CLI rc=2 语义不变)。
int resolve_device_id(int requested, int device_count, int local_rank) {
  if (device_count < 1) {
    throw UniformConfigError("resolve_device_id: no visible devices");
  }
  if (requested >= 0) {
    if (requested >= device_count) {
      throw UniformConfigError("device_id " + std::to_string(requested) +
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
    throw UniformConfigError("local rank " + std::to_string(local_rank) +
                             " has no device (visible devices: " + std::to_string(device_count) +
                             "); one rank per device is required");
  }
  return local_rank;
}

}  // namespace compqsim
