#include "runtime/device_binding.hpp"

#include <stdexcept>
#include <string>

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

int resolve_device_id(int requested, int device_count, int local_rank) {
  if (device_count < 1) {
    throw_invalid("resolve_device_id: no visible devices");
  }
  if (requested >= 0) {
    if (requested >= device_count) {
      throw_invalid("device_id " + std::to_string(requested) +
                    " out of range (visible devices: " + std::to_string(device_count) + ")");
    }
    return requested;
  }
  if (requested != -1) {
    throw_invalid("device_id must be -1 (auto) or a non-negative device ordinal");
  }
  if (device_count == 1) {
    return 0;  // 每进程一张可见卡:调度器已完成隔离
  }
  if (local_rank < 0) {
    throw_invalid("resolve_device_id: local rank must be non-negative in auto mode");
  }
  if (local_rank >= device_count) {
    throw_invalid("local rank " + std::to_string(local_rank) +
                  " has no device (visible devices: " + std::to_string(device_count) +
                  "); one rank per device is required");
  }
  return local_rank;
}

}  // namespace compqsim
