// 设备绑定支撑 API 的 HIP 实现(ADR 0008 §3):可见设备数与稳定物理标识。
#include "backend/execution_context.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime.h>

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

int available_device_count() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) {
    return 0;
  }
  return count;
}

std::string device_physical_id(int device_id) {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || device_id < 0 || device_id >= count) {
    throw_invalid("device_physical_id: device " + std::to_string(device_id) +
                  " out of range");
  }
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, device_id) != hipSuccess) {
    throw std::runtime_error("compqsim: hipGetDeviceProperties failed for device " +
                             std::to_string(device_id));
  }
  char buf[96];
  std::snprintf(buf, sizeof(buf), "pci:%x:%x:%x", prop.pciDomainID, prop.pciBusID,
                prop.pciDeviceID);
  return std::string(buf);
}

}  // namespace compqsim
