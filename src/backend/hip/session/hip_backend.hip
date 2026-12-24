// HIP 后端能力信息实现。HIP 头文件与类型只存在于 src/backend/hip 内。
#include "backend/backend_info.hpp"

#include <hip/hip_runtime.h>

namespace compqsim::backend {

std::vector<DeviceInfo> query_devices() {
  std::vector<DeviceInfo> devices;
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess) {
    return devices;
  }
  devices.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, i) == hipSuccess) {
      devices.push_back(DeviceInfo{i, prop.name});
    }
  }
  return devices;
}

}  // namespace compqsim::backend
