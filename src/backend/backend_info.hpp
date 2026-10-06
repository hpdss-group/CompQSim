// 后端能力信息接口：对调用方不暴露任何 HIP 类型。
//
// 两个独立事实，分开查询：
//   - 编译期：是否编入了 HIP 后端（hip_support_compiled）
//   - 运行期：当前实际可用的设备列表（query_devices）
#pragma once

#include <string>
#include <vector>

namespace compqsim::backend {

struct DeviceInfo {
  int index = 0;
  std::string name;
};

// 是否在编译时启用了 HIP 后端（对应 CMake 选项 COMPQSIM_BUILD_HIP）。
bool hip_support_compiled() noexcept;

// 运行期设备查询。HIP 构建由 src/backend/hip 完成实际查询；
// CPU 构建返回单条宿主设备。查询失败返回空列表。
std::vector<DeviceInfo> query_devices();

}  // namespace compqsim::backend
