// 设备分配器工厂 stub(COMPQSIM_BUILD_HIP=OFF 时编入 compqsim):与
// execution_context_stub 同模式 —— 声明在常建头中、定义在 HIP TU 的
// 符号在无 HIP 构建中须有定义,否则按头调用即链接期未定义引用。
#include "memory/device_allocator.hpp"

#include <stdexcept>

namespace compqsim::memory {

std::unique_ptr<DeviceAllocator> create_device_allocator(int) {
  throw std::runtime_error(
      "compqsim: HIP backend not built; device allocator unavailable");
}

}  // namespace compqsim::memory
