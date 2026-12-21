// DeviceBulkTransport 工厂桩(HIP-less 构建;链接期强符号在 HIP+MPI 时位于
// backend/hip/comm/rccl_transport.hip)。无设备构建仅保留会话契约测试,
// 任何真实传输创建均为配置错误。
#include "core/device_bulk_transport.hpp"

#include <stdexcept>

namespace compqsim {
namespace bulk {

std::unique_ptr<DeviceBulkTransport> create_device_bulk_transport(
    const BulkTransportConfig&) {
  throw std::runtime_error(
      "compqsim: device bulk transport unavailable without HIP/RCCL");
}

std::array<std::byte, 128> generate_rccl_unique_id() {
  throw std::runtime_error("compqsim: RCCL unique id unavailable without HIP/RCCL");
}

}  // namespace bulk
}  // namespace compqsim
