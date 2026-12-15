#include "backend/backend_info.hpp"

namespace compqsim::backend {

bool hip_support_compiled() noexcept { return COMPQSIM_HAS_HIP != 0; }

#if !COMPQSIM_HAS_HIP
std::vector<DeviceInfo> query_devices() {
  return {DeviceInfo{0, "host (cpu backend)"}};
}
#endif

}  // namespace compqsim::backend
