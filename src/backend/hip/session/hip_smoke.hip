// 最小 HIP 编译/链接/设备运行验证：kernel 写入 → 回读校验。
// 失败码：1 无设备；2 设备选择失败；3 显存分配失败；4 kernel 启动失败；
//         5 回读拷贝失败；6 数据校验不匹配。
#include "backend/hip/session/hip_smoke.hpp"

#include <cstddef>
#include <hip/hip_runtime.h>
#include <vector>

namespace compqsim::backend::hip {

namespace {

__global__ void fill_kernel(int* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = i * 2 + 1;
  }
}

}  // namespace

int smoke_roundtrip() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
    return 1;
  }
  if (hipSetDevice(0) != hipSuccess) {
    return 2;
  }

  constexpr int kN = 256;
  int* device = nullptr;
  if (hipMalloc(&device, kN * sizeof(int)) != hipSuccess) {
    return 3;
  }

  fill_kernel<<<2, kN / 2>>>(device, kN);
  if (hipGetLastError() != hipSuccess) {
    static_cast<void>(hipFree(device));
    return 4;
  }

  std::vector<int> host(static_cast<std::size_t>(kN), 0);
  if (hipMemcpy(host.data(), device, kN * sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
    static_cast<void>(hipFree(device));
    return 5;
  }
  static_cast<void>(hipFree(device));

  for (int i = 0; i < kN; ++i) {
    if (host[static_cast<std::size_t>(i)] != i * 2 + 1) {
      return 6;
    }
  }
  return 0;
}

}  // namespace compqsim::backend::hip
