// HIP 设备烟雾测试：最小 kernel 启动 + 回读校验（仅 HIP 构建编译）。
#include <cstdio>

#include "backend/hip/session/hip_smoke.hpp"

int main() {
  const int rc = compqsim::backend::hip::smoke_roundtrip();
  std::printf("hip smoke: %s (rc=%d)\n", rc == 0 ? "PASS" : "FAIL", rc);
  return rc == 0 ? 0 : 1;
}
