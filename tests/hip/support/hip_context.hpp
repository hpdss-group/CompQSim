// 设备 + stream 的 RAII 上下文(P1 单设备:device 0)。此前
// executor_hip_tests 本地持有同名类,hipszp_contract_tests 各用例逐处
// 手写 SetDevice/Create/Destroy 样板 —— 统一收敛到此。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <hip/hip_runtime.h>

namespace compqsim::test {

class HipContext {
 public:
  HipContext() {
    int count = 0;
    REQUIRE(hipGetDeviceCount(&count) == hipSuccess);
    REQUIRE(count > 0);
    REQUIRE(hipSetDevice(0) == hipSuccess);
    REQUIRE(hipStreamCreate(&stream_) == hipSuccess);
  }
  ~HipContext() { static_cast<void>(hipStreamDestroy(stream_)); }

  HipContext(const HipContext&) = delete;
  HipContext& operator=(const HipContext&) = delete;

  hipStream_t stream() const noexcept { return stream_; }

 private:
  hipStream_t stream_ = nullptr;
};

}  // namespace compqsim::test
