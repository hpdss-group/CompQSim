#pragma once
#include <catch2/catch_test_macros.hpp>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <vector>

namespace compqsim::test {
// Bit-preserving test storage; unlike DeviceAmplitudeBuffer, no precision conversion.
template<class T> struct DeviceTestBuffer {
  T* pointer = nullptr;
  std::size_t count;
  explicit DeviceTestBuffer(std::size_t n) : count(n) {
    REQUIRE(hipMalloc(&pointer, n * sizeof(T)) == hipSuccess);
  }
  ~DeviceTestBuffer() { static_cast<void>(hipFree(pointer)); }
  DeviceTestBuffer(const DeviceTestBuffer&) = delete;
  DeviceTestBuffer& operator=(const DeviceTestBuffer&) = delete;
  void upload(const std::vector<T>& values, hipStream_t stream) {
    REQUIRE(values.size() == count);
    REQUIRE(hipMemcpyAsync(pointer, values.data(), count * sizeof(T),
                           hipMemcpyHostToDevice, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
  }
  std::vector<T> read(hipStream_t stream) const {
    std::vector<T> values(count);
    REQUIRE(hipMemcpyAsync(values.data(), pointer, count * sizeof(T),
                           hipMemcpyDeviceToHost, stream) == hipSuccess);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
    return values;
  }
};
}  // namespace compqsim::test
