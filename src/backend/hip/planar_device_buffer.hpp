// Small checked device allocation used by the planar codec workspaces. Kept
// header-only so the batch owner and the codec implementation share one
// allocation/error contract without a translation-unit dependency.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime.h>

namespace compqsim::backend::hip {

inline void checked(hipError_t result, const char* operation) {
  if (result != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: planar ") + operation + ": " +
                             hipGetErrorString(result));
  }
}

struct DeviceBuffer {
  void* data = nullptr;
  std::uint64_t bytes = 0;
  void allocate(std::uint64_t count) {
    if (count) checked(hipMalloc(&data, std::size_t(count)), "allocate workspace");
    bytes = count;
  }
  void reset() noexcept {
    if (data) static_cast<void>(hipFree(data));
    data = nullptr;
    bytes = 0;
  }
  ~DeviceBuffer() { reset(); }
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : data(other.data), bytes(other.bytes) {
    other.data = nullptr;
    other.bytes = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      data = other.data;
      bytes = other.bytes;
      other.data = nullptr;
      other.bytes = 0;
    }
    return *this;
  }
};

}  // namespace compqsim::backend::hip
