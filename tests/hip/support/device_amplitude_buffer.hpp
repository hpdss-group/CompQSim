// 测试与 benchmark 的设备振幅缓冲支撑工具（不进生产库，不承诺未来生产内存接口）：
// RAII hipMalloc/hipFree + stream 上的异步 upload/download（原始字节拷贝，
// Amplitude 与 double2 同为 16 字节、同一 AoS 顺序；对齐各自满足自身类型要求）。
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#include <hip/hip_runtime.h>

#include "core/types.hpp"

namespace compqsim::test {

class DeviceAmplitudeBuffer {
 public:
  explicit DeviceAmplitudeBuffer(std::size_t num_amplitudes)
      : num_amplitudes_(num_amplitudes) {
    if (num_amplitudes == 0) {
      throw std::invalid_argument("DeviceAmplitudeBuffer: num_amplitudes must be > 0");
    }
    const hipError_t err = hipMalloc(&device_, num_amplitudes * sizeof(double2));
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("DeviceAmplitudeBuffer: hipMalloc failed: ") +
                               hipGetErrorString(err));
    }
  }

  ~DeviceAmplitudeBuffer() {
    if (device_ != nullptr) {
      static_cast<void>(hipFree(device_));
    }
  }

  DeviceAmplitudeBuffer(const DeviceAmplitudeBuffer&) = delete;
  DeviceAmplitudeBuffer& operator=(const DeviceAmplitudeBuffer&) = delete;

  double2* data() const noexcept { return device_; }
  std::size_t size() const noexcept { return num_amplitudes_; }
  std::size_t bytes() const noexcept { return num_amplitudes_ * sizeof(double2); }

  // 异步提交到 stream；Host 缓冲由调用方持有到同步完成。
  void upload(const Amplitude* host, hipStream_t stream) {
    const hipError_t err =
        hipMemcpyAsync(device_, host, bytes(), hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("DeviceAmplitudeBuffer: upload failed: ") +
                               hipGetErrorString(err));
    }
  }

  void download(Amplitude* host, hipStream_t stream) {
    const hipError_t err =
        hipMemcpyAsync(host, device_, bytes(), hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("DeviceAmplitudeBuffer: download failed: ") +
                               hipGetErrorString(err));
    }
  }

 private:
  std::size_t num_amplitudes_ = 0;
  double2* device_ = nullptr;
};

}  // namespace compqsim::test
