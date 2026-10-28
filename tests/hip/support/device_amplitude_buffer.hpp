// 测试与 benchmark 的设备振幅缓冲支撑工具（不进生产库，不承诺未来生产内存接口）：
// RAII hipMalloc/hipFree；设备为 float2 AoS，测试参考仍为 complex<double>。
// upload/download 显式转换并在返回前同步指定 stream，保证转换暂存区的生命周期。
#pragma once

#include <cstddef>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

namespace compqsim::test {

class DeviceAmplitudeBuffer {
 public:
  explicit DeviceAmplitudeBuffer(std::size_t num_amplitudes)
      : num_amplitudes_(num_amplitudes) {
    if (num_amplitudes == 0 ||
        num_amplitudes > std::numeric_limits<std::size_t>::max() / sizeof(float2)) {
      throw std::invalid_argument("DeviceAmplitudeBuffer: invalid amplitude count");
    }
    const hipError_t err = hipMalloc(&device_, num_amplitudes * sizeof(float2));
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

  float2* data() const noexcept { return device_; }
  std::size_t size() const noexcept { return num_amplitudes_; }
  std::size_t bytes() const noexcept { return num_amplitudes_ * sizeof(float2); }

  void upload(const std::complex<double>* host, hipStream_t stream) {
    std::vector<float2> packed(num_amplitudes_);
    for (std::size_t i = 0; i < num_amplitudes_; ++i) {
      packed[i] = make_float2(static_cast<float>(host[i].real()),
                             static_cast<float>(host[i].imag()));
    }
    const hipError_t err =
        hipMemcpyAsync(device_, packed.data(), bytes(), hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("DeviceAmplitudeBuffer: upload failed: ") +
                               hipGetErrorString(err));
    }
    synchronize(stream);
  }

  void download(std::complex<double>* host, hipStream_t stream) {
    std::vector<float2> packed(num_amplitudes_);
    const hipError_t err =
        hipMemcpyAsync(packed.data(), device_, bytes(), hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("DeviceAmplitudeBuffer: download failed: ") +
                               hipGetErrorString(err));
    }
    synchronize(stream);
    for (std::size_t i = 0; i < num_amplitudes_; ++i) {
      host[i] = std::complex<double>(static_cast<double>(packed[i].x),
                                    static_cast<double>(packed[i].y));
    }
  }

 private:
  static void synchronize(hipStream_t stream) {
    const hipError_t err = hipStreamSynchronize(stream);
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("DeviceAmplitudeBuffer: synchronize failed: ") +
                               hipGetErrorString(err));
    }
  }

  std::size_t num_amplitudes_ = 0;
  float2* device_ = nullptr;
};

}  // namespace compqsim::test
