// Scalar native session: owns one hippfpl FP32 codec and its device mutex.
// Packet buffers stay with the codec implementation; this owner centralizes
// codec construction, workspace accounting, header padding, and the serialized
// compress/decompress calls.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>

#include <hip/hip_runtime.h>

#include "backend/hip/planar_device_buffer.hpp"

#if COMPQSIM_HIPPFPL
#include <hippfpl/codec.hpp>
#endif

namespace compqsim::backend::hip {

#if COMPQSIM_HIPPFPL
class NativeScalarSession {
 public:
  NativeScalarSession(hippfpl::CodecKind kind, std::size_t values,
                      std::shared_ptr<std::mutex> device_mutex, std::size_t packet_capacity,
                      bool pcodec)
      : codec_(kind, values), device_mutex_(std::move(device_mutex)), pcodec_(pcodec) {
    if (codec_.max_compressed_bytes() != packet_capacity)
      throw std::runtime_error("compqsim: native packet capacity changed");
  }

  std::uint64_t workspace_bytes() const noexcept { return codec_.workspace_bytes(); }
  std::size_t max_compressed_bytes() const noexcept { return codec_.max_compressed_bytes(); }

  std::size_t compress(const float* input, void* packet, std::size_t capacity, float bound) {
    std::lock_guard<std::mutex> lock(*device_mutex_);
    if (!pcodec_)
      checked(hipMemsetAsync(static_cast<unsigned char*>(packet) + 12, 0, 4, nullptr),
              "clear native FP32 header padding");
    return codec_.compress(input, packet, capacity, bound);
  }

  void decompress(const void* packet, std::size_t length, float* output) {
    std::lock_guard<std::mutex> lock(*device_mutex_);
    codec_.decompress(packet, length, output);
  }

 private:
  hippfpl::Codec<float> codec_;
  std::shared_ptr<std::mutex> device_mutex_;
  bool pcodec_ = false;
};
#endif

}  // namespace compqsim::backend::hip
