// Owns the active native codec and its encoded-input scratch buffer. Packet
// preparation and consumption state stay with the execution context; this
// class owns capacity and release of the codec resources.
#pragma once

#include <cstdint>
#include <memory>

#include "backend/hip/codec/planar_codec.hpp"
#include "backend/hip/codec/planar_device_buffer.hpp"

namespace compqsim {

class CodecSession {
 public:
  bool has_codec() const noexcept { return codec_ != nullptr; }
  backend::hip::PlanarCodec* codec() const noexcept { return codec_.get(); }

  // Owned encoded-input buffer; capacity is the allocated byte count.
  void* encoded_io() const noexcept { return encoded_io_.data; }
  std::uint64_t capacity() const noexcept { return encoded_io_.bytes; }

  void install(std::unique_ptr<backend::hip::PlanarCodec> codec) {
    codec_ = std::move(codec);
  }
  void ensure_encoded_io(std::uint64_t bytes) {
    // Capacity-checked growth: a later request larger than the installed
    // buffer must reallocate, not silently keep the undersized buffer.
    if (bytes <= encoded_io_.bytes) return;
    encoded_io_.reset();
    encoded_io_.allocate(bytes);
  }
  void release() noexcept {
    codec_.reset();
    encoded_io_.reset();
  }

 private:
  std::unique_ptr<backend::hip::PlanarCodec> codec_;
  backend::hip::DeviceBuffer encoded_io_;
};

}  // namespace compqsim
