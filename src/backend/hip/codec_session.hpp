// Owns the active native codec and its encoded-input scratch buffer. Packet
// preparation and consumption state stay with the execution context; this
// class owns replacement, capacity, and release of the codec resources.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <hip/hip_runtime.h>

#include "backend/hip/planar_codec.hpp"
#include "backend/hip/planar_device_buffer.hpp"

namespace compqsim {

class CodecSession {
 public:
  bool has_codec() const noexcept { return codec_ != nullptr; }
  backend::hip::PlanarCodec* codec() const noexcept { return codec_.get(); }
  const std::string& name() const noexcept { return name_; }

  // Owned encoded-input buffer; capacity is the allocated byte count.
  void* encoded_io() const noexcept { return encoded_io_.data; }
  std::uint64_t capacity() const noexcept { return encoded_io_.bytes; }

  // Installs a new codec without touching the encoded-input buffer: a codec
  // replacement reuses the existing upload area. A missing buffer is allocated
  // once, on first use, and keeps its ownership until release().
  void install(std::unique_ptr<backend::hip::PlanarCodec> codec, std::string name) {
    codec_ = std::move(codec);
    name_ = std::move(name);
  }
  void ensure_encoded_io(std::uint64_t bytes) {
    if (encoded_io_.data == nullptr) encoded_io_.allocate(bytes);
  }
  void clear_codec() noexcept {
    codec_.reset();
    name_.clear();
  }
  void release() noexcept {
    clear_codec();
    encoded_io_.reset();
  }

 private:
  std::unique_ptr<backend::hip::PlanarCodec> codec_;
  std::string name_;
  backend::hip::DeviceBuffer encoded_io_;
};

}  // namespace compqsim
