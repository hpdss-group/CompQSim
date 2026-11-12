// Owns the active native codec and its encoded-input scratch buffer. Packet
// preparation and consumption state stay with the execution context; this
// class owns replacement, capacity, and release of the codec resources.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include <hip/hip_runtime.h>

#include "backend/hip/hip_error.hpp"
#include "backend/hip/planar_codec.hpp"

namespace compqsim {

class CodecSession {
 public:
  bool has_codec() const noexcept { return codec_ != nullptr; }
  bool matches(const std::string& name) const { return codec_ && name_ == name; }
  backend::hip::PlanarCodec* codec() const noexcept { return codec_.get(); }
  const std::string& name() const noexcept { return name_; }

  void* encoded_io() const noexcept { return encoded_io_; }
  std::uint64_t capacity() const noexcept { return capacity_; }

  void install(std::unique_ptr<backend::hip::PlanarCodec> codec, std::string name) {
    codec_ = std::move(codec);
    name_ = std::move(name);
  }
  void set_encoded_io(void* io, std::uint64_t capacity) noexcept {
    encoded_io_ = io;
    capacity_ = capacity;
  }
  void clear_codec() noexcept {
    codec_.reset();
    name_.clear();
  }
  void drop_encoded_io() noexcept {
    if (encoded_io_) static_cast<void>(hipFree(encoded_io_));
    encoded_io_ = nullptr;
    capacity_ = 0;
  }
  void release() noexcept {
    clear_codec();
    drop_encoded_io();
  }

  std::uint64_t device_bytes() const noexcept {
    return capacity_ + (codec_ ? codec_->workspace_bytes() : 0);
  }
  std::uint64_t host_bytes() const noexcept {
    return codec_ ? codec_->host_workspace_bytes() : 0;
  }

 private:
  std::unique_ptr<backend::hip::PlanarCodec> codec_;
  std::string name_;
  void* encoded_io_ = nullptr;
  std::uint64_t capacity_ = 0;
};

}  // namespace compqsim
