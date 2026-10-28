#include "compression/block_format.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "memory/memory_manager.hpp"

namespace compqsim {
namespace compression {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

}  // namespace

CompressedBlock::CompressedBlock(CompressedBlock&& other) noexcept
    : id(other.id), meta(std::move(other.meta)), payload(other.payload) {
  other.payload = kNullBuffer;
  other.id = 0;
}

CompressedBlock& CompressedBlock::operator=(CompressedBlock&& other) noexcept {
  if (this != &other) {
    reset();
    id = other.id;
    meta = std::move(other.meta);
    payload = other.payload;
    other.payload = kNullBuffer;
    other.id = 0;
  }
  return *this;
}

CompressedBlock::~CompressedBlock() { reset(); }

void CompressedBlock::reset() noexcept {
  if (!payload.null()) {
    memory::MemoryManager::instance().release_payload(payload);
  }
  payload = kNullBuffer;
}

CodecParams make_requested_params(const std::string& codec, double abs_error_bound) {
  if (codec == kCodecRaw) {
    return RawParams{};
  }
  if (codec == kCodecHipSZ) {
    if (!(abs_error_bound > 0.0)) {
      throw_invalid("hipsz codec requires abs_error_bound > 0");
    }
    HipSZParams params;
    params.mode = 0;
    params.error_bound = abs_error_bound;
    params.component_layout = 0;
    return params;
  }
  throw_invalid("unknown codec \"" + codec + "\"");
}

std::uint64_t max_encoded_bytes(const std::string& codec, std::uint32_t block_qubits) {
  const std::uint64_t amps = std::uint64_t{1} << block_qubits;
  if (codec == kCodecRaw) {
    return amps * sizeof(StateAmplitude);
  }
  if (codec == kCodecHipSZ) {
    const std::uint64_t nb_ele = amps * 2;  // 交错 re/im 的 float 数
    const std::uint64_t payload_blocks = (nb_ele + 31) / 32;
    const std::uint64_t rate_ofs = ((nb_ele + 32767) / 32768) * 1024;
    return payload_blocks * 129 + rate_ofs;
  }
  throw_invalid("max_encoded_bytes: unknown codec \"" + codec + "\"");
}

}  // namespace compression
}  // namespace compqsim
