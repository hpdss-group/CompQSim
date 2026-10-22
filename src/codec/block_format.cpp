#include "codec/block_format.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "memory/memory_manager.hpp"

namespace compqsim {
namespace codec {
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

CodecParams make_requested_params(const std::string& codec, double abs_error_bound,
                                  double rel_error_bound) {
  if (codec == kCodecRaw) {
    return RawParams{};
  }
  if (codec == kCodecHipSZp) {
    const bool abs_mode = abs_error_bound > 0.0;
    const bool rel_mode = rel_error_bound > 0.0;
    if (abs_mode == rel_mode) {
      throw_invalid("hipszp codec requires exactly one of abs_error_bound / "
                    "rel_error_bound > 0");
    }
    HipSZpParams params;
    if (abs_mode) {
      params.bound_mode = kBoundModeAbs;
      params.error_bound = abs_error_bound;  // 即内核消费值,无需解析
      params.rel_error_bound = 0.0;
    } else {
      params.bound_mode = kBoundModeRel;
      // error_bound 留 0:编码守护就绪后按 rel × max|x| 逐块解析回填。
      params.error_bound = 0.0;
      params.rel_error_bound = rel_error_bound;
    }
    return params;
  }
  throw_invalid("unknown codec \"" + codec + "\"");
}

BlockMeta make_zero_meta(const std::string& codec, const CodecParams& params,
                         std::uint32_t amplitude_count) {
  BlockMeta meta;
  meta.codec = codec;
  meta.format_version = kFormatVersion;
  meta.amplitude_count = amplitude_count;
  meta.payload_len = 0;
  meta.params = params;
  meta.is_zero = true;
  return meta;
}

CompressedBlock make_zero_block(BlockId id, const std::string& codec,
                                const CodecParams& params, std::uint32_t amplitude_count) {
  CompressedBlock block;
  block.id = id;
  block.meta = make_zero_meta(codec, params, amplitude_count);
  return block;  // payload 保持空句柄:无租约、无编码字节
}

std::uint64_t max_encoded_bytes(const std::string& codec, std::uint32_t block_qubits) {
  const std::uint64_t amps = std::uint64_t{1} << block_qubits;
  if (codec == kCodecRaw) {
    return amps * 16;
  }
  if (codec == kCodecHipSZp) {
    const std::uint64_t nb_ele = amps * 2;  // 交错 re/im 的 double 数
    const std::uint64_t payload_blocks = (nb_ele + 31) / 32;
    const std::uint64_t rate_ofs = ((nb_ele + 32767) / 32768) * 1024;
    return payload_blocks * 129 + rate_ofs;
  }
  throw_invalid("max_encoded_bytes: unknown codec \"" + codec + "\"");
}

}  // namespace codec
}  // namespace compqsim
