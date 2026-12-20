// 线格式共享编解码原语(仅供 src/communication 内部两个线格式实现
// wire_format.cpp(v4)与 ipc_wire_format.cpp(IPC1)共用):显式小端
// 读写、块信封头写/读。此前两处逐行复制,任一信封字段变更须同步四处;
// 现统一入口,错误前缀由调用方注入以保持各自诊断文案归属。
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"

namespace compqsim {
namespace communication {
namespace wire_codec {

inline void put_u16(std::vector<std::byte>& out, std::uint16_t v) {
  out.push_back(static_cast<std::byte>(v & 0xFF));
  out.push_back(static_cast<std::byte>((v >> 8) & 0xFF));
}
inline void put_u32(std::vector<std::byte>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
inline void write_u32_at(std::vector<std::byte>& out, std::size_t pos, std::uint32_t v) {
  for (int i = 0; i < 4; ++i)
    out[pos + i] = static_cast<std::byte>((v >> (8 * i)) & 0xFF);
}
inline void put_u64(std::vector<std::byte>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFF));
}
inline void put_f64(std::vector<std::byte>& out, double v) {
  std::uint64_t bits;
  std::memcpy(&bits, &v, sizeof(double));
  put_u64(out, bits);
}
inline std::uint32_t read_u32_le(const std::byte* p) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(p[i])) << (8 * i);
  }
  return v;
}

struct Reader {
  const std::byte* data = nullptr;
  std::size_t len = 0;
  std::size_t pos = 0;
  // 诊断前缀(如 "compqsim: wire: " / "compqsim: exchange: malformed
  // IPC1 packet: ");静态生命周期,正常路径不构造字符串。
  const char* err_prefix = "";
  std::size_t remaining() const { return len - pos; }
  [[noreturn]] void fail(const std::string& what) const {
    throw std::runtime_error(std::string(err_prefix) + what);
  }
  void need(std::size_t n) const {
    if (remaining() < n) {
      fail("truncated at offset " + std::to_string(pos) + ", need " + std::to_string(n) +
           " bytes, have " + std::to_string(remaining()));
    }
  }
  std::uint8_t u8() {
    need(1);
    return static_cast<std::uint8_t>(data[pos++]);
  }
  std::uint16_t u16() {
    need(2);
    const std::uint16_t v = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(static_cast<std::uint8_t>(data[pos])) |
        (static_cast<std::uint16_t>(static_cast<std::uint8_t>(data[pos + 1])) << 8));
    pos += 2;
    return v;
  }
  std::uint32_t u32() {
    need(4);
    const std::uint32_t v = read_u32_le(data + pos);
    pos += 4;
    return v;
  }
  std::uint64_t u64() {
    need(8);
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
      v |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(data[pos + i])) << (8 * i);
    }
    pos += 8;
    return v;
  }
  double f64() {
    const std::uint64_t bits = u64();
    double out;
    std::memcpy(&out, &bits, sizeof(double));
    return out;
  }
};

// 块信封头(不含载荷):两线格式逐字节同式;no_encoding_msg 为表示
// 无线编码时的完整错误文案(含前缀)。
inline void write_envelope_header(std::vector<std::byte>& out,
                                  const compression::CompressedBlock& block,
                                  const char* no_encoding_msg) {
  compression::validate_block_meta(block.meta);
  put_u64(out, block.id);
  out.push_back(static_cast<std::byte>(compression::representation_to_code(block.meta.representation)));
  put_u16(out, block.meta.format_version);
  put_u32(out, block.meta.amplitude_count);
  put_u32(out, block.meta.payload_len);
  out.push_back(static_cast<std::byte>(block.meta.scalar_type));
  if (std::holds_alternative<compression::RawParams>(block.meta.params) ||
      std::holds_alternative<compression::StructuralParams>(block.meta.params)) {
    // raw/structural have no parameters.
  } else if (const auto* stream = std::get_if<compression::InterleavedParams>(&block.meta.params)) {
    put_f64(out, stream->error_bound);
  } else if (const auto* real = std::get_if<compression::RealParams>(&block.meta.params)) {
    put_f64(out, real->error_bound);
  } else if (const auto* alias = std::get_if<compression::OrbitAliasParams>(&block.meta.params)) {
    put_u64(out, alias->owner);
    put_u64(out, alias->parity);
    put_u32(out, alias->local_xor);
    out.push_back(static_cast<std::byte>(alias->phase));
  } else if (std::holds_alternative<compression::ZeroParams>(block.meta.params)) {
    // Exact zero marker has no parameters or payload.
  } else {
    throw std::runtime_error(no_encoding_msg);
  }
}

// 块信封解析(id + meta + validate_block_meta);Reader::pos 停在载荷
// 起点,载荷字节由调用方处置。err_prefix 同 Reader。
inline compression::CompressedBlock read_block_envelope(Reader& r) {
  compression::CompressedBlock block;
  block.id = r.u64();
  const std::uint8_t codec_code = r.u8();
  block.meta.representation = compression::representation_from_code(codec_code);
  block.meta.format_version = r.u16();
  if (block.meta.format_version != compression::kFormatVersion) {
    r.fail("unsupported block format version " + std::to_string(block.meta.format_version));
  }
  block.meta.amplitude_count = r.u32();
  block.meta.payload_len = r.u32();
  block.meta.scalar_type = static_cast<compression::ScalarType>(r.u8());
  if (block.meta.representation == compression::Representation::kRaw) {
    block.meta.params = compression::RawParams{};
  } else if (block.meta.representation == compression::Representation::kStructural) {
    block.meta.params = compression::StructuralParams{};
  } else if (block.meta.representation == compression::Representation::kZero) {
    block.meta.params = compression::ZeroParams{};
  } else if (block.meta.representation == compression::Representation::kQuantized) {
    block.meta.params = compression::InterleavedParams{r.f64()};
  } else if (block.meta.representation == compression::Representation::kReal) {
    block.meta.params = compression::RealParams{r.f64()};
  } else if (block.meta.representation == compression::Representation::kAlias) {
    compression::OrbitAliasParams alias;
    alias.owner = r.u64();
    alias.parity = r.u64();
    alias.local_xor = r.u32();
    alias.phase = r.u8();
    block.meta.params = alias;
  } else {
    r.fail("unsupported payload layout");
  }
  compression::validate_block_meta(block.meta);
  return block;
}

}  // namespace wire_codec
}  // namespace communication
}  // namespace compqsim
