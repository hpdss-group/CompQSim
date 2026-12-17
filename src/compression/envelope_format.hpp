// 块信封格式契约:表示枚举 ↔ 线格式码与信封头尺寸(v4)。
// 线格式序列化本身在 communication/wire_format;本头只承载两层共用的
// 尺寸与编号契约,使 backend 编解码不必依赖通信头计算字节数。
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "compression/block_format.hpp"

namespace compqsim::compression {

// 块信封固定前缀:id u64, representation u8, format_version u16,
// amplitude_count u32, payload_len u32, scalar_type u8(20 bytes)。
// 已退役的计算布局字节不在内;Native 载荷恒为 AoS。
inline constexpr std::size_t kEnvelopePrefixSize = 20;

// 表示注册表:线格式用 u8(枚举序,v4 起唯一定义),未知码抛
// std::runtime_error —— 协议错误,不容转发。
std::uint8_t representation_to_code(Representation representation);
Representation representation_from_code(std::uint8_t code);

// 信封头大小(不含 payload):按块元数据的表示参数部分。
std::size_t envelope_header_size(const BlockMeta& meta);

// 已准备包的唯一精确报价口径:envelope_header_size(meta) + payload_len。
// 预测报价(PredictedQuote)不经此式,不得冒充精确报价。
inline std::uint64_t exact_packet_bytes(const BlockMeta& meta) noexcept {
  return envelope_header_size(meta) + meta.payload_len;
}
inline ExactQuote exact_quote(const BlockMeta& meta) noexcept {
  return ExactQuote{exact_packet_bytes(meta)};
}

// Provable lower bound (envelope-inclusive) on every nonzero Planar Generic
// outcome for one logical block of `amplitudes` FP32 amplitudes: either a
// quantized native packet or the exact Raw alternative, whichever the
// encoder actually produces. A template/Real packet strictly smaller than
// this bound therefore beats Generic without preparing Generic at all.
// Derivation (native_packet.hpp): each native stream payload is a 16-byte
// internal header, a 2-byte directory entry per 16384-byte chunk, and at
// least 1 data byte per chunk (native_packet_valid rejects length 0); a
// multichunk block additionally carries the chunk directory. Returns
// nullopt for geometries outside the current encoders (unknown: callers
// must compare real packets). Zero blocks are excluded: their Generic
// outcome is the 20-byte Zero envelope, handled by the Zero source.
std::optional<std::uint64_t> quantized_generic_lower_bound_bytes(
    std::uint32_t amplitudes) noexcept;

}  // namespace compqsim::compression
