// 块信封格式契约:codec 注册表(字符串 ↔ 线格式码)与信封头尺寸。
// 线格式序列化本身在 communication/wire_format;本头只承载两层共用的
// 尺寸与编号契约,使 backend 编解码不必依赖通信头计算字节数。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "compression/block_format.hpp"

namespace compqsim::compression {

// 块信封固定前缀:id u64, codec u8, format_version u16, amplitude_count u32,
// payload_len u32, scalar_type u8(20 bytes)。已退役的计算布局字节不在内;
// Native 载荷恒为 AoS。
inline constexpr std::size_t kEnvelopePrefixSize = 20;

// Bound all packet counts before allocation or collective sums. A stage
// can also carry a single FP32 reconstruction gain.
bool state_byte_counts_fit(const StateLayout& layout) noexcept;

// codec 注册表:线格式用 u8,进程内用字符串;两端必须一致。
// 未知 codec(字符串或码)抛 std::runtime_error —— 协议错误,不容转发。
std::uint8_t codec_to_code(const std::string& codec);
std::string codec_from_code(std::uint8_t code);

// 信封头大小(不含 payload):按块元数据的 codec 参数部分。
std::size_t envelope_header_size(const BlockMeta& meta);

}  // namespace compqsim::compression
