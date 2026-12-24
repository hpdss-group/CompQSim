// 测试块夹具唯一定义:Raw 元数据构造与填充块构造(原十处本地副本合一)。
// 均显式设置 Representation::kRaw(不依赖 BlockMeta 默认值)。
#pragma once

#include <cstdint>

#include "compression/block_format.hpp"
#include "core/layout.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim::test {

inline compression::BlockMeta raw_meta(const StateLayout& layout) {
  compression::BlockMeta meta;
  meta.representation = compqsim::compression::Representation::kRaw;
  meta.amplitude_count = static_cast<std::uint32_t>(layout.block_amplitudes());
  meta.payload_len = static_cast<std::uint32_t>(layout.block_bytes());
  return meta;
}

inline compression::BlockMeta raw_meta(std::uint32_t amps, std::uint32_t payload_len) {
  compression::BlockMeta meta;
  meta.representation = compqsim::compression::Representation::kRaw;
  meta.amplitude_count = amps;
  meta.payload_len = payload_len;
  return meta;
}

inline compression::CompressedBlock raw_block(std::uint64_t id, std::byte fill,
                                              std::uint32_t len) {
  return memory::make_block(id, raw_meta(len / 8, len), fill, len);
}

}  // namespace compqsim::test
