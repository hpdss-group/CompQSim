// 块编码格式与元数据契约(HIP-free)。
//
// Native packets are always AoS (interleaved) FP32 streams; the compute layout
// is converted at the codec boundary. For b > 16 a block payload is split into
// 2^16-amplitude subchunks with an explicit chunk directory.
// Raw and Zero are exact internal representations. Persistent block parameters
// belong to the payload and are not user-selectable compression modes.
//
// 核心约定之四:编码缓冲可被传输层直接使用——Codec 只接受和产生编码
// 载荷,缓冲驻留位置与搬运方式由存储/内存/通信层决定;持久化落点
// (D2H 或设备直写)由编排层选择。通信聚合保持逻辑块边界(一个消息可含多块,附块 ID、长度、
// 格式;聚合不改变逻辑块大小);跨节点网络格式需显式序列化元数据,
// 进程内 BlockMeta 原生对象不得直接充当协议。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>

#include "core/buffer_handle.hpp"
#include "core/layout.hpp"
#include "compression/plane_format.hpp"

namespace compqsim {
namespace compression {

inline constexpr const char* kCodecRaw = "raw";
inline constexpr const char* kCodecNative = "native";
inline constexpr const char* kCodecZero = "zero";
inline constexpr const char* kCodecOrbitAlias = "orbit_alias";
inline constexpr const char* kCodecTemplate = "index_template";
inline constexpr const char* kCodecReal = "real_projection";

inline bool is_real_projection_codec(std::string_view codec) {
  return codec == kCodecReal;
}

// 结构 codec(NativeStructureCodec 路径):模板与实数投影两类包。
inline bool is_structure_codec(std::string_view codec) {
  return codec == kCodecTemplate || is_real_projection_codec(codec);
}

// 当前编码格式版本(载荷布局随版本演进;解码按块自身 format_version)。
inline constexpr std::uint16_t kFormatVersion = 3;

// Codec 私有参数(按 codec 解释;Raw 无参数)。
struct RawParams {};

// Native AoS packets also encode one stream of 2N FP32 scalars. The
// codec identity is already in BlockMeta; only its effective ABS bound is extra.
struct InterleavedParams {
  double error_bound = 0.0;
};
inline constexpr std::uint64_t kInterleavedParamsBytes = 8;

struct OrbitAliasParams {
  BlockId owner;
  std::uint64_t parity;
  std::uint32_t local_xor;
  std::uint8_t phase;
};
inline constexpr std::size_t kOrbitAliasParamsBytes = 8+8+4+1;

using CodecParams = std::variant<RawParams, ZeroParams, InterleavedParams, OrbitAliasParams>;

// 公共块描述:随块持久,解码仅凭块自身元数据,不依赖全局 Options。
struct BlockMeta {
  std::string codec = kCodecRaw;
  std::uint16_t format_version = kFormatVersion;
  ScalarType scalar_type = ScalarType::kFp32;
  std::uint32_t amplitude_count = 0;  // 2^b
  std::uint32_t payload_len = 0;
  CodecParams params = RawParams{};
};

// 编码块 = 逻辑块身份 + 块元数据 + 载荷租约。
// BlockId 是量子态的逻辑身份(驻留与搬运独立于身份,核心约定之二)。
// payload 是 MemoryManager 槽位的持有型句柄:块对象存活期间租约保持,
// 析构即归还(RAII);move-only —— 每份资源始终有明确持有者。载荷字节
// 只经 memory 层访问接口读写(Host 槽);BlockMeta.payload_len 是有效
// 编码长度的唯一来源,BufferHandle.capacity 是实际保留容量。
struct CompressedBlock {
  BlockId id = 0;
  BlockMeta meta;
  BufferHandle payload;

  CompressedBlock() = default;
  CompressedBlock(CompressedBlock&& other) noexcept;
  CompressedBlock& operator=(CompressedBlock&& other) noexcept;
  ~CompressedBlock();
  CompressedBlock(const CompressedBlock&) = delete;
  CompressedBlock& operator=(const CompressedBlock&) = delete;

  // 显式释放租约并置空(析构同效)。
  void reset() noexcept;
};

bool is_lossy_codec(const std::string& codec) noexcept;
// Native streams retained in a published packet, derived from its final
// metadata alone: generic native blocks count one stream per 2^16-amplitude
// chunk, template/real packets count one, raw/zero/orbit-alias count zero.
std::uint32_t retained_native_streams(const BlockMeta& meta) noexcept;
// These checks are required in Release as well as Debug before any device decode.
void validate_block_meta(const BlockMeta& meta);

// Host ingress checks the native header/directory and its encoded extents
// before uploading bytes. Internal device packets come from the guarded native
// encoder; validating them must not add a synchronization to its async path.
void validate_host_block_payload(const BlockMeta& meta, const std::byte* payload,
                                 std::size_t length);

// 最终持久载荷上界(2^b × 8 字节)。原生编码加信封不更小时选 Raw;
// 原生编码输出和 scratch 的分配上界由 backend 独立计算。
std::uint64_t max_encoded_bytes(const std::string& codec, std::uint32_t block_qubits);

}  // namespace compression
}  // namespace compqsim
