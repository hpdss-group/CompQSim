// 块编码格式与元数据契约(HIP-free)。
//
// 核心约定之一:编码格式独立于计算布局——AoS 交错是解码后的门计算
// 布局;编码载荷可采用其它坐标表示、分量布局与压缩算法,由 Codec 负责
// 还原计算布局。公共块描述(BlockMeta)与 Codec 私有参数(RawParams /
// HipSZParams)分开:未来压缩器扩展自己的参数变体,不往顶层追加字段。
//
// 核心约定之四:编码缓冲可被传输层直接使用——Codec 只接受和产生编码
// 载荷,缓冲驻留位置与搬运方式由存储/内存/通信层决定;D2H 只是首版
// 持久化策略。通信聚合保持逻辑块边界(一个消息可含多块,附块 ID、长度、
// 格式;聚合不改变逻辑块大小);跨节点网络格式需显式序列化元数据,
// 进程内 BlockMeta 原生对象不得直接充当协议。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>

#include "core/buffer_handle.hpp"
#include "core/layout.hpp"
#include "compression/plane_format.hpp"

namespace compqsim {
namespace compression {

inline constexpr const char* kCodecRaw = "raw";
inline constexpr const char* kCodecHipSZ = "hipsz";
inline constexpr const char* kCodecPFPL = "pfpl";
inline constexpr const char* kCodecPFPLRaw = "pfpl_raw";
inline constexpr const char* kCodecPFPLXor = "pfpl_xor";
inline constexpr const char* kCodecPcodec = "pcodec";
inline constexpr const char* kCodecZero = "zero";

// 当前编码格式版本(载荷布局随版本演进;解码按块自身 format_version)。
inline constexpr std::uint16_t kFormatVersion = 2;

// Codec 私有参数(按 codec 解释;Raw 无参数)。
struct RawParams {};

// Version-2 AoS hipSZ packets contain one native stream of 2N FP32 scalars.
struct HipSZParams {
  std::uint8_t mode = 0;              // 0 = plain(本 vendored 版本仅此模式)
  double error_bound = 0.0;           // 实际编码采用的绝对误差界(每实分量)
  std::uint8_t component_layout = 0;  // 0 = 交错 re/im(AoS)
};
inline constexpr std::uint64_t kHipSZParamsBytes = 10;

// PFPL-family AoS packets also encode one stream of 2N FP32 scalars. The
// codec identity is already in BlockMeta; only its effective ABS bound is extra.
struct InterleavedParams {
  double error_bound = 0.0;
};
inline constexpr std::uint64_t kInterleavedParamsBytes = 8;
// Native FP32 PFPL version tag; the HIP adapter checks it against the pinned
// dependency. Host payload validation must also work without a HIP build.
inline constexpr std::uint32_t kPfplFp32DitherPacketMagic = 0x31445450U;
inline constexpr std::uint32_t kPfplFp32ZeroDitherPacketMagic = 0x32445450U;
inline constexpr std::size_t kPfplFp32DitherHeaderBytes = 48;
inline constexpr std::uint32_t kPfplFp32GridPacketMagic = 0x31475150U;
inline constexpr std::uint32_t kPfplFp32SelectiveGridPacketMagic = 0x32475150U;
inline constexpr std::uint16_t kPfplFp32ChunkGridFlag = 0x8000U;
inline constexpr std::uint16_t kPfplFp32ChunkLengthMask = 0x7fffU;

using CodecParams = std::variant<RawParams, HipSZParams, PlanarParams, ZeroParams,
                                 InterleavedParams>;

// 公共块描述:随块持久,解码仅凭块自身元数据,不依赖全局 Options。
struct BlockMeta {
  std::string codec = kCodecRaw;
  std::uint16_t format_version = kFormatVersion;
  ScalarType scalar_type = ScalarType::kFp32;
  PayloadLayout layout = PayloadLayout::kAoS;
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

// 请求参数的规范化构造(Options → CodecParams;非法组合抛 invalid_argument)。
CodecParams make_requested_params(const std::string& codec, double abs_error_bound);

bool is_lossy_codec(const std::string& codec) noexcept;
// These checks are required in Release as well as Debug before any device decode.
void validate_block_meta(const BlockMeta& meta);

// Host ingress checks the native interleaved header and its encoded extents
// before uploading bytes. Internal device packets come from the guarded native
// encoder; validating them must not add a synchronization to its async path.
void validate_host_block_payload(const BlockMeta& meta, const std::byte* payload,
                                 std::size_t length);

// 最终持久载荷上界(2^b × 8 字节)。平面压缩加元数据不更小时选 Raw;
// 原生编码输出和 scratch 的分配上界由 backend 独立计算。
std::uint64_t max_encoded_bytes(const std::string& codec, std::uint32_t block_qubits);

}  // namespace compression
}  // namespace compqsim
