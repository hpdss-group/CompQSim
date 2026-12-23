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
#include <string_view>
#include <variant>

#include "core/buffer_handle.hpp"
#include "core/layout.hpp"
#include "compression/plane_format.hpp"

namespace compqsim {
namespace compression {

// 统一表示家族(封闭枚举;精确性是属性而非层级,见 exactness())。
// Raw / Structural(Zero、Constant/Sparse/Product)/ Quantized / Alias。
// Structural 的 Constant/Sparse/精确 Product 子类与有损 Product 由模板
// 载荷头(kind 字节)+ 外层表示共同区分;Zero 无载荷。
// 线格式 id 即枚举序(kLossyProduct=6 自 kFormatVersion=5 起;旧版本不读取)。
enum class Representation : std::uint8_t {
  kRaw = 0,
  kZero = 1,
  kStructural = 2,
  kQuantized = 3,
  kReal = 4,
  kAlias = 5,
  kLossyProduct = 6,
};

// 存储分组(非编解码路由):kStructural 含 Zero+模板族(精确与有损
// Product 同族),kQuantized 含 Quantized+Real。编解码路由谓词用
// is_native_structure_path(模板族+Real),二者不可互换。
enum class RepresentationFamily : std::uint8_t { kRaw, kStructural, kQuantized, kAlias };

inline constexpr RepresentationFamily representation_family(Representation representation) noexcept {
  switch (representation) {
    case Representation::kRaw: return RepresentationFamily::kRaw;
    case Representation::kZero:
    case Representation::kStructural:
    case Representation::kLossyProduct: return RepresentationFamily::kStructural;
    case Representation::kQuantized:
    case Representation::kReal: return RepresentationFamily::kQuantized;
    case Representation::kAlias: return RepresentationFamily::kAlias;
  }
  return RepresentationFamily::kRaw;
}

// 精确性属性:Raw/Zero/Structural 精确重建;Quantized/Real/LossyProduct
// 为有损(误差界 >0 或实测矩非恒等);Alias 的精确性取决于 Owner。
enum class Exactness : std::uint8_t { kExact, kLossy, kDerived };

inline constexpr Exactness exactness(Representation representation) noexcept {
  switch (representation) {
    case Representation::kRaw:
    case Representation::kZero:
    case Representation::kStructural: return Exactness::kExact;
    case Representation::kQuantized:
    case Representation::kReal:
    case Representation::kLossyProduct: return Exactness::kLossy;
    case Representation::kAlias: return Exactness::kDerived;
  }
  return Exactness::kLossy;
}

inline constexpr bool is_real_representation(Representation representation) noexcept {
  return representation == Representation::kReal;
}

// 模板族谓词:精确结构模板(Constant/Sparse/精确 Product)与有损 Product
// 同属模板载荷,只是精确性不同;存储族与路由据此归类,不能再假设模板必精确。
inline constexpr bool is_template_representation(Representation representation) noexcept {
  return representation == Representation::kStructural ||
         representation == Representation::kLossyProduct;
}

// 编解码路由谓词:NativeStructureCodec 路径(模板结构包 + 实数投影包)。
// 与 representation_family 的存储分组不同维度(Zero 不在此列、Real 在此列)。
inline constexpr bool is_native_structure_path(Representation representation) noexcept {
  return is_template_representation(representation) || is_real_representation(representation);
}

// 诊断/统计用名称(非线格式契约;线格式只经 Representation 枚举序)。
inline constexpr const char* representation_name(Representation representation) noexcept {
  switch (representation) {
    case Representation::kRaw: return "raw";
    case Representation::kZero: return "zero";
    case Representation::kStructural: return "index_template";
    case Representation::kQuantized: return "native";
    case Representation::kReal: return "real_projection";
    case Representation::kAlias: return "orbit_alias";
    case Representation::kLossyProduct: return "lossy_product";
  }
  return "unknown";
}

// Options.codec(公开配置字符串,仅 "native"/"raw")到表示的唯一映射。
Representation representation_for_options_codec(std::string_view codec);

// 当前编码格式版本(v5;v4 及更早块格式/线格式一律拒绝,不保留读取路径)。
inline constexpr std::uint16_t kFormatVersion = 5;

// 表示私有参数(按表示解释的封闭变体;Raw 无参数)。
struct RawParams {};

// Structural(模板)参数:Constant/Sparse/Product 子类在载荷头内区分,
// 元数据侧无额外参数(精确 Structural 与有损 LossyProduct 共用)。
struct StructuralParams {};

// Native AoS packets also encode one stream of 2N FP32 scalars. The
// representation identity is already in BlockMeta; only its effective ABS bound is extra.
struct InterleavedParams {
  double error_bound = 0.0;
};
inline constexpr std::uint64_t kInterleavedParamsBytes = 8;

// Real-projection packets(Quantized 家族的实数标量流);误差界同为 8 B。
struct RealParams {
  double error_bound = 0.0;
};

struct OrbitAliasParams {
  BlockId owner;
  std::uint64_t parity;
  std::uint32_t local_xor;
  std::uint8_t phase;
};
inline constexpr std::size_t kOrbitAliasParamsBytes = 8+8+4+1;

using CodecParams = std::variant<RawParams, ZeroParams, StructuralParams, InterleavedParams,
                                 RealParams, OrbitAliasParams>;

// 公共块描述:随块持久,解码仅凭块自身元数据,不依赖全局 Options。
struct BlockMeta {
  Representation representation = Representation::kRaw;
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

// Only this canonical form may be represented by a presence bit or
// reconstructed locally without reading the original packet.
inline bool is_canonical_zero(const CompressedBlock& block, std::uint64_t amplitudes) noexcept {
  const auto& m = block.meta;
  return m.representation == Representation::kZero && m.amplitude_count == amplitudes &&
         m.format_version == kFormatVersion && m.scalar_type == ScalarType::kFp32 &&
         std::holds_alternative<ZeroParams>(m.params) && !m.payload_len &&
         block.payload.null() && !block.payload.capacity;
}

// 有损表示谓词(精确性见 exactness())。
inline bool is_lossy_representation(Representation representation) noexcept {
  return exactness(representation) == Exactness::kLossy;
}
// 需要载荷编解码器的表示(非 Raw/Zero/Alias):模板族/Quantized/Real。
// 旧 is_lossy_codec 的路由用法由此承接;明确排除 Zero,载荷解码限制用它。
inline constexpr bool is_encoded_payload_representation(Representation representation) noexcept {
  return is_template_representation(representation) ||
         representation == Representation::kQuantized ||
         representation == Representation::kReal;
}
inline constexpr bool is_compressed_representation(const BlockMeta& meta) noexcept {
  return is_encoded_payload_representation(meta.representation);
}

// 批量/原生重载资格:Zero 有专门的清零路径且 refill 依赖输入序列一致,
// 因此重载路由必须保留 Zero,不能复用载荷编解码谓词。
inline constexpr bool is_batch_reload_representation(Representation representation) noexcept {
  return representation == Representation::kZero ||
         is_encoded_payload_representation(representation);
}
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
std::uint64_t max_encoded_bytes(Representation representation, std::uint32_t block_qubits);

// 精确报价只对已准备包成立,等于其序列化字节(见 envelope_format 的
// exact_packet_bytes),不得以预测/上界字节冒充。
struct ExactQuote {
  std::uint64_t bytes = 0;  // envelope_header_size(meta) + payload_len
};

}  // namespace compression
}  // namespace compqsim
