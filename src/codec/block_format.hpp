// 块编码格式与元数据契约(HIP-free)。本目录(src/codec)是压缩/编解码
// 的隔离层:格式与元数据在此,设备编解码实现按 codec 分子目录
//(如 hipszp/),经 device_codec.hpp 的接口接入执行上下文。
//
// 核心约定之一:编码格式独立于计算布局——AoS 交错是解码后的门计算
// 布局;编码载荷可采用其它坐标表示、分量布局与压缩算法,由 Codec 负责
// 还原计算布局。公共块描述(BlockMeta)与 Codec 私有参数(RawParams /
// HipSZpParams)分开:未来压缩器扩展自己的参数变体,不往顶层追加字段。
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

namespace compqsim {
namespace codec {

inline constexpr const char* kCodecRaw = "raw";
inline constexpr const char* kCodecHipSZp = "hipszp";

// 当前编码格式版本(载荷布局随版本演进;解码按块自身 format_version)。
inline constexpr std::uint16_t kFormatVersion = 1;

// HipSZp 误差界模式(bound_mode):请求哪种误差界。
inline constexpr std::uint8_t kBoundModeAbs = 0;  // 绝对:每实分量严格绝对界
inline constexpr std::uint8_t kBoundModeRel = 1;  // 相对:每块按块内最大振幅解析

// Codec 私有参数(按 codec 解释;Raw 无参数)。
struct RawParams {};

struct HipSZpParams {
  std::uint8_t bound_mode = kBoundModeAbs;  // 误差界模式(kBoundModeAbs/Rel)
  // 实际编码采用的绝对误差界(每实分量,内核消费的值)。abs 模式 =
  // 请求值;rel 模式 = 编码守护就绪后按 rel_error_bound × max|x| 逐块
  // 解析并回填(解码仅凭此值,不依赖全局 Options)。
  double error_bound = 0.0;
  // rel 模式的请求相对界(每块误差 ≤ rel × 块内最大 |实分量|);
  // abs 模式恒 0。
  double rel_error_bound = 0.0;
};

using CodecParams = std::variant<RawParams, HipSZpParams>;

// 公共块描述:随块持久,解码仅凭块自身元数据,不依赖全局 Options。
struct BlockMeta {
  std::string codec = kCodecRaw;
  std::uint16_t format_version = kFormatVersion;
  std::uint32_t amplitude_count = 0;  // 2^b
  std::uint32_t payload_len = 0;
  CodecParams params = RawParams{};
  // 零证书:is_zero=true 表示该块振幅严格为零,不携带编码载荷
  //(payload_len == 0 且 payload 为空句柄)。证书只由可信来源产生
  //(初始化零块、编码守护 max_abs==0、全零组快速路径输出)。
  // is_zero=false 仅表示无证书,不保证数值非零 —— 允许保守漏判
  //(如量化归零的近零块),后续版本可从 codec 量化结果补源。
  bool is_zero = false;
};

// 规范 Zero 元数据:is_zero=true、payload_len=0。codec/params/振幅数
// 保留(块几何与下游编码参数一致);载荷不存在,无需任何零编码字节。
BlockMeta make_zero_meta(const std::string& codec, const CodecParams& params,
                         std::uint32_t amplitude_count);

// 零证书不变量:is_zero ⟹ 无载荷(payload_len == 0)。发布/安装/线格式
// 解码在契约构建下断言;违反 = 编程误用,不是数据错误。
constexpr bool zero_certificate_consistent(const BlockMeta& meta) {
  return !meta.is_zero || meta.payload_len == 0;
}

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
// codec=="hipszp" 时 bound 二选一:abs > 0 → abs 模式;否则 rel > 0 → rel
// 模式;两者皆非正或皆正抛错。
CodecParams make_requested_params(const std::string& codec, double abs_error_bound,
                                  double rel_error_bound);

// Zero 状态块:零证书 + 空载荷(无池租约、无编码字节、无设备驻留对象)。
// 身份/发布/撤销/传输语义与普通块一致 —— Zero 是载荷表示,不是旁路路径。
CompressedBlock make_zero_block(BlockId id, const std::string& codec,
                                const CodecParams& params, std::uint32_t amplitude_count);

// 每块编码载荷的保守容量上界(字节)。
//   raw:块字节精确(2^b × 16);
//   hipszp(plain f64):ceil(nbEle/32)×129B + ceil(nbEle/32768)×1024B,
//     nbEle = 2^(b+1)(交错 re/im 的 double 数)。实例测试只能验证不能
//     证明该界。
std::uint64_t max_encoded_bytes(const std::string& codec, std::uint32_t block_qubits);

}  // namespace codec
}  // namespace compqsim
