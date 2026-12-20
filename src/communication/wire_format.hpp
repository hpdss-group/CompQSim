// 线格式 v4:块消息的显式序列化(AoS 单载荷;b>16 子包目录)。小端、版本化;
// 进程内 BlockMeta 原生对象不得直接充当协议,
// 跨进程序列化只经本模块。聚合保持逻辑块边界(核心约定四):一条消息
// 可含多块,块信封自描述,聚合不改变逻辑块大小、不重新压缩。
//
// 本模块纯字节处理,不依赖 MPI/HIP —— CPU 单元测试直接覆盖。
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "communication/payload_transfer_port.hpp"
#include "compression/block_format.hpp"
#include "compression/envelope_format.hpp"
#include "core/buffer_handle.hpp"

namespace compqsim {
namespace communication {

// 消息类型:多块聚合 / 超阈值单块。查询不经线格式(振幅取回为
// owner 解码 + Bcast);预留码 AMP_REPLY/CONTROL 已随该
// 设计定案移除,新增类型须改版本号。
enum class MessageType : std::uint8_t {
  kBlockBatch = 1,   // 聚合消息:块数 ≤ K 且整条 ≤ B
  kBlockSingle = 2,  // 单块消息:允许超过 B(上界见 single_block_upper_bound)
};

constexpr std::uint32_t kWireMagic = 0x51534331;  // "CQS1"(小端读序)
constexpr std::uint16_t kWireVersion = 4;

// 消息头:固定 13 字节(magic u32, version u16, type u8, count u16, payload_len u32)。
constexpr std::size_t kMessageHeaderSize = 13;
// IPC1 包头:固定 90 字节(magic u32, version u16, generation u64, handle 64B,
// total_slab u64, count u32)。封包(mpi_exchange)与长度上界共用此定义,
// 两套线格式不得各自维护包头尺寸。
inline constexpr std::size_t kIpcPacketHeaderSize = 90;
// IPC1 单条目最大额外开销:storage kind 1B + slab 偏移 8B(内联 Host 条目
// 以载荷字节取代偏移,上界取两者最大)。
inline constexpr std::size_t kIpcEntryMaxOverheadBytes = 9;
// 块信封前缀尺寸与 codec 注册表见 compression/envelope_format.hpp。

// 最大信封尺寸(别名表示:前缀 + 别名参数;其余表示皆不超过)。
inline constexpr std::size_t kMaxEnvelopeBytes =
    compression::kEnvelopePrefixSize + compression::kOrbitAliasParamsBytes;
// 窗口准入统一单块包开销上界(两线格式共用):IPC1 包头 + 最大信封 +
// IPC1 条目最大开销。按块全额计价包头是保守上界(实际每包一份),
// 保证任意分包与混排下准入不低估收发缓冲;wire 格式的对应项
// (消息头更小、无条目开销)由同一最大式覆盖。封包、消息上界校验与
// 窗口准入共用本定义,不再各自维护信封/包头尺寸。
inline constexpr std::size_t kPacketBlockOverheadBytes =
    kIpcPacketHeaderSize + kMaxEnvelopeBytes + kIpcEntryMaxOverheadBytes;

// 单块包上界 = 消息头 + 信封 + max(Raw 字节, 请求表示编码上界)
// (回退载荷是 raw 字节,可超过 原生编码上界 —— 与 runtime 容量校验同式)。
std::uint64_t single_block_upper_bound(compression::Representation representation,
                                       std::uint32_t block_qubits);

// IPC1 单块包上界 = IPC1 包头 + 信封 + 条目开销 + 同上载荷上界。同一目标
// 混有 Device 与 Host 块时 Host 块也可能走 IPC1 内联封装,其长度必须由
// 本式覆盖 —— 与 wire 上界共同决定消息上界。
std::uint64_t ipc_single_block_upper_bound(compression::Representation representation,
                                           std::uint32_t block_qubits);

// 消息上界(双覆盖):max(B, wire 单块包上界, IPC1 单块包上界)。B 为整条
// 聚合消息字节上限(含消息头与全部块信封)。两种线格式共用同一描述协商
// 与契约校验,故消息上界必须覆盖两者中较大的单包长度。
std::uint64_t message_upper_bound(std::uint64_t aggregate_bytes_cap,
                                  compression::Representation representation,
                                  std::uint32_t block_qubits);

// 序列化一条多块消息(块序保持输入序;payload_len 覆盖全部信封+载荷)。
// blocks 为非拥有指针,仅在本调用内解引用(调用者存储拷入消息即别名
// 解除)。blocks 为空时返回空 vector(不产生空消息)。
std::vector<std::byte> encode_message(
    MessageType type, const std::vector<const compression::CompressedBlock*>& blocks,
    const ScratchBudget& budget, PayloadTransferPort& port);

// 解析并严格校验:magic/版本/类型已知/count 与实际信封数一致/payload_len
// 与总长一致/未知 codec/整数溢出/剩余字节。失败抛 std::runtime_error
// ("compqsim: wire: ..." —— 协议错误类)。
std::vector<compression::CompressedBlock> decode_message(const std::byte* data,
                                                          std::size_t len,
                                                          PayloadTransferPort& port);

// Same wire validation as decode_message, but attempts to place non-empty block payloads
// into MemoryTier::kDevice on `device_id` via batched scatter_h2d_batch, spilling cleanly
// to Host when device_id < 0, no allocator is attached, or the device budget is tight.
std::vector<compression::CompressedBlock> decode_message_to_tier(
    const std::byte* data, std::size_t len, int device_id, std::uint64_t device_budget_mb,
    std::uint64_t host_budget_mb, PayloadTransferPort& port);

// 打包参数:K = 每条聚合消息的最大块数;B = 整条聚合消息字节上限(默认
// 8 / 4 MiB,Options 可覆盖;测试可压到 1×1 强制多轮)。
struct PackingConfig {
  std::size_t max_blocks_per_message = 8;
  std::uint64_t max_message_bytes = std::uint64_t{4} << 20;
};

// 打包发送块集合:按 [K, B] 阈值切分为若干完整线格式消息;单块超过 B
// 时独立成包(kBlockSingle,允许超 B)。空输入 → 无包。指针仅在本调用
// 内解引用(与 encode_message 同一快照契约)。
std::vector<std::vector<std::byte>> pack_blocks(
    const std::vector<const compression::CompressedBlock*>& blocks, const PackingConfig& cfg,
    const ScratchBudget& budget, PayloadTransferPort& port);

}  // namespace communication
}  // namespace compqsim
