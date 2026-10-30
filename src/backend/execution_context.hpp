// ExecutionContext:设备执行上下文的 HIP-free 契约(实现在 src/backend/hip,
// HIP=OFF 时由 compqsim 内 stub 提供)。单槽位阶段的执行资源所有者:
// 设备置位、单 Stream、工作集缓冲、每块编码 IO 缓冲(按启用 Codec 需求;
// Raw 恒等编解码零额外设备缓冲)、有界 pinned staging。持久块存储不在
// 本类型 —— MemoryManager 管理编码载荷的本地存储。
//
// 三段完成条件(资源生命周期契约,v1 在边界同步,不实现状态机):
//   输入完成 = 本组全部旧载荷上传完毕(旧 Host 输入缓冲可释放);
//   长度完成 = 本组全部新编码长度可读(Host 可按实际长度安排输出);
//   载荷完成 = 本组全部新载荷 persist 完毕(可提交新块,设备输出缓冲可复用)。
//
// 统一执行流程(编解码接口统一,具体设备操作不同;Raw = 恒等实现):
//   Host 编码载荷 → H2D → 设备解码到 WorkingSet → 门执行 → 设备编码
//   → 显式编码结果 → persist 到持久缓冲 → 校验 → 提交。
#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <memory>

#include "backend/executor.hpp"
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"
#include "compression/block_format.hpp"
#include "compression/error_control.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

// 显式编码结果:persist 系列的唯一输入。载荷来源(设备侧)保证存活至
// persist 的最后一次读取完成;同一执行槽位至多一个未消费的临时编码
// 结果(接口约束 —— persist 消费后来源方可复用)。
struct EncodedResult {
  compression::BlockMeta meta;     // 实际元数据(最终 codec 与 payload_len)
  std::uint64_t length = 0;        // 实际编码长度(== meta.payload_len)
  std::uint64_t token = 0;         // 消费身份(上下文校验;防陈旧结果 persist)
  std::uint64_t ws_rank = 0;       // 载荷来源:工作集槽位(Raw/回退)
  bool from_encoded_io = false;    // 载荷来源:设备编码缓冲(hipSZ 成功路径)
  // 载荷来源:全零块模板设备缓冲(守护判零的快路径;与逐块压缩输出逐
  // 字节相同 —— 同一 kernel/几何/全零输入的确定性契约)。
  bool from_zero_template = false;
};

// ④异步编码推进单元(操作内部状态;无通用 Future):守护结果就绪 →
// 编码或 Raw 决策 → 编码长度就绪。同一执行槽位至多一个在途 AsyncEncode
//(与 EncodedResult 的单结果约束同源)。
struct AsyncEncode {
  enum class Phase : std::uint8_t {
    kRawReady = 0,      // Raw/回退:长度即块字节,可直接 persist
    kGuardPending,      // hipSZ 守护(max-abs)在途
    kCompressPending,   // 压缩在途,长度未就绪
    kPlanarReady,       // Synchronous native roundtrip and quality are complete.
    kInterleavedReady,  // Original hipSZ async guard/compress pipeline is complete.
    kFailed = 0xFF,     // 推进失败(错误已抛出;终态)
  };
  Phase phase = Phase::kRawReady;
  std::uint64_t token = 0;      // 消费身份(转 EncodedResult 时携带)
  std::uint64_t ws_rank = 0;    // 工作集槽位
  std::uint32_t block_qubits = 0;
  compression::CodecParams requested;
};

class ExecutionContext {
 public:
  virtual ~ExecutionContext() = default;

  // 工作集振幅数 = 2^max(b + |inner|)(至少容纳一个块,供初始化/查询)。
  virtual std::uint64_t workspace_amplitudes() const = 0;
  // 工作集设备句柄(不透明非空,仅用于指针非空类校验)。
  virtual const void* workspace_handle() const = 0;

  // 上传一个块的编码载荷到工作集槽位 rank(Raw:直达槽位,即恒等解码)。
  virtual void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                            const std::byte* payload, std::uint64_t len) = 0;
  // 设备驻留载荷的上传(D2D;同 upload_block 语义,来源为 MemoryManager
  // Device 槽的设备指针)。②起可用。
  virtual void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                                   const void* device_payload, std::uint64_t len) = 0;
  // 设备解码:槽位 rank 的载荷 → 工作集(Raw:no-op)。
  virtual void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) = 0;
  // 按原序提交整段门到工作集(先完成整段参数校验再提交任何 kernel)。
  virtual void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                              std::uint32_t ws_qubits) = 0;
  // 设置当前有效工作集范围(振幅数;Stage 边界调用)。缩放/扫描只作用
  // 于有效范围;工作集缓冲仍按计划最大位宽一次分配(不重分)。
  virtual void set_valid_range(std::uint64_t amplitudes) = 0;
  // 有效范围内的一致标量乘(组间相对相位用;D4 条件模板使用)。
  virtual void scale_working_set(std::complex<double> factor) = 0;
  // 设备编码:工作集槽位 rank → 临时编码输出,返回显式编码结果。
  // Raw:恒等(载荷即工作集字节);hipSZ:守护+压缩,越支持域或大于
  // raw 字节时落 Raw 回退并如实写回 meta(D3)。同步语义(查询/初始化
  // 等安全点路径)= begin_encode + advance_encode 至就绪。
  virtual EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                                     const compression::CodecParams& requested) = 0;

  // ④:启动槽位 rank 的异步编码(Raw 立即 kRawReady;hipSZ 提交守护
  // 扫描后返回 kGuardPending)。同一槽位至多一个在途 AsyncEncode。
  virtual AsyncEncode begin_encode(std::uint64_t rank, std::uint32_t block_qubits,
                                   const compression::CodecParams& requested) = 0;
  // 推进:守护结果就绪 → 编码或 Raw 决策;压缩长度就绪 → 填 out 并返回
  // true(此后可构造 EncodedResult 并 persist)。未就绪返回 false(不阻
  // 塞)。非有限振幅仍为模拟失败(抛出)。同步等待由调用方循环实现。
  virtual bool advance_encode(AsyncEncode& state, EncodedResult& out) = 0;
  // 持久化:把编码结果的载荷显式落到目标 Host 缓冲(经 pinned staging;
  // ①同步语义 —— 返回即字节就绪)。同一结果至多 persist 一次(重复或
  // 陈旧结果抛 std::invalid_argument)。
  virtual void persist(const EncodedResult& result, std::byte* dst,
                       std::uint64_t cap) = 0;
  // 持久化的设备落点(D2D,同消费约束;产出即驻留路径)。
  virtual void persist_to_device(const EncodedResult& result, void* device_dst,
                                 std::uint64_t cap) = 0;

  // ④:异步 persist(Host 落点)—— 提交设备→pinned staging 的 D2H,
  // 不等待;最终 pinned→dst 拷贝由 poll_persists 在事件完成后执行。
  // dst 须存活至 poll_persists 报告落定(操作持有租约保证)。同 EncodedResult
  // 单次消费约束。
  virtual void persist_async(const EncodedResult& result, std::byte* dst,
                             std::uint64_t cap) = 0;
  // 推进全部未完成的异步 persist(事件查询;完成即最终拷贝并释放
  // staging 槽)。返回 false = 全部落定;true = 仍有在途。
  virtual bool poll_persists() = 0;
  // 从工作集起始处读取字节(查询侧单块解码用)。
  virtual void read_workspace(std::byte* out, std::uint64_t bytes) = 0;
  // 等待全部已提交设备操作完成(载荷完成边界)。
  virtual void synchronize() = 0;

  // A whole-stage attempt collects quality before any output replaces its source.
  // Bound is .99*f*tau for RMS-derived proposals, or a common ABS bound when
  // Options selects absolute H proposals. Exact keeps FP32 bits in either case.
  virtual void configure_trial(double bound, bool exact, std::size_t expected_blocks) = 0;
  // Experimental codec keys use logical identities, never scheduling order.
  virtual void configure_dither_trial(std::uint64_t, std::uint64_t) {}
  virtual void set_encode_block_id(std::uint64_t) {}
  virtual std::vector<compression::BlockQuality> take_trial_quality() = 0;

  virtual const RunStats& stats() const = 0;
  virtual RunStats& stats() = 0;
};

// 链接期工厂(拒绝静态注册副作用):
//   COMPQSIM_BUILD_HIP=OFF —— stub 定义编入 compqsim(抛"backend not built");
//   COMPQSIM_BUILD_HIP=ON  —— 强符号定义唯一存在于 compqsim_hip,
//   漏链 compqsim_hip 即构建期 undefined reference。
// 创建时按计划最大工作集位宽分配并检查设备预算
// (来源 = min(device_memory_budget_mb, 当前空闲 − 保留余量),超限列明细)。
std::unique_ptr<ExecutionContext> create_execution_context(const Options& options,
                                                            const ExecutionPlan& plan);

// 查询用最小上下文工厂:工作集 = 单块(结果查询延迟创建,不借用已销毁
// Runtime 的资源)。链接期选择语义同上。
std::unique_ptr<ExecutionContext> create_query_context(const Options& options,
                                                        const StateLayout& layout);

// 可见设备数(HIP 构建来自 hipGetDeviceCount;stub 返回 0)。设备绑定
// 在进入执行/查询上下文前经 resolve_device_id 一次性解析。
int available_device_count();

// 设备稳定物理标识(节点内唯一性检查用):"pci:domain:bus:device"。
// HIP 构建 hipGetDeviceProperties 的 PCI 三元组;stub 抛错(无设备)。
// 无效设备号抛 std::invalid_argument。
std::string device_physical_id(int device_id);

}  // namespace compqsim
