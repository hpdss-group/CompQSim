// ExecutionContext:设备执行上下文的 HIP-free 契约(实现在 src/backend/hip,
// HIP=OFF 时由 compqsim 内 stub 提供)。单槽位阶段的唯一资源所有者:
// 设备置位、单 Stream、工作集缓冲、每块编码 IO 缓冲(按启用 Codec 需求;
// Raw 恒等编解码零额外设备缓冲)、有界 pinned staging。
//
// 三段完成条件(资源生命周期契约,v1 在边界同步,不实现状态机):
//   输入完成 = 本组全部旧载荷上传完毕(旧 Host 输入缓冲可释放);
//   长度完成 = 本组全部新编码长度可读(Host 可按实际长度安排输出);
//   载荷完成 = 本组全部新载荷回传完毕(可提交新块,设备输出缓冲可复用)。
//
// 统一执行流程(编解码接口统一,具体设备操作不同;Raw = 恒等实现):
//   Host 编码载荷 → H2D → 设备解码到 WorkingSet → 门执行 → 设备编码
//   → 取得编码长度 → D2H 编码载荷 → 校验 → 提交。
#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <memory>

#include "backend/executor.hpp"
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"
#include "compression/block_format.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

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
  // 设备解码:槽位 rank 的载荷 → 工作集(Raw:no-op)。
  virtual void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) = 0;
  // 按原序提交整段门到工作集(先完成整段参数校验再提交任何 kernel)。
  virtual void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                              std::uint32_t ws_qubits) = 0;
  // 整工作集一致标量乘(组间相对相位用;D4 条件模板使用)。
  virtual void scale_working_set(std::complex<double> factor) = 0;
  // 设备编码:工作集槽位 rank → 编码输出,产出块元数据与实际长度。
  // Raw:恒等(载荷即工作集字节);hipSZ:守护+压缩,越支持域或大于
  // raw 字节时落 Raw 回退并如实写回 meta(D3)。
  virtual void encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                            const compression::CodecParams& requested,
                            compression::BlockMeta& out_meta,
                            std::uint64_t& out_len) = 0;
  // 下载槽位 rank 的编码载荷(cap ≥ 该块编码容量上界)。必须紧跟同
  // rank 的 encode_block 调用:下载源(工作集槽位 = raw 回退/恒等;
  // 设备编码缓冲 = hipSZ)与实际长度由该次 encode 的产物决定。
  virtual void download_block(std::uint64_t rank, std::uint32_t block_qubits,
                              std::byte* payload, std::uint64_t cap) = 0;
  // 从工作集起始处读取字节(查询侧单块解码用)。
  virtual void read_workspace(std::byte* out, std::uint64_t bytes) = 0;
  // 等待全部已提交设备操作完成(载荷完成边界)。
  virtual void synchronize() = 0;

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
// (ADR 0008 §3)在进入执行/查询上下文前经 resolve_device_id 一次性解析。
int available_device_count();

// 设备稳定物理标识(节点内唯一性检查用):"pci:domain:bus:device"。
// HIP 构建 hipGetDeviceProperties 的 PCI 三元组;stub 抛错(无设备)。
// 无效设备号抛 std::invalid_argument。
std::string device_physical_id(int device_id);

}  // namespace compqsim
