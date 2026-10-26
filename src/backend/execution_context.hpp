// ExecutionContext:S3 执行器的设备执行资源契约(HIP-free;实现见
// src/backend/hip,HIP=OFF 时由 compqsim 内 stub 提供报错)。
//
// 资源拓扑(生产固定配置,每进程/每设备):
//   · 1 条工作集流 ws(qD=1):H2D/D2D 输入搬运、解码、门/缩放、readback,
//     全部按提交序在设备时间线上有序;
//   · lane_count() 条编码通道流(执行上下文 = 2,qE=2;查询上下文 = 0):
//     每通道独占 codec 实例(守护扫描 + 压缩 scratch)、编码 IO 缓冲与
//     守护状态;每通道同时至多一项编码任务;
//   · 稠密工作集 1 份 + 解码 IO 1 份(解码 codec 自身的 scratch/扫描资源
//     一并计入账本)+ 有界 pinned staging(上传 2 槽 + 下载票据槽)。
//   持久块存储不在本类型 —— MemoryManager 管理编码载荷的本地存储。
//
// 完成票据(三种完成事实,两段式语义):
//   引擎创建/销毁票据,上下文只提供记录与查询:
//     · 记录(ticket_record_on_ws / ticket_record_on_lane):在对应流上
//       记录"本记录之前的全部已提交读取义务"。已记录的范围票据允许
//       后继在 ws 流建立依赖(ws_wait_ticket);已完成(ticket_done)
//       才代表读取确实结束(Host 落点票据以 poll_persists 推进的最终
//       拷贝为完成点 —— DMA 完成 ≠ 数据已拷出)。
//     · 销毁(ticket_destroy):引擎声明最后一个引用者退出。事件回池
//       双条件 = 事件完成 且 引用者退出,同时满足。
//   票据绑定创建时的代身份,记录后稳定;等待的票据必须已记录(HIP 对
//   未记录事件的等待是 no-op,契约构建断言拒绝)。
//
// 输入侧四类资源身份(上传完成点各自表达,不得混用同一事件):
//   原始 Host 载荷 = memcpy 进 pinned 完成(try_upload_block 返回 true
//   即完成,原始租约可释放);pinned 上传槽 = H2D 完成(上下文内部管理,
//   无空闲槽时 try_upload_block 返回 false —— 未消费输入源,引擎稍后
//   重试同一源);Device 输入载荷 = D2D 来源读取完成(引擎在提交后于
//   ws 流记录票据,完成后再归还设备槽);Zero 输入 = 无来源载荷读取。
//
// 接口分层:异步操作(引擎推进循环消费)+ 同步薄封装(初始化/查询/收尾
// 等安全点;同一套异步操作推进至完成,无第二套算法)。drain() 是安全点
// 排水(等待全部流完成并落定全部下载),用于初始化、查询与正常收尾;
// 异常路径遵循作业中止协议,不承诺 drain 解决已失管依赖。
#pragma once

#include <cstddef>
#include <cstdint>
#include <complex>
#include <memory>

#include "backend/executor.hpp"
#include "compqsim/options.hpp"
#include "compqsim/result.hpp"
#include "codec/block_format.hpp"
#include "planner/execution_plan.hpp"

namespace compqsim {

// 完成票据:不透明身份(0 = 空)。生命周期 = 引擎 create →(记录)→
// done 查询/被等待 → destroy。不参与跨上下文传递。
struct Ticket {
  std::uint64_t opaque = 0;
  bool valid() const noexcept { return opaque != 0; }
};

// 显式编码结果:persist 系列的唯一输入。载荷来源(设备侧)由 lane 与
// from_encoded_io 唯一确定,存活至 persist 的最后一次读取提交;同一通道
// 至多一个未消费结果(persist 消费后来源方可复用 —— 接口约束)。
//
// 二类终态:零证书结果(is_zero、length == 0)产出即终态,无 persist
// 义务、不分配、对 persist 系列按陈旧结果拒绝;普通结果必须 persist
// 恰一次(Host/Device/同步任一落点)。
struct EncodedResult {
  codec::BlockMeta meta;   // 实际元数据(最终 codec 与 payload_len)
  std::uint64_t length = 0;      // 实际编码长度(== meta.payload_len)
  std::uint64_t token = 0;       // 通道作用域消费身份(防陈旧结果 persist)
  int lane = -1;                 // 产出通道(persist 的所有权归属)
  std::uint64_t ws_rank = 0;     // 载荷来源:工作集槽位(Raw/回退)
  bool from_encoded_io = false;  // 载荷来源:该通道的编码缓冲(hipSZ 成功)
};

class ExecutionContext {
 public:
  virtual ~ExecutionContext() = default;

  // ---- 资源自述 ----
  // 工作集振幅数 = 2^max(b + |inner|)(至少容纳一个块,供初始化/查询)。
  virtual std::uint64_t workspace_amplitudes() const = 0;
  // 工作集设备句柄(不透明非空,仅用于指针非空类校验)。
  virtual const void* workspace_handle() const = 0;
  // 编码通道数(执行上下文 = 2;查询上下文 = 0,编码类接口不可用)。
  virtual int lane_count() const = 0;
  // 上传槽容量(try_upload_block 可提交的最大编码长度)。
  virtual std::uint64_t upload_slot_bytes() const = 0;

  // ---- 票据(机械层:创建/记录/查询/销毁/等待)----
  virtual Ticket ticket_create() = 0;
  virtual void ticket_record_on_ws(Ticket t) = 0;
  virtual void ticket_record_on_lane(int lane, Ticket t) = 0;
  virtual bool ticket_recorded(Ticket t) const = 0;
  // 完成查询(不推进内部状态;Host 落点票据由 poll_persists 推进落定)。
  virtual bool ticket_done(Ticket t) = 0;
  // 引擎声明最后一个引用者退出(事件回池双条件之一)。
  virtual void ticket_destroy(Ticket t) = 0;
  // ws 流等待已记录票据(后继向对应范围提交写入的依赖建立点)。
  virtual void ws_wait_ticket(Ticket t) = 0;
  // 编码通道等待已记录票据(如守护前等待 gates_done)。
  virtual void lane_wait_ticket(int lane, Ticket t) = 0;

  // ---- ws 流(qD=1;提交序即设备序)----
  // 上传一个块的编码载荷到槽位 rank(Raw:直达槽位,恒等解码)。成功 =
  // 源已拷入 pinned(原始 Host 租约可释放)+ H2D 已提交;无空闲上传槽
  // 返回 false(未消费源,同一源可重试)。
  virtual bool try_upload_block(std::uint64_t rank, const codec::BlockMeta& meta,
                                const std::byte* payload, std::uint64_t len) = 0;
  // 设备驻留载荷的上传(D2D,提交即返回)。来源读取完成票据由引擎随后
  // 在 ws 流记录(ticket_create + ticket_record_on_ws)。
  virtual void upload_block_device(std::uint64_t rank, const codec::BlockMeta& meta,
                                   const void* device_payload, std::uint64_t len) = 0;
  // 设备解码:槽位 rank 的载荷 → 工作集(Raw:no-op)。
  virtual void decode_block(std::uint64_t rank, const codec::BlockMeta& meta) = 0;
  // 零证书输入的物化:槽位 rank 区域清为全 +0.0(与解码零编码载荷逐位
  // 一致)。与其它写一样受范围票据约束(等待由引擎先建立)。
  virtual void zero_workspace_slot(std::uint64_t rank, std::uint32_t block_qubits) = 0;
  // 按原序提交整段门到工作集(先完成整段参数校验再提交任何 kernel)。
  virtual void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                              std::uint32_t ws_qubits) = 0;
  // 有效工作集范围(振幅数;Stage 边界调用)。缩放/扫描只作用于有效范围。
  virtual void set_valid_range(std::uint64_t amplitudes) = 0;
  // 有效范围内的一致标量乘(组间相对相位)。
  virtual void scale_working_set(std::complex<double> factor) = 0;

  // ---- 编码通道(守护 → 决策 → 压缩 → persist;每通道至多一项任务)----
  // 通道编码任务:提交守护扫描(Raw 恒等路径无设备操作,poll 即就绪);
  // 守护/长度/Raw 决策状态整体驻留通道内 —— rel 解析、量化安全、零证书、
  // 膨胀回退在推进中完成,poll 就绪即产出显式结果(persist 由引擎另行
  // 提交)。任务提交前,所在通道必须已等待本组 gates_done(lane_wait_ticket);
  // 同一通道至多一个在途任务。
  virtual void lane_begin_encode(int lane, std::uint64_t rank,
                                 std::uint32_t block_qubits,
                                 const codec::CodecParams& requested) = 0;
  // 推进:守护/压缩未就绪返回 false(不阻塞);就绪返回 true 并填 out
  //(零证书结果 is_zero、length == 0,无 persist 义务)。非有限振幅抛出。
  virtual bool lane_poll_encode(int lane, EncodedResult& out) = 0;
  // persist 提交(消费 result 的通道作用域 token,恰一次):
  //   Host 落点:D2H 到 pinned 下载槽,最终 pinned→dst 拷贝由 poll_persists
  //   推进;返回的 ready 票据以最终拷贝为完成点;
  //   Device 落点:D2D 直达,ready 票据以写入完成为准。
  // 两者都在读取义务提交后于同通道记录范围票据(*range_out 非空即记录)
  // —— 后继等待该票据即在设备时间线上严格晚于来源读取完成。
  // dst/cap 有效性由调用方保持至 ready 完成。
  virtual Ticket lane_persist_host(int lane, const EncodedResult& result,
                                   std::byte* host_dst, std::uint64_t cap,
                                   Ticket* range_out) = 0;
  virtual Ticket lane_persist_device(int lane, const EncodedResult& result,
                                     void* device_dst, std::uint64_t cap,
                                     Ticket* range_out) = 0;
  // 推进全部未落定的异步 persist(事件查询;完成即最终拷贝并释放下载
  // 槽)。返回 false = 全部落定。
  virtual bool poll_persists() = 0;

  // ---- 同步薄封装(初始化/查询等安全点;同一套异步操作推进至完成)----
  // 阻塞上传(等待上传槽空闲后提交;源拷入 pinned 即返回)。
  virtual void upload_block(std::uint64_t rank, const codec::BlockMeta& meta,
                            const std::byte* payload, std::uint64_t len) = 0;
  // 同步编码(通道 0;内部先建立 ws → 通道依赖再推进守护/压缩至就绪)。
  virtual EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                                     const codec::CodecParams& requested) = 0;
  // persist 的同步形式(result.lane 通道;Host:返回即字节就绪)。
  virtual void persist(const EncodedResult& result, std::byte* dst,
                       std::uint64_t cap) = 0;
  virtual void persist_to_device(const EncodedResult& result, void* device_dst,
                                 std::uint64_t cap) = 0;
  // 从工作集起始处读取字节(查询侧单块解码用)。
  virtual void read_workspace(std::byte* out, std::uint64_t bytes) = 0;
  // 安全点排水:等待全部流完成、落定全部下载、回收可回收事件。用于初始
  // 化、查询与正常收尾;不表达任何组级完成语义。
  virtual void drain() = 0;

  virtual const RunStats& stats() const = 0;
  virtual RunStats& stats() = 0;

  // 契约观察点:存活票据数(安全点应为 0 —— 引擎已全部销毁)。
  virtual std::size_t live_ticket_count() const = 0;
};

// 链接期工厂(拒绝静态注册副作用):
//   COMPQSIM_BUILD_HIP=OFF —— stub 定义编入 compqsim(抛"backend not built");
//   COMPQSIM_BUILD_HIP=ON  —— 强符号定义唯一存在于 compqsim_hip,
//   漏链 compqsim_hip 即构建期 undefined reference。
// 创建时按计划最大工作集位宽分配并检查设备预算(需求 = 工作集 + 解码
// IO + 每通道 IO + 全部 codec scratch;来源 = min(device_memory_budget_mb,
// 当前空闲 − 保留余量),超限列明细)。
std::unique_ptr<ExecutionContext> create_execution_context(const Options& options,
                                                            const ExecutionPlan& plan);

// 查询用最小上下文工厂:工作集 = 单块、0 编码通道(结果查询延迟创建,
// 不借用已销毁 Runtime 的资源)。链接期选择语义同上。
std::unique_ptr<ExecutionContext> create_query_context(const Options& options,
                                                        const StateLayout& layout);

// 可见设备数(HIP 构建来自 hipGetDeviceCount;stub 返回 0)。设备绑定
// 在进入执行/查询上下文前经 resolve_device_id 一次性解析。
int available_device_count();

// 设备稳定物理标识(节点内唯一性检查用):"pci:domain:bus:device"。
std::string device_physical_id(int device_id);

}  // namespace compqsim
