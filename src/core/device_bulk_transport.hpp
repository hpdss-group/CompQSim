// DeviceBulkTransport: 跨 rank 块交换的唯一设备数据面中立接口
// (HIP-free / RCCL-free / MPI-free)。
//
// 契约:
//   - 实现唯一存在于 backend/hip/comm/rccl_transport.hip(HIP+MPI 构建);
//     CPU-only 构建由 stub 提供工厂(调用即抛错)。
//   - 双 arena(send/recv 各 C 字节,单方向容量保证 2C 同时容纳);
//     单流:copy/submit/scatter/event 全部在同一条 HIP 流上串行。
//   - pinned staging 所有权:单块缓冲由 prepare_staging 按当次 Host 预算
//     原子复用/扩容/收缩;copy_h2d bump 填充并返回实际接受字节(写满回绕
//     只记录复用事件并返回部分接受,后续以非阻塞事件查询续传),copy_d2h
//     仅入队(打包/切片由 transport 内部队列在 record_event/event_ready
//     时发射),在途 D2H 未排干前禁止变更 staging,H2D 不得覆写在途 D2H。
//   - release_staging 要求无独占租约;prepare_staging 允许当前操作持有租约,
//     但二者都要求无在途 D2H。物理释放只有一个实现(free_staging_storage)。
//   - submit_wave 可返回 ncclInProgress(Submitting 状态):poll_submit()
//     轮询 ncclCommGetAsyncError 直到接受或真实异步错误(抛错带诊断)。
//   - 查询原语(query_*)为同步阻塞实现(分块 tile + 流同步),
//     仅在结果查询上下文使用(与交换互斥,走 ExclusiveTransportLease)。
//   - abort_in_flight(): 作业级中止前尽力中止在途 RCCL 工作(noexcept)。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <utility>

#include "core/packet_copies.hpp"

namespace compqsim {
namespace bulk {

// 一条波次内对单个 peer 的 arena 片段(字节偏移基于本 rank 的 send/recv arena)。
struct WaveIo {
  int peer = -1;
  std::uint64_t arena_offset = 0;
  std::uint64_t bytes = 0;
};

// pinned staging 物理申请明确 OOM(hipHostMalloc 失败):可恢复的容量错误,
// 由上层经既有协商协议一致拒绝。账本回调失败、其他 HIP 错误、状态不变量
// 破坏不是此类型,必须按致命错误处理,禁止统一 catch 后降级为容量失败。
class StagingUnavailable final : public std::exception {
 public:
  const char* what() const noexcept override {
    return "compqsim: rccl staging: pinned staging unavailable";
  }
};

// 两种预算口径的共享纯计算:
// - staging_growth:窗口准入的增量需求(现存容量已计入 occupied 时只收超出部分);
// - staging_limit:transport 可替换目标总容量(free-before-alloc,现存容量
//   先退出基数再授予目标容量)。预算 0(不限)由调用方以 max 表示,不进入此处。
constexpr std::uint64_t staging_growth(std::uint64_t need,
                                       std::uint64_t current) noexcept {
  return need > current ? need - current : 0;
}

constexpr std::uint64_t staging_limit(std::uint64_t budget, std::uint64_t occupied,
                                      std::uint64_t current,
                                      std::uint64_t pending) noexcept {
  const std::uint64_t base = occupied > current ? occupied - current : 0;
  if (base >= budget) return 0;
  const std::uint64_t room = budget - base;
  return pending < room ? room - pending : 0;
}

// Outcome of prepare_staging_with_reclaim (below). kUnavailable is a
// recoverable capacity refusal (the caller maps it onto its own collective
// protocol: UniformConfigError for result queries, a prepare-error vote
// for exchanges); kInvariantViolated means staging_in_use exceeds the
// host ledger, which is a fatal accounting bug, never a capacity refusal.
enum class StagingPrepResult { kOk, kUnavailable, kInvariantViolated };

// prepare_staging_with_reclaim is defined after DeviceBulkTransport below.

struct TransportCounters {
  std::uint64_t waves = 0;        // 已提交 RCCL 波次数
  std::uint64_t bytes_sent = 0;   // RCCL 发送字节累计
  std::uint64_t bytes_received = 0;
};

struct BulkTransportConfig {
  int rank = 0;
  int size = 1;
  int device_id = -1;                    // 已解析的本地设备编号
  std::uint64_t arena_capacity = 0;      // C(单方向,字节;16B 对齐)
  std::uint64_t staging_capacity = 0;    // pinned staging 静态上限(≤8MiB)
  std::uint64_t tile_bytes = 0;          // 查询共同片长(≤min(8MiB, min_i C_i))
  // ncclUniqueId 原始字节(128 B;native 布局由 HIP 实现解释;零值 = 根 rank 现生成)。
  std::array<std::byte, 128> unique_id{};
  std::uint64_t init_timeout_ms = 120000;  // 非阻塞 init/集体等待上限
  // staging 容量变化回调:报告变化后的新总量(0 = 已释放)。prepare 阶段
  // 先同步并释放旧 tile 再分配新 tile(无新旧并存峰值),随后按总量登记账本。
  std::function<void(std::uint64_t host_total)> on_staging_changed;
};

using DeviceCopyBatch = PacketCopies<32>;

class DeviceBulkTransport {
 public:
  virtual ~DeviceBulkTransport() = default;

  virtual int rank() const = 0;
  virtual int size() const = 0;
  virtual int device_id() const = 0;
  virtual std::uint64_t arena_capacity() const = 0;
  virtual std::uint64_t tile_bytes() const = 0;
  // comm 固定占用实测(hipMemGetInfo 初始化前后差;预算登记口径)。
  virtual std::uint64_t comm_footprint_bytes() const = 0;

  virtual void* send_arena() = 0;
  virtual void* recv_arena() = 0;

  // staging 生命周期(原子复用/扩容/收缩;无在途 D2H 时调用):
  // effective = min(构造上限, max_total_bytes);want = min(requested, effective);
  // 容量已满足时直接复用;否则同步流后释放旧缓冲并按 want 重新分配
  // (want==0 时仅释放)。返回实际可用容量。账本经 on_staging_changed 回报。
  virtual std::uint64_t prepare_staging(std::uint64_t requested_bytes,
                                        std::uint64_t max_total_bytes) = 0;
  // 无在途搬运且未持独占租约时释放 pinned 缓冲并回调账本清零;否则抛错。
  virtual void release_staging() = 0;
  virtual std::uint64_t staging_in_use() const = 0;  // 当前 pinned 占用(宿主口径)

  // 异步拷贝(排队到传输流;host 侧缓冲须存活到 event_ready/stream_synchronize)。
  // 返回本次实际接受的字节数:全部接受时 == bytes;部分接受时只搬运了返回
  // 的前缀;非空请求返回 0 仅当存在可由上层轮询推进的真实在途复用事件。
  [[nodiscard]] virtual std::uint64_t copy_h2d(void* dst_device, const void* src_host,
                                                std::uint64_t bytes) = 0;
  // 仅入队到内部 D2H 队列(O(1));实际 tile 打包/切片在 record_event /
  // event_ready / stream_synchronize 时发射,完成事件后回填 Host 落点。
  virtual void copy_d2h(void* dst_host, const void* src_device, std::uint64_t bytes) = 0;
  virtual void copy_d2d(void* dst_device, const void* src_device, std::uint64_t bytes) = 0;
  // Like copy_d2d, enqueue on the transport stream before returning. Only
  // the pointed-to storage, not the descriptors, must outlive the event.
  virtual void copy_d2d_batch(const DeviceCopyBatch& batch, std::size_t count) = 0;

  // 提交一波 RCCL P2P(group 内全部 send/recv);返回时可能仍在
  // Submitting(submit_in_progress()==true),须 poll_submit() 到接受。
  virtual void submit_wave(const WaveIo* sends, std::size_t send_count,
                           const WaveIo* recvs, std::size_t recv_count) = 0;
  // 有界推进提交:已接受返回 true;仍在提交返回 false;异步错误抛 std::runtime_error。
  virtual bool poll_submit() = 0;
  virtual bool submit_in_progress() const = 0;
  // 持续异步错误检查(提交接受后亦须在事件等待期间调用):
  // 无错误(或仍在初始化中)正常返回,真实异步错误抛 std::runtime_error。
  virtual void check_async_error() = 0;

  // 独占操作租约:同一 transport 同一时刻至多一个持有者(交换或查询),
  // 第二取得者抛 std::invalid_argument。用 ExclusiveTransportLease RAII。
  virtual void acquire_exclusive() = 0;
  virtual void release_exclusive() = 0;
  virtual bool exclusive_held() const = 0;

  // 在当前流位置记录完成事件;record_event 若有排队 D2H 先发射首个 tile;
  // event_ready() 无阻塞查询:排干已发 tile 并(必要时)发射下一 tile 后
  // 才查询波次事件。stream_synchronize() 排干全部 D2H 后同步流。
  virtual void record_event() = 0;
  virtual bool event_ready() = 0;
  virtual void stream_synchronize() = 0;

  // ---- 查询原语(同步;按 tile_bytes 分块经 arena 首片)----
  // 广播:root 的 host_buf 为源,其余为目的(长度全体一致,调用方保证)。
  virtual void query_broadcast(int root, void* host_buf, std::uint64_t bytes) = 0;
  // 就地 ncclUint64/ncclMax 全归约(n 个 u64;每位恰一持有者、其余补零语义)。
  virtual void query_allreduce_max_u64(std::uint64_t* host_values, std::size_t count) = 0;

  virtual TransportCounters counters() const = 0;
  // 中止在途工作(作业级 abort 前调用;尽力而为,不抛)。
  virtual void abort_in_flight() noexcept = 0;
};

// Single staging-preparation sequence shared by exchange and query paths:
// compute the budget limit, reclaim the idle host pool once if that makes
// the difference, recompute, then prepare (also shrinking an oversized
// idle staging when want==0). `occupied`/`reclaim_idle_pool` abstract the
// two ledger sources (MemoryManager directly, or via PayloadTransferPort);
// `require_registered` asserts in_use is part of `occupied`.
inline StagingPrepResult prepare_staging_with_reclaim(
    DeviceBulkTransport& transport, std::uint64_t want, std::uint64_t budget_bytes,
    const std::function<std::uint64_t()>& occupied,
    const std::function<std::uint64_t()>& reclaim_idle_pool, bool require_registered) {
  const std::uint64_t in_use = transport.staging_in_use();
  std::uint64_t max_total = std::numeric_limits<std::uint64_t>::max();
  if (budget_bytes != 0) {
    std::uint64_t occ = occupied();
    if (require_registered && in_use > occ) return StagingPrepResult::kInvariantViolated;
    max_total = staging_limit(budget_bytes, occ, in_use, 0);
    if (want > 0 && max_total < want && reclaim_idle_pool() > 0) {
      occ = occupied();
      if (require_registered && in_use > occ) return StagingPrepResult::kInvariantViolated;
      max_total = staging_limit(budget_bytes, occ, in_use, 0);
    }
  }
  if (want == 0 && (budget_bytes == 0 || in_use <= max_total)) return StagingPrepResult::kOk;
  std::uint64_t granted = 0;
  try {
    granted = transport.prepare_staging(want, max_total);
  } catch (const StagingUnavailable&) {
    granted = 0;
  }
  return (want > 0 && granted == 0) ? StagingPrepResult::kUnavailable : StagingPrepResult::kOk;
}

// 唯一 RAII 独占租约(替代旧两套平行实现)。
class ExclusiveTransportLease {
 public:
  explicit ExclusiveTransportLease(DeviceBulkTransport& transport)
      : transport_(&transport) {
    transport_->acquire_exclusive();
  }
  ~ExclusiveTransportLease() { reset(); }
  ExclusiveTransportLease(const ExclusiveTransportLease&) = delete;
  ExclusiveTransportLease& operator=(const ExclusiveTransportLease&) = delete;
  ExclusiveTransportLease(ExclusiveTransportLease&& other) noexcept
      : transport_(std::exchange(other.transport_, nullptr)) {}
  ExclusiveTransportLease& operator=(ExclusiveTransportLease&& other) noexcept {
    if (this != &other) {
      reset();
      transport_ = std::exchange(other.transport_, nullptr);
    }
    return *this;
  }
  void reset() noexcept {
    if (transport_ != nullptr) transport_->release_exclusive();
    transport_ = nullptr;
  }
  DeviceBulkTransport* get() const noexcept { return transport_; }

 private:
  DeviceBulkTransport* transport_ = nullptr;
};

// 链接期工厂:HIP+MPI 时强符号在 compqsim_hip(rccl_transport.hip);
// 无 HIP 时 stub 抛错(同 create_device_allocator 模式)。
std::unique_ptr<DeviceBulkTransport> create_device_bulk_transport(
    const BulkTransportConfig& config);

// 生成 RCCL 唯一 ID(仅 root rank 调用,结果经会话广播;HIP 实现在
// backend/hip/comm,无 HIP 时 stub 抛错)。
std::array<std::byte, 128> generate_rccl_unique_id();

}  // namespace bulk
}  // namespace compqsim
