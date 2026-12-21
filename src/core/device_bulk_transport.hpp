// DeviceBulkTransport: 跨 rank 块交换的唯一设备数据面中立接口
// (HIP-free / RCCL-free / MPI-free)。
//
// 契约(计划 C4/C9):
//   - 实现唯一存在于 backend/hip/comm/rccl_transport.hip(HIP+MPI 构建);
//     CPU-only 构建由 stub 提供工厂(调用即抛错),Loopback 由进程内实现。
//   - 双 arena(send/recv 各 C 字节,单方向容量保证 2C 同时容纳,见 C6);
//     单流:copy/submit/scatter/event 全部在同一条 HIP 流上串行。
//   - submit_wave 可返回 ncclInProgress(Submitting 状态):poll_submit()
//     轮询 ncclCommGetAsyncError 直到接受或真实异步错误(抛错带诊断)。
//   - poll() 语义(交换层):event_ready() 为真后 Host 落点即可见;
//     submit 未被接受时禁止排队 scatter(opaque 给交换层状态机驱动)。
//   - 查询原语(query_*)为同步阻塞实现(分块 tile + 流同步),
//     仅在结果查询上下文使用(memory 占用令牌与交换互斥)。
//   - abort_in_flight(): 作业级中止前尽力中止在途 RCCL 工作(noexcept)。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>

namespace compqsim {
namespace bulk {

// 一条波次内对单个 peer 的 arena 片段(字节偏移基于本 rank 的 send/recv arena)。
struct WaveIo {
  int peer = -1;
  std::uint64_t arena_offset = 0;
  std::uint64_t bytes = 0;
};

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
  std::uint64_t staging_capacity = 0;    // pinned staging 上限(≤8MiB)
  std::uint64_t tile_bytes = 0;          // 查询共同片长(≤min(8MiB, min_i C_i))
  std::uint64_t comm_bytes_estimate = 0; // comm 固定占用预留(预算口径,见 setup)
  // ncclUniqueId 原始字节(128 B;native 布局由 HIP 实现解释;零值 = 根 rank 现生成)。
  std::array<std::byte, 128> unique_id{};
  std::uint64_t init_timeout_ms = 120000;  // 非阻塞 init 发起后等待上限
  // staging 按需增长回调(设备增量, 宿主 pinned 增量);会话 setup 据此登记账本。
  std::function<void(std::uint64_t device_delta, std::uint64_t host_delta)> on_staging_grown;
  // 测试缝:令前 N 次 poll_submit 返回 false(模拟 GroupEnd InProgress 观察);
  // 生产配置恒 0。仅测试工厂注入使用。
  std::uint64_t submit_poll_delay_for_test = 0;
  // 测试缝:第 N 次提交后 poll_submit 抛注入异步错误(默认 UINT64_MAX=不注入)。
  std::uint64_t async_error_after_submits_for_test =
      std::numeric_limits<std::uint64_t>::max();
};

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

  // 单块 pinned staging 按需分配(无搬运不分配;上限为构造时的 staging_capacity):
  // 请求 granted = min(requested, capacity) 并确保缓冲就绪;返回 granted 字节。
  // 宿主预算由调用方在请求量上把关(见计划 C6)。
  virtual std::uint64_t ensure_staging(std::uint64_t requested_bytes) = 0;
  virtual std::uint64_t staging_in_use() const = 0;  // 当前 pinned 占用(宿主口径)
  // 动态上限(总量口径):后续 ensure 只授予 min(req, 上限, 构造上限)。
  // 交换/查询入口按当时的 Host 余量设置(计划 C6/I12)。
  virtual void set_staging_limit(std::uint64_t total_bytes) = 0;

  // 异步拷贝(排队到传输流;host 侧源/目的缓冲须存活到 event_ready)。
  virtual void copy_h2d(void* dst_device, const void* src_host, std::uint64_t bytes) = 0;
  virtual void copy_d2h(void* dst_host, const void* src_device, std::uint64_t bytes) = 0;
  virtual void copy_d2d(void* dst_device, const void* src_device, std::uint64_t bytes) = 0;

  // 提交一波 RCCL P2P(group 内全部 send/recv);返回时可能仍在
  // Submitting(submit_in_progress()==true),须 poll_submit() 到接受。
  virtual void submit_wave(const WaveIo* sends, std::size_t send_count,
                           const WaveIo* recvs, std::size_t recv_count) = 0;
  // 有界推进提交:已接受返回 true;仍在提交返回 false;异步错误抛 std::runtime_error。
  virtual bool poll_submit() = 0;
  virtual bool submit_in_progress() const = 0;

  // 在当前流位置记录完成事件;event_ready() 无阻塞查询。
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

// 链接期工厂:HIP+MPI 时强符号在 compqsim_hip(rccl_transport.hip);
// 无 HIP 时 stub 抛错(同 create_device_allocator 模式)。
std::unique_ptr<DeviceBulkTransport> create_device_bulk_transport(
    const BulkTransportConfig& config);

// 生成 RCCL 唯一 ID(仅 root rank 调用,结果经会话广播;HIP 实现在
// backend/hip/comm,无 HIP 时 stub 抛错)。
std::array<std::byte, 128> generate_rccl_unique_id();

}  // namespace bulk
}  // namespace compqsim
