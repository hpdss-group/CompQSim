// RcclTransport: RCCL 唯一数据面的 HIP 实现(计划 Step 2)。
// 双 arena(各 C 字节,hipMalloc)+ 单流 + 单 pinned staging(按需,≤上限)+
// 非阻塞 comm 初始化(blocking=0,InProgress 轮询 GetAsyncError)+
// 波次 Group 提交(可回 InProgress 经 poll_submit 接受)+ 事件完成轮询。
// 查询原语经 arena 首个 tile 分块同步执行(根侧免 D2H)。
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <string>
#include <thread>

#include "backend/hip/hip_error.hpp"
#include "core/device_bulk_transport.hpp"

namespace compqsim {
namespace bulk {
namespace {

[[noreturn]] void rccl_fail(const char* what, ncclResult_t rc, int rank) {
  throw std::runtime_error(std::string("compqsim: rccl: rank ") + std::to_string(rank) +
                           " " + what + " failed: " + ncclGetErrorString(rc) + " (" +
                           std::to_string(static_cast<int>(rc)) + ")");
}

void rccl_check(ncclResult_t rc, const char* what, int rank) {
  if (rc != ncclSuccess) rccl_fail(what, rc, rank);
}

class RcclTransport final : public DeviceBulkTransport {
 public:
  explicit RcclTransport(const BulkTransportConfig& cfg) : cfg_(cfg) {
    if (cfg_.device_id < 0) {
      throw std::runtime_error("compqsim: rccl transport requires a resolved device");
    }
    if (cfg_.arena_capacity == 0) {
      throw std::runtime_error("compqsim: rccl transport requires arena capacity > 0");
    }
    hip_check(hipSetDevice(cfg_.device_id), "hipSetDevice");
    std::size_t free_before = 0, total = 0;
    hip_check(hipMemGetInfo(&free_before, &total), "hipMemGetInfo(before)");
    // 非阻塞初始化:发起后轮询异步错误(带外层超时)。comm 取得后整体 RAII:
    // 任一步失败都 abort comm 并释放已分配资源,不留半套状态。
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.blocking = 0;
    ncclUniqueId uid;
    std::memcpy(&uid, cfg_.unique_id.data(), sizeof(uid));
    ncclResult_t rc = ncclCommInitRankConfig(&comm_, cfg_.size, uid, cfg_.rank, &config);
    if (rc != ncclSuccess && rc != ncclInProgress) {
      rccl_fail("ncclCommInitRankConfig", rc, cfg_.rank);
    }
    try {
      wait_init_complete();
      std::size_t free_after = 0;
      hip_check(hipMemGetInfo(&free_after, &total), "hipMemGetInfo(after)");
      comm_footprint_ = free_before > free_after ? free_before - free_after : 0;
      hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "hipStreamCreate");
      hip_check(hipEventCreateWithFlags(&event_, hipEventDisableTiming), "hipEventCreate");
      hip_check(hipEventCreateWithFlags(&staging_event_, hipEventDisableTiming),
                "hipEventCreate(staging)");
      hip_check(hipMalloc(&send_arena_, cfg_.arena_capacity), "hipMalloc(send arena)");
      hip_check(hipMalloc(&recv_arena_, cfg_.arena_capacity), "hipMalloc(recv arena)");
    } catch (...) {
      abort_in_flight();
      release_resources();
      throw;
    }
  }

  ~RcclTransport() override {
    // 尽力回收:在途提交先 abort;正常路径 Finalize + 有界轮询后 Destroy。
    if (comm_ != nullptr) {
      if (submitting_) {
        (void)ncclCommAbort(comm_);
      } else {
        (void)stream_synchronize_quiet();
        (void)ncclCommFinalize(comm_);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::seconds(10);
        for (;;) {
          ncclResult_t async = ncclInProgress;
          if (ncclCommGetAsyncError(comm_, &async) != ncclSuccess ||
              async != ncclInProgress ||
              std::chrono::steady_clock::now() > deadline) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        (void)ncclCommDestroy(comm_);
      }
      comm_ = nullptr;
    }
    release_resources();
  }

  RcclTransport(const RcclTransport&) = delete;
  RcclTransport& operator=(const RcclTransport&) = delete;

  int rank() const override { return cfg_.rank; }
  int size() const override { return cfg_.size; }
  int device_id() const override { return cfg_.device_id; }
  std::uint64_t arena_capacity() const override { return cfg_.arena_capacity; }
  std::uint64_t tile_bytes() const override {
    return std::min(cfg_.tile_bytes, cfg_.arena_capacity);
  }
  std::uint64_t comm_footprint_bytes() const override { return comm_footprint_; }
  void* send_arena() override { return send_arena_; }
  void* recv_arena() override { return recv_arena_; }

  void set_staging_limit(std::uint64_t total_bytes) override {
    staging_limit_ = std::min(total_bytes, cfg_.staging_capacity);
  }

  // 单块 pinned Host staging(唯一中转):扩容只在 prepare/查询入口发生
  // (投票前)。拷贝路径只使用已就绪容量,不得再次分配。
  std::uint64_t ensure_staging(std::uint64_t requested) override {
    const std::uint64_t want =
        std::min({requested, cfg_.staging_capacity, staging_limit_});
    if (want == 0) return 0;
    if (staging_host_ != nullptr && staging_capacity_ >= want) return want;
    if (cfg_.fail_staging_alloc_for_test) {
      throw std::runtime_error("compqsim: rccl staging: injected pinned allocation failure");
    }
    (void)stream_synchronize_quiet();
    // 先释放旧 tile 再分配新 tile:新旧并存峰值不计入 Host 预算;失败时
    // 账本与 transport 都回到 0 容量(后续投票据此一致拒绝)。
    if (staging_host_ != nullptr) {
      (void)hipFreeHost(staging_host_);
      staging_host_ = nullptr;
      staging_capacity_ = 0;
      tile_busy_ = false;
      d2h_pending_ = false;
      if (cfg_.on_staging_changed) cfg_.on_staging_changed(0);
    }
    void* new_host = nullptr;
    const hipError_t herr = hipHostMalloc(&new_host, static_cast<std::size_t>(want),
                                          hipHostMallocDefault);
    if (herr != hipSuccess) {
      throw std::runtime_error(std::string("compqsim: rccl staging hipHostMalloc failed: ") +
                               hipGetErrorString(herr));
    }
    staging_host_ = new_host;
    staging_capacity_ = want;
    tile_busy_ = false;
    d2h_pending_ = false;
    if (cfg_.on_staging_changed) cfg_.on_staging_changed(want);
    return want;
  }
  std::uint64_t staging_in_use() const override { return staging_capacity_; }

  // 复用 tile 的 CPU 侧安全点:先前入队的 tile 搬运必须完成;未回填的
  // D2H 暂存数据禁止被覆写(调用方须先 commit)。
  void wait_tile_reusable() {
    if (d2h_pending_) {
      throw std::runtime_error(
          "compqsim: rccl staging tile still holds uncommitted D2H data");
    }
    if (!tile_busy_) return;
    hip_check(hipEventSynchronize(staging_event_), "hipEventSynchronize(staging reuse)");
    tile_busy_ = false;
  }

  void copy_h2d(void* dst_device, const void* src_host, std::uint64_t bytes) override {
    const HostToDeviceCopy piece{dst_device, src_host, bytes};
    copy_h2d_batch(&piece, bytes == 0 ? 0 : 1);
  }

  // 按 tile 聚合:同一批内的多段写入 tile 的不同偏移后才复用;只有填满
  // tile(或跨调用)才等待完成事件,从而保持单块/单批异步流水。
  void copy_h2d_batch(const HostToDeviceCopy* copies, std::size_t count) override {
    if (count == 0) return;
    auto* pinned = static_cast<std::byte*>(staging_host_);
    if (pinned == nullptr || staging_capacity_ == 0) {
      throw std::runtime_error("compqsim: rccl copy_h2d: pinned staging unavailable (budget)");
    }
    wait_tile_reusable();
    const std::uint64_t cap = staging_capacity_;
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto& piece = copies[i];
      const auto* src = static_cast<const std::byte*>(piece.src_host);
      auto* dst = static_cast<std::byte*>(piece.dst_device);
      for (std::uint64_t done = 0; done < piece.bytes;) {
        if (off == cap) {
          hip_check(hipEventRecord(staging_event_, stream_), "hipEventRecord(H2D tile)");
          tile_busy_ = true;
          wait_tile_reusable();
          off = 0;
        }
        const std::uint64_t n = std::min(cap - off, piece.bytes - done);
        std::memcpy(pinned + off, src + done, static_cast<std::size_t>(n));
        hip_check(hipMemcpyAsync(dst + done, pinned + off, static_cast<std::size_t>(n),
                                 hipMemcpyHostToDevice, stream_),
                  "hipMemcpyAsync(H2D pinned)");
        off += n;
        done += n;
      }
    }
    hip_check(hipEventRecord(staging_event_, stream_), "hipEventRecord(H2D batch)");
    tile_busy_ = true;
  }

  void copy_d2h(void* dst_host, const void* src_device, std::uint64_t bytes) override {
    if (bytes == 0) return;
    if (d2h_pending_) {
      throw std::runtime_error(
          "compqsim: rccl copy_d2h: staging tile holds uncommitted D2H data");
    }
    auto* dst = static_cast<std::byte*>(dst_host);
    const auto* src = static_cast<const std::byte*>(src_device);
    auto* pinned = static_cast<std::byte*>(staging_host_);
    const std::uint64_t cap = staging_capacity_;
    if (pinned == nullptr || cap == 0) {
      throw std::runtime_error("compqsim: rccl copy_d2h: pinned staging unavailable (budget)");
    }
    for (std::uint64_t off = 0; off < bytes; off += cap) {
      const std::uint64_t chunk = std::min(cap, bytes - off);
      // D2H 写入 tile 与先前 H2D 读同流有序,先写后读不会越过旧读。
      hip_check(hipMemcpyAsync(pinned, src + off, static_cast<std::size_t>(chunk),
                               hipMemcpyDeviceToHost, stream_),
                "hipMemcpyAsync(D2H pinned)");
      hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize(staging read)");
      tile_busy_ = false;
      std::memcpy(dst + off, pinned, static_cast<std::size_t>(chunk));
    }
  }

  void copy_d2d(void* dst_device, const void* src_device, std::uint64_t bytes) override {
    if (bytes == 0) return;
    hip_check(hipMemcpyAsync(dst_device, src_device, static_cast<std::size_t>(bytes),
                             hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D)");
  }

  void stage_d2h_batch(const DeviceToHostCopy* copies, std::size_t count) override {
    if (count == 0) return;
    // 仅拒绝真正的暂存覆盖:先前的 H2D tile 读与本次 D2H 写同流有序,
    // 不会越过;若上一次 D2H 尚未回填,则不允许覆盖。
    if (d2h_pending_) {
      throw std::runtime_error("compqsim: rccl stage_d2h_batch: staging tile in use");
    }
    auto* pinned = static_cast<std::byte*>(staging_host_);
    if (pinned == nullptr || staging_capacity_ == 0) {
      throw std::runtime_error("compqsim: rccl stage_d2h_batch: staging unavailable");
    }
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto& piece = copies[i];
      if (piece.bytes > staging_capacity_ - off) {
        throw std::runtime_error("compqsim: rccl stage_d2h_batch overflows the staging tile");
      }
      hip_check(hipMemcpyAsync(pinned + off, piece.src_device,
                               static_cast<std::size_t>(piece.bytes),
                               hipMemcpyDeviceToHost, stream_),
                "hipMemcpyAsync(D2H staged)");
      off += piece.bytes;
    }
    hip_check(hipEventRecord(staging_event_, stream_), "hipEventRecord(D2H staging)");
    tile_busy_ = true;
    d2h_pending_ = true;
  }

  bool staging_event_ready() override {
    if (!tile_busy_) return true;
    const hipError_t err = hipEventQuery(staging_event_);
    if (err == hipSuccess) {
      tile_busy_ = false;
      return true;
    }
    if (err == hipErrorNotReady) return false;
    hip_check(err, "hipEventQuery(staging)");
    return true;  // unreachable
  }

  void commit_d2h_batch(const DeviceToHostCopy* copies, std::size_t count) override {
    if (count == 0) return;
    if (!d2h_pending_ || tile_busy_) {
      throw std::runtime_error(
          "compqsim: rccl commit_d2h_batch before staging completion");
    }
    auto* pinned = static_cast<std::byte*>(staging_host_);
    std::uint64_t off = 0;
    for (std::size_t i = 0; i < count; ++i) {
      const auto& piece = copies[i];
      if (piece.bytes > staging_capacity_ - off) {
        throw std::runtime_error("compqsim: rccl commit_d2h_batch overflows the staging tile");
      }
      std::memcpy(piece.dst_host, pinned + off, static_cast<std::size_t>(piece.bytes));
      off += piece.bytes;
    }
    d2h_pending_ = false;
  }

  void submit_wave(const WaveIo* sends, std::size_t send_count,
                   const WaveIo* recvs, std::size_t recv_count) override {
    // comm 绑定创建时设备;调用方(执行上下文)可能已切换当前设备
    // (多上下文/析构交替时),提交前显式钉回(廉价且幂等)。
    hip_check(hipSetDevice(cfg_.device_id), "hipSetDevice(submit_wave)");
    if (submitting_) {
      throw std::runtime_error("compqsim: rccl submit_wave while previous wave submitting");
    }
    // 空组不提交:本 rank 本轮无远端流量(W>0 由他方驱动)时跳过 RCCL 组
    // (空组在 blocking=0 下可能毒化 comm 异步状态,见 Step3 崩溃定位)。
    {
      bool any = false;
      for (std::size_t i = 0; i < send_count; ++i) any = any || sends[i].bytes > 0;
      for (std::size_t i = 0; i < recv_count; ++i) any = any || recvs[i].bytes > 0;
      if (!any) {
        ++counters_.waves;
        return;
      }
    }
    rccl_check(ncclGroupStart(), "ncclGroupStart", cfg_.rank);
    for (std::size_t i = 0; i < send_count; ++i) {
      const auto& io = sends[i];
      if (io.bytes == 0) continue;
      rccl_check(ncclSend(static_cast<const std::byte*>(send_arena_) + io.arena_offset,
                          static_cast<std::size_t>(io.bytes), ncclUint8, io.peer, comm_,
                          stream_),
                 "ncclSend", cfg_.rank);
      counters_.bytes_sent += io.bytes;
    }
    for (std::size_t i = 0; i < recv_count; ++i) {
      const auto& io = recvs[i];
      if (io.bytes == 0) continue;
      rccl_check(ncclRecv(static_cast<std::byte*>(recv_arena_) + io.arena_offset,
                          static_cast<std::size_t>(io.bytes), ncclUint8, io.peer, comm_,
                          stream_),
                 "ncclRecv", cfg_.rank);
      counters_.bytes_received += io.bytes;
    }
    const ncclResult_t rc = ncclGroupEnd();
    ++counters_.waves;
    if (rc == ncclSuccess) {
      submitting_ = false;
    } else if (rc == ncclInProgress) {
      submitting_ = true;
    } else {
      rccl_fail("ncclGroupEnd", rc, cfg_.rank);
    }
  }

  bool poll_submit() override {
    if (!submitting_) return true;
    if (submit_delay_left_ > 0) {
      --submit_delay_left_;
      return false;  // 测试缝:模拟提交未接受
    }
    if (counters_.waves > cfg_.async_error_after_submits_for_test) {
      submitting_ = false;
      throw std::runtime_error(
          "compqsim: rccl: injected asynchronous fault (test seam) at rank " +
          std::to_string(cfg_.rank));
    }
    ncclResult_t async = ncclInProgress;
    rccl_check(ncclCommGetAsyncError(comm_, &async), "ncclCommGetAsyncError", cfg_.rank);
    if (async == ncclInProgress) return false;
    submitting_ = false;
    if (async != ncclSuccess) {
      rccl_fail("asynchronous RCCL error", async, cfg_.rank);
    }
    return true;
  }
  bool submit_in_progress() const override { return submitting_; }

  void check_async_error() override {
    if (comm_ == nullptr) return;
    if (async_check_count_++ >= cfg_.async_error_on_check_for_test) {
      throw std::runtime_error(
          "compqsim: rccl: injected asynchronous fault on check (test seam) at rank " +
          std::to_string(cfg_.rank));
    }
    ncclResult_t async = ncclSuccess;
    rccl_check(ncclCommGetAsyncError(comm_, &async), "ncclCommGetAsyncError(check)",
               cfg_.rank);
    if (async == ncclInProgress || async == ncclSuccess) return;
    rccl_fail("asynchronous RCCL error (post-submit check)", async, cfg_.rank);
  }

  void acquire_exclusive() override {
    if (exclusive_held_) {
      throw std::invalid_argument(
          "compqsim: rccl transport already in exclusive use (rank " +
          std::to_string(cfg_.rank) + ")");
    }
    exclusive_held_ = true;
  }
  void release_exclusive() override { exclusive_held_ = false; }
  bool exclusive_held() const override { return exclusive_held_; }

  void record_event() override { hip_check(hipEventRecord(event_, stream_), "hipEventRecord"); }
  bool event_ready() override {
    const hipError_t err = hipEventQuery(event_);
    if (err == hipSuccess) {
      tile_busy_ = false;  // 波次事件覆盖此前所有 tile 搬运
      return true;
    }
    if (err == hipErrorNotReady) return false;
    hip_check(err, "hipEventQuery");
    return true;  // unreachable
  }
  void stream_synchronize() override {
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    tile_busy_ = false;
  }

  void query_broadcast(int root, void* host_buf, std::uint64_t bytes) override {
    const std::uint64_t tile = tile_bytes();
    if (bytes == 0 || tile == 0) return;
    auto* buf = static_cast<std::byte*>(host_buf);
    for (std::uint64_t off = 0; off < bytes; off += tile) {
      const std::uint64_t chunk = std::min(tile, bytes - off);
      if (cfg_.rank == root) copy_h2d(send_arena_, buf + off, chunk);
      rccl_check(ncclBcast(send_arena_, static_cast<std::size_t>(chunk), ncclUint8, root,
                           comm_, stream_),
                 "ncclBcast", cfg_.rank);
      if (cfg_.rank != root) copy_d2h(buf + off, send_arena_, chunk);
      stream_synchronize();
      if (cfg_.rank == root) {
        counters_.bytes_sent += chunk;
      } else {
        counters_.bytes_received += chunk;
      }
    }
  }

  void query_allreduce_max_u64(std::uint64_t* host_values, std::size_t count) override {
    const std::uint64_t tile = tile_bytes();
    if (count == 0 || tile < sizeof(std::uint64_t)) return;
    const std::size_t elems_per_tile = static_cast<std::size_t>(tile / sizeof(std::uint64_t));
    for (std::size_t off = 0; off < count; off += elems_per_tile) {
      const std::size_t chunk = std::min(elems_per_tile, count - off);
      const std::uint64_t bytes = chunk * sizeof(std::uint64_t);
      copy_h2d(send_arena_, host_values + off, bytes);
      rccl_check(ncclAllReduce(send_arena_, send_arena_, chunk, ncclUint64, ncclMax, comm_,
                               stream_),
                 "ncclAllReduce(max,u64)", cfg_.rank);
      copy_d2h(host_values + off, send_arena_, bytes);
      stream_synchronize();
      counters_.bytes_sent += bytes;
      counters_.bytes_received += bytes;
    }
  }

  TransportCounters counters() const override { return counters_; }

  void abort_in_flight() noexcept override {
    if (comm_ != nullptr) {
      (void)ncclCommAbort(comm_);
      comm_ = nullptr;
      submitting_ = false;
    }
  }

 private:
  void wait_init_complete() {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(cfg_.init_timeout_ms);
    for (;;) {
      ncclResult_t async = ncclInProgress;
      const ncclResult_t rc = ncclCommGetAsyncError(comm_, &async);
      if (rc == ncclSuccess) {
        if (async == ncclSuccess) return;
        if (async == ncclInProgress) {
          if (std::chrono::steady_clock::now() > deadline) {
            rccl_fail("ncclCommInitRankConfig (timeout)", ncclInProgress, cfg_.rank);
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          continue;
        }
        rccl_fail("ncclCommInitRankConfig (async)", async, cfg_.rank);
      }
      rccl_fail("ncclCommGetAsyncError(init)", rc, cfg_.rank);
    }
  }

  hipError_t stream_synchronize_quiet() noexcept {
    return stream_ != nullptr ? hipStreamSynchronize(stream_) : hipSuccess;
  }

  void release_resources() noexcept {
    if (staging_host_ != nullptr) { (void)hipFreeHost(staging_host_); staging_host_ = nullptr; }
    staging_capacity_ = 0;
    if (send_arena_ != nullptr) { (void)hipFree(send_arena_); send_arena_ = nullptr; }
    if (recv_arena_ != nullptr) { (void)hipFree(recv_arena_); recv_arena_ = nullptr; }
    if (staging_event_ != nullptr) { (void)hipEventDestroy(staging_event_); staging_event_ = nullptr; }
    if (event_ != nullptr) { (void)hipEventDestroy(event_); event_ = nullptr; }
    if (stream_ != nullptr) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
    return;
  }

  BulkTransportConfig cfg_;
  ncclComm_t comm_ = nullptr;
  hipStream_t stream_ = nullptr;
  hipEvent_t event_ = nullptr;
  hipEvent_t staging_event_ = nullptr;  // tile 搬运完成(复用/回填安全点)
  void* send_arena_ = nullptr;
  void* recv_arena_ = nullptr;
  void* staging_host_ = nullptr;  // 唯一 pinned Host 分片缓冲(按需,≤上限)
  std::uint64_t staging_capacity_ = 0;
  std::uint64_t staging_limit_ = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t comm_footprint_ = 0;
  bool submitting_ = false;
  bool tile_busy_ = false;   // staging_event_ 之前仍有 tile 搬运
  bool d2h_pending_ = false; // tile 中暂存数据尚未回填到 Host 落点
  bool exclusive_held_ = false;
  std::uint64_t submit_delay_left_ = cfg_.submit_poll_delay_for_test;
  std::uint64_t async_check_count_ = 0;
  TransportCounters counters_;
};

}  // namespace

std::unique_ptr<DeviceBulkTransport> create_device_bulk_transport(
    const BulkTransportConfig& config) {
  return std::make_unique<RcclTransport>(config);
}

std::array<std::byte, 128> generate_rccl_unique_id() {
  ncclUniqueId uid;
  rccl_check(ncclGetUniqueId(&uid), "ncclGetUniqueId", -1);
  std::array<std::byte, 128> out;
  std::memcpy(out.data(), &uid, sizeof(uid));
  return out;
}

}  // namespace bulk
}  // namespace compqsim
