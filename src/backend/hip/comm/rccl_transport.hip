// RcclTransport: RCCL 唯一数据面的 HIP 实现。
// 双 arena(各 C 字节,hipMalloc)+ 单流 + 单块 pinned staging(≤8MiB 静态上限,
// 按当次预算原子复用/扩容/收缩)+ 非阻塞 comm 初始化(blocking=0,InProgress
// 轮询 GetAsyncError)+ 波次 Group 提交(可回 InProgress 经 poll_submit 接受)。
// D2H 在内部队列打包/切片到单个 staging tile(record_event/event_ready 时发射);
// H2D bump 填充同一 tile 并按实际接受字节返回(写满回绕只记录复用事件)。
// 查询原语经 arena 首个 tile 分块同步执行(本地分片循环复用 copy_h2d)。
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "backend/hip/hip_error.hpp"
#include "backend/hip/packet_copy.hpp"
#include "core/device_bulk_transport.hpp"
#include "core/rccl_async_wait.hpp"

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
    // 尽力回收且绝不卡死:在途提交/已不健康直接 Abort;否则 Finalize 后
    // 有界轮询 GetAsyncError,仅 Success 才 Destroy,其余一律 Abort。
    if (comm_ != nullptr) {
      (void)hipSetDevice(cfg_.device_id);
      if (submitting_ || comm_unhealthy_) {
        (void)ncclCommAbort(comm_);
      } else {
        (void)stream_synchronize_quiet();
        (void)ncclCommFinalize(comm_);
        bool finalized = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        for (;;) {
          ncclResult_t async = ncclInProgress;
          if (ncclCommGetAsyncError(comm_, &async) != ncclSuccess) break;
          if (async == ncclSuccess) {
            finalized = true;
            break;
          }
          if (async != ncclInProgress || std::chrono::steady_clock::now() > deadline) break;
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (finalized) {
          (void)ncclCommDestroy(comm_);
        } else {
          (void)ncclCommAbort(comm_);
        }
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

  std::uint64_t prepare_staging(std::uint64_t requested, std::uint64_t max_total) override {
    bind_device();
    if (!pending_d2h_.empty() || !active_d2h_.empty()) {
      throw std::invalid_argument(
          "compqsim: rccl prepare_staging while D2H queued/in flight");
    }
    const std::uint64_t effective_cap = std::min(cfg_.staging_capacity, max_total);
    const std::uint64_t want = std::min(requested, effective_cap);
    if (want > 0 && staging_host_ != nullptr && staging_capacity_ <= effective_cap &&
        staging_capacity_ >= want) {
      return want;
    }
    if (staging_host_ != nullptr) free_staging_storage();
    if (want == 0) return 0;
    void* new_host = nullptr;
    const hipError_t herr = hipHostMalloc(&new_host, static_cast<std::size_t>(want),
                                          hipHostMallocDefault);
    if (herr == hipErrorOutOfMemory) throw StagingUnavailable();
    if (herr != hipSuccess || new_host == nullptr) {
      comm_unhealthy_ = true;
      throw std::runtime_error(std::string("compqsim: rccl staging hipHostMalloc failed: ") +
                               hipGetErrorString(herr));
    }
    staging_host_ = new_host;
    staging_capacity_ = want;
    tile_write_off_ = 0;
    h2d_reuse_pending_ = false;
    notify_staging_changed(want);
    return want;
  }

  void release_staging() override {
    bind_device();
    if (exclusive_held_ || !pending_d2h_.empty() || !active_d2h_.empty()) {
      throw std::invalid_argument("compqsim: rccl release_staging while in use/in flight");
    }
    if (staging_host_ == nullptr) return;
    free_staging_storage();
  }
  std::uint64_t staging_in_use() const override { return staging_capacity_; }

  std::uint64_t copy_h2d(void* dst_device, const void* src_host,
                         std::uint64_t bytes) override {
    bind_device();
    if (bytes == 0) return 0;
    if (h2d_reuse_pending_) {
      const hipError_t err = hipEventQuery(staging_event_);
      if (err == hipErrorNotReady) return 0;
      checked(err, "hipEventQuery(H2D tile reuse)");
      h2d_reuse_pending_ = false;
      tile_write_off_ = 0;
    }
    if (!pending_d2h_.empty() || !active_d2h_.empty()) {
      throw std::runtime_error("compqsim: rccl copy_h2d while D2H queued/in flight");
    }
    auto* pinned = static_cast<std::byte*>(staging_host_);
    if (pinned == nullptr || staging_capacity_ == 0) throw StagingUnavailable();
    const std::uint64_t cap = staging_capacity_;
    const auto* src = static_cast<const std::byte*>(src_host);
    auto* dst = static_cast<std::byte*>(dst_device);
    std::uint64_t done = 0;
    while (done < bytes) {
      if (tile_write_off_ == cap) {
        // 写满回绕且后续仍有本请求字节:只记录一次复用事件并返回部分接受,
        // 调用方在事件就绪后以相同源/目标偏移重试剩余字节。若请求恰在 tile
        // 边界结束(随后直接提交 RCCL),循环在到达此处前已退出,不记录等待。
        checked(hipEventRecord(staging_event_, stream_), "hipEventRecord(H2D tile)");
        h2d_reuse_pending_ = true;
        return done;
      }
      const std::uint64_t n = std::min(cap - tile_write_off_, bytes - done);
      std::memcpy(pinned + tile_write_off_, src + done, static_cast<std::size_t>(n));
      checked(hipMemcpyAsync(dst + done, pinned + tile_write_off_, static_cast<std::size_t>(n),
                             hipMemcpyHostToDevice, stream_),
              "hipMemcpyAsync(H2D pinned)");
      tile_write_off_ += n;
      done += n;
    }
    return done;
  }

  void copy_d2h(void* dst_host, const void* src_device, std::uint64_t bytes) override {
    bind_device();
    if (bytes == 0) return;
    if (staging_host_ == nullptr || staging_capacity_ == 0) {
      throw std::runtime_error("compqsim: rccl copy_d2h: pinned staging unavailable (budget)");
    }
    pending_d2h_.push_back(D2hPiece{src_device, dst_host, bytes});
  }

  void copy_d2d(void* dst_device, const void* src_device, std::uint64_t bytes) override {
    bind_device();
    if (bytes == 0) return;
    checked(hipMemcpyAsync(dst_device, src_device, static_cast<std::size_t>(bytes),
                           hipMemcpyDeviceToDevice, stream_),
            "hipMemcpyAsync(D2D)");
  }

  void copy_d2d_batch(const DeviceCopyBatch& batch, std::size_t count) override {
    if (count > batch.capacity)
      throw std::invalid_argument("compqsim: device copy batch exceeds capacity");
    if (!count) return;
    bind_device();
    checked(backend::hip::enqueue_packet_copies(batch, count, stream_), "RCCL packet copies");
  }

  void submit_wave(const WaveIo* sends, std::size_t send_count,
                   const WaveIo* recvs, std::size_t recv_count) override {
    bind_device();
    if (submitting_) {
      throw std::runtime_error("compqsim: rccl submit_wave while previous wave submitting");
    }
    // 空组不提交:本 rank 本轮无远端流量(W>0 由他方驱动)时跳过 RCCL 组
    // (空组在 blocking=0 下可能毒化 comm 异步状态)。
    {
      bool any = false;
      for (std::size_t i = 0; i < send_count; ++i) any = any || sends[i].bytes > 0;
      for (std::size_t i = 0; i < recv_count; ++i) any = any || recvs[i].bytes > 0;
      if (!any) {
        ++counters_.waves;
        return;
      }
    }
    bool group_started = false;
    try {
      rccl_check(ncclGroupStart(), "ncclGroupStart", cfg_.rank);
      group_started = true;
      for (std::size_t i = 0; i < send_count; ++i) {
        const auto& io = sends[i];
        if (io.bytes == 0) continue;
        const ncclResult_t rc = ncclSend(
            static_cast<const std::byte*>(send_arena_) + io.arena_offset,
            static_cast<std::size_t>(io.bytes), ncclUint8, io.peer, comm_, stream_);
        if (rc != ncclSuccess && rc != ncclInProgress) {
          comm_unhealthy_ = true;
          rccl_fail("ncclSend", rc, cfg_.rank);
        }
        counters_.bytes_sent += io.bytes;
      }
      for (std::size_t i = 0; i < recv_count; ++i) {
        const auto& io = recvs[i];
        if (io.bytes == 0) continue;
        const ncclResult_t rc = ncclRecv(static_cast<std::byte*>(recv_arena_) + io.arena_offset,
                                         static_cast<std::size_t>(io.bytes), ncclUint8, io.peer,
                                         comm_, stream_);
        if (rc != ncclSuccess && rc != ncclInProgress) {
          comm_unhealthy_ = true;
          rccl_fail("ncclRecv", rc, cfg_.rank);
        }
        counters_.bytes_received += io.bytes;
      }
    } catch (...) {
      comm_unhealthy_ = true;
      if (group_started) (void)ncclGroupEnd();
      throw;
    }
    const ncclResult_t rc = ncclGroupEnd();
    ++counters_.waves;
    if (rc == ncclSuccess) {
      submitting_ = false;
    } else if (rc == ncclInProgress) {
      submitting_ = true;
    } else {
      comm_unhealthy_ = true;
      rccl_fail("ncclGroupEnd", rc, cfg_.rank);
    }
  }

  bool poll_submit() override {
    if (!submitting_) return true;
    ncclResult_t async = ncclInProgress;
    const ncclResult_t rc = ncclCommGetAsyncError(comm_, &async);
    if (rc != ncclSuccess) {
      comm_unhealthy_ = true;
      rccl_fail("ncclCommGetAsyncError", rc, cfg_.rank);
    }
    if (async == ncclInProgress) return false;
    submitting_ = false;
    if (async != ncclSuccess) {
      comm_unhealthy_ = true;
      rccl_fail("asynchronous RCCL error", async, cfg_.rank);
    }
    return true;
  }
  bool submit_in_progress() const override { return submitting_; }

  void check_async_error() override {
    if (comm_ == nullptr) return;
    ncclResult_t async = ncclSuccess;
    const ncclResult_t rc = ncclCommGetAsyncError(comm_, &async);
    if (rc != ncclSuccess) {
      comm_unhealthy_ = true;
      rccl_fail("ncclCommGetAsyncError(check)", rc, cfg_.rank);
    }
    if (async == ncclInProgress || async == ncclSuccess) return;
    comm_unhealthy_ = true;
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

  void record_event() override {
    bind_device();
    if (active_d2h_.empty() && !pending_d2h_.empty()) flush_next_d2h_tile();
    checked(hipEventRecord(event_, stream_), "hipEventRecord");
  }

  bool event_ready() override {
    bind_device();
    if (!active_d2h_.empty()) {
      const hipError_t err = hipEventQuery(staging_event_);
      if (err == hipErrorNotReady) return false;
      checked(err, "hipEventQuery(staging)");
      commit_active_d2h();
    }
    if (!pending_d2h_.empty()) {
      flush_next_d2h_tile();
      return false;
    }
    const hipError_t err = hipEventQuery(event_);
    if (err == hipSuccess) {
      tile_write_off_ = 0;
      h2d_reuse_pending_ = false;
      return true;
    }
    if (err == hipErrorNotReady) return false;
    checked(err, "hipEventQuery");
    return true;  // unreachable
  }

  void stream_synchronize() override {
    bind_device();
    while (!active_d2h_.empty() || !pending_d2h_.empty()) {
      if (active_d2h_.empty()) flush_next_d2h_tile();
      checked(hipEventSynchronize(staging_event_), "hipEventSynchronize(D2H drain)");
      commit_active_d2h();
    }
    checked(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    tile_write_off_ = 0;
    h2d_reuse_pending_ = false;
  }

  void query_broadcast(int root, void* host_buf, std::uint64_t bytes) override {
    bind_device();
    const std::uint64_t tile = tile_bytes();
    if (bytes == 0) return;
    if (tile == 0) {
      throw std::runtime_error("compqsim: rccl: query_broadcast tile_bytes is zero");
    }
    auto* buf = static_cast<std::byte*>(host_buf);
    for (std::uint64_t off = 0; off < bytes; off += tile) {
      const std::uint64_t chunk = std::min(tile, bytes - off);
      if (cfg_.rank == root) copy_h2d_sync(send_arena_, buf + off, chunk);
      wait_comm_op(ncclBcast(send_arena_, static_cast<std::size_t>(chunk), ncclUint8, root,
                             comm_, stream_),
                   "ncclBcast");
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
    bind_device();
    const std::uint64_t tile = tile_bytes();
    if (count == 0) return;
    if (tile < sizeof(std::uint64_t)) {
      throw std::runtime_error("compqsim: rccl: query_allreduce_max_u64 tile_bytes too small");
    }
    const std::size_t elems_per_tile = static_cast<std::size_t>(tile / sizeof(std::uint64_t));
    for (std::size_t off = 0; off < count; off += elems_per_tile) {
      const std::size_t chunk = std::min(elems_per_tile, count - off);
      const std::uint64_t bytes = chunk * sizeof(std::uint64_t);
      copy_h2d_sync(send_arena_, host_values + off, bytes);
      wait_comm_op(ncclAllReduce(send_arena_, send_arena_, chunk, ncclUint64, ncclMax, comm_,
                                 stream_),
                   "ncclAllReduce(max,u64)");
      copy_d2h(host_values + off, send_arena_, bytes);
      stream_synchronize();
      counters_.bytes_sent += bytes;
      counters_.bytes_received += bytes;
    }
  }

  TransportCounters counters() const override { return counters_; }

  void abort_in_flight() noexcept override {
    if (comm_ != nullptr) {
      (void)hipSetDevice(cfg_.device_id);
      (void)ncclCommAbort(comm_);
      comm_ = nullptr;
      submitting_ = false;
      comm_unhealthy_ = true;
    }
  }

 private:
  struct D2hPiece {
    const void* src_dev = nullptr;
    void* dst_host = nullptr;
    std::uint64_t bytes = 0;
  };

  void notify_staging_changed(std::uint64_t total) {
    if (!cfg_.on_staging_changed) return;
    try {
      cfg_.on_staging_changed(total);
    } catch (const std::exception& e) {
      // 物理 staging 已变化而账本未登记:致命错误,不得降级为容量失败。
      comm_unhealthy_ = true;
      throw std::runtime_error(std::string("compqsim: rccl staging ledger callback failed: ") +
                               e.what());
    } catch (...) {
      comm_unhealthy_ = true;
      throw std::runtime_error("compqsim: rccl staging ledger callback failed");
    }
  }

  // 唯一物理释放原语:仅当 hipFreeHost 成功才清空指针/容量/偏移;不做
  // 账本回调(调用方按语义处理)。析构 best-effort 与显式检查释放共用此原语。
  hipError_t try_free_staging_storage() noexcept {
    if (staging_host_ == nullptr) return hipSuccess;
    const hipError_t err = hipFreeHost(staging_host_);
    if (err == hipSuccess) {
      staging_host_ = nullptr;
      staging_capacity_ = 0;
      tile_write_off_ = 0;
      h2d_reuse_pending_ = false;
    }
    return err;
  }

  // 显式释放:同步流后经原语释放,成功后才更新账本;同步/free 失败保留
  // 全部状态并抛致命错误,禁止伪装成已释放。
  void free_staging_storage() {
    checked(hipStreamSynchronize(stream_), "hipStreamSynchronize(free_staging)");
    const hipError_t err = try_free_staging_storage();
    if (err != hipSuccess) {
      comm_unhealthy_ = true;
      throw std::runtime_error(std::string("compqsim: rccl staging hipFreeHost failed: ") +
                               hipGetErrorString(err));
    }
    notify_staging_changed(0);
  }

  // 查询路径同步 H2D:复用部分接受实现,以显式事件同步排干每次回绕;
  // collective 分块长度仍由调用方按全局 tile_bytes 给出,本地只影响分片次数。
  void copy_h2d_sync(void* dst_device, const void* src_host, std::uint64_t bytes) {
    const auto* src = static_cast<const std::byte*>(src_host);
    auto* dst = static_cast<std::byte*>(dst_device);
    std::uint64_t done = 0;
    while (done < bytes) {
      const std::uint64_t accepted = copy_h2d(dst + done, src + done, bytes - done);
      done += accepted;
      if (done >= bytes) break;
      if (accepted == 0) {
        if (!h2d_reuse_pending_) throw StagingUnavailable();
        checked(hipEventSynchronize(staging_event_), "hipEventSynchronize(H2D tile reuse)");
        h2d_reuse_pending_ = false;
        tile_write_off_ = 0;
      }
    }
  }

  void bind_device() { checked(hipSetDevice(cfg_.device_id), "hipSetDevice"); }

  void checked(hipError_t err, const char* what) {
    if (err != hipSuccess) {
      comm_unhealthy_ = true;
      hip_check(err, what);
    }
  }

  // 共用轮询:有界等待 comm 异步错误落定(Success),回填最后一次 (rc, async)。
  AsyncWaitStatus poll_comm_async(ncclResult_t& last_rc, ncclResult_t& last_async) {
    return poll_until_ready(
        [&] {
          last_rc = ncclCommGetAsyncError(comm_, &last_async);
          if (last_rc != ncclSuccess) return AsyncWaitStatus::kError;
          if (last_async == ncclSuccess) return AsyncWaitStatus::kSuccess;
          if (last_async == ncclInProgress) return AsyncWaitStatus::kInProgress;
          return AsyncWaitStatus::kError;
        },
        cfg_.init_timeout_ms, 2,
        [](std::uint64_t ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); });
  }

  // 集体调用返回值处理:blocking=0 下 Success/InProgress 均已入队,随后有界
  // 轮询异步错误至 Success(本 comm 已初始化完成,正常立即返回)。
  void wait_comm_op(ncclResult_t rc, const char* what) {
    if (rc != ncclSuccess && rc != ncclInProgress) {
      comm_unhealthy_ = true;
      rccl_fail(what, rc, cfg_.rank);
    }
    ncclResult_t last_rc = ncclSuccess;
    ncclResult_t last_async = ncclInProgress;
    const AsyncWaitStatus status = poll_comm_async(last_rc, last_async);
    if (status == AsyncWaitStatus::kSuccess) return;
    comm_unhealthy_ = true;
    if (status == AsyncWaitStatus::kTimeout) {
      rccl_fail(what, ncclInProgress, cfg_.rank);
    }
    rccl_fail(what, last_rc != ncclSuccess ? last_rc : last_async, cfg_.rank);
  }

  void wait_init_complete() {
    ncclResult_t last_rc = ncclSuccess;
    ncclResult_t last_async = ncclInProgress;
    const AsyncWaitStatus status = poll_comm_async(last_rc, last_async);
    if (status == AsyncWaitStatus::kSuccess) return;
    if (status == AsyncWaitStatus::kTimeout) {
      rccl_fail("ncclCommInitRankConfig (timeout)", ncclInProgress, cfg_.rank);
    }
    if (last_rc != ncclSuccess) {
      rccl_fail("ncclCommGetAsyncError(init)", last_rc, cfg_.rank);
    }
    rccl_fail("ncclCommInitRankConfig (async)", last_async, cfg_.rank);
  }

  // 前提:staging 就绪、pending 非空、active 为空(单 tile 至多一波在途)。
  // 连续打包相邻小段并切片超 tile 大段,一次填满至多 staging_capacity_。
  void flush_next_d2h_tile() {
    auto* pinned = static_cast<std::byte*>(staging_host_);
    const std::uint64_t cap = staging_capacity_;
    std::uint64_t off = 0;
    while (off < cap && !pending_d2h_.empty()) {
      D2hPiece& piece = pending_d2h_.front();
      const std::uint64_t n = std::min(cap - off, piece.bytes - pending_d2h_off_);
      const auto* src = static_cast<const std::byte*>(piece.src_dev) + pending_d2h_off_;
      auto* dst = static_cast<std::byte*>(piece.dst_host) + pending_d2h_off_;
      checked(hipMemcpyAsync(pinned + off, src, static_cast<std::size_t>(n),
                             hipMemcpyDeviceToHost, stream_),
              "hipMemcpyAsync(D2H tile)");
      active_d2h_.push_back(D2hPiece{src, dst, n});
      off += n;
      pending_d2h_off_ += n;
      if (pending_d2h_off_ == piece.bytes) {
        pending_d2h_.pop_front();
        pending_d2h_off_ = 0;
      }
    }
    // 交接不变量:H2D 复用等待必须已在 gather 结束时消费(refill 恰满且
    // 直接提交 RCCL 时未记录),D2H 记录同一事件前不得存在未消费的 H2D 等待。
    if (h2d_reuse_pending_) {
      throw std::runtime_error("compqsim: rccl D2H tile while H2D reuse pending");
    }
    checked(hipEventRecord(staging_event_, stream_), "hipEventRecord(D2H tile)");
    tile_write_off_ = 0;
  }

  void commit_active_d2h() {
    const auto* pinned = static_cast<const std::byte*>(staging_host_);
    std::uint64_t off = 0;
    for (const D2hPiece& piece : active_d2h_) {
      std::memcpy(piece.dst_host, pinned + off, static_cast<std::size_t>(piece.bytes));
      off += piece.bytes;
    }
    active_d2h_.clear();
  }

  hipError_t stream_synchronize_quiet() noexcept {
    return stream_ != nullptr ? hipStreamSynchronize(stream_) : hipSuccess;
  }

  void release_resources() noexcept {
    // best-effort 析构:与显式释放共用物理原语;仅释放成功才回调账本清零。
    if (staging_host_ != nullptr &&
        try_free_staging_storage() == hipSuccess && cfg_.on_staging_changed) {
      try {
        cfg_.on_staging_changed(0);
      } catch (...) {
      }
    }
    staging_capacity_ = 0;
    tile_write_off_ = 0;
    h2d_reuse_pending_ = false;
    pending_d2h_.clear();
    active_d2h_.clear();
    pending_d2h_off_ = 0;
    if (send_arena_ != nullptr) { (void)hipFree(send_arena_); send_arena_ = nullptr; }
    if (recv_arena_ != nullptr) { (void)hipFree(recv_arena_); recv_arena_ = nullptr; }
    if (staging_event_ != nullptr) { (void)hipEventDestroy(staging_event_); staging_event_ = nullptr; }
    if (event_ != nullptr) { (void)hipEventDestroy(event_); event_ = nullptr; }
    if (stream_ != nullptr) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
  }

  BulkTransportConfig cfg_;
  ncclComm_t comm_ = nullptr;
  hipStream_t stream_ = nullptr;
  hipEvent_t event_ = nullptr;
  hipEvent_t staging_event_ = nullptr;  // tile 搬运完成(复用/回填安全点)
  void* send_arena_ = nullptr;
  void* recv_arena_ = nullptr;
  void* staging_host_ = nullptr;  // 唯一 pinned Host 缓冲(按需,≤静态上限)
  std::uint64_t staging_capacity_ = 0;
  std::uint64_t comm_footprint_ = 0;
  bool submitting_ = false;
  bool comm_unhealthy_ = false;   // 任一异步/HIP 错误后置位,析构走 Abort
  bool exclusive_held_ = false;
  std::uint64_t tile_write_off_ = 0;  // H2D 在 staging tile 内的 bump 偏移
  bool h2d_reuse_pending_ = false;    // 已记录 staging_event_ 且尚未查询完成
  std::deque<D2hPiece> pending_d2h_;
  std::vector<D2hPiece> active_d2h_;
  std::uint64_t pending_d2h_off_ = 0;  // pending 队首已发射的段内偏移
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
