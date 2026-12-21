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
    // 非阻塞初始化:发起后轮询异步错误(带外层超时)。
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    config.blocking = 0;
    ncclUniqueId uid;
    std::memcpy(&uid, cfg_.unique_id.data(), sizeof(uid));
    ncclResult_t rc = ncclCommInitRankConfig(&comm_, cfg_.size, uid, cfg_.rank, &config);
    if (rc != ncclSuccess && rc != ncclInProgress) {
      rccl_fail("ncclCommInitRankConfig", rc, cfg_.rank);
    }
    wait_init_complete();
    std::size_t free_after = 0;
    hip_check(hipMemGetInfo(&free_after, &total), "hipMemGetInfo(after)");
    comm_footprint_ = free_before > free_after ? free_before - free_after : 0;
    try {
      hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "hipStreamCreate");
      hip_check(hipEventCreateWithFlags(&event_, hipEventDisableTiming), "hipEventCreate");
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

  std::uint64_t ensure_staging(std::uint64_t requested) override {
    const std::uint64_t want =
        std::min({requested, cfg_.staging_capacity, staging_limit_});
    if (want == 0) return 0;
    if (staging_dev_ != nullptr && staging_capacity_ >= want) return want;
    // 扩容:先同步旧 staging 上的在途拷贝,再(新分配后)释放旧缓冲。
    (void)stream_synchronize_quiet();
    void* new_dev = nullptr;
    void* new_host = nullptr;
    hip_check(hipMalloc(&new_dev, static_cast<std::size_t>(want)), "hipMalloc(staging)");
    const hipError_t herr = hipHostMalloc(&new_host, static_cast<std::size_t>(want),
                                          hipHostMallocDefault);
    if (herr != hipSuccess) {
      (void)hipFree(new_dev);
      throw std::runtime_error(std::string("compqsim: rccl staging hipHostMalloc failed: ") +
                               hipGetErrorString(herr));
    }
    if (staging_dev_ != nullptr) (void)hipFree(staging_dev_);
    if (staging_host_ != nullptr) (void)hipFreeHost(staging_host_);
    const std::uint64_t dev_delta =
        want > staging_capacity_ ? want - staging_capacity_ : 0;
    staging_dev_ = new_dev;
    staging_host_ = new_host;
    staging_capacity_ = want;
    if (cfg_.on_staging_grown && dev_delta > 0) cfg_.on_staging_grown(dev_delta, dev_delta);
    return want;
  }
  std::uint64_t staging_in_use() const override { return staging_capacity_; }

  void copy_h2d(void* dst_device, const void* src_host, std::uint64_t bytes) override {
    if (bytes == 0) return;
    const std::uint64_t chunk_cap = ensure_staging(bytes);
    if (chunk_cap == 0) {
      // 无 pinned 预算空间:pageable 直拷回退(驱动内部暂存,不占本库账本;
      // 仍在同流异步,事件覆盖)。
      hip_check(hipMemcpyAsync(dst_device, src_host, static_cast<std::size_t>(bytes),
                               hipMemcpyHostToDevice, stream_),
                "hipMemcpyAsync(H2D direct)");
      return;
    }
    const auto* src = static_cast<const std::byte*>(src_host);
    auto* dst = static_cast<std::byte*>(dst_device);
    for (std::uint64_t off = 0; off < bytes; off += chunk_cap) {
      const std::uint64_t chunk = std::min(chunk_cap, bytes - off);
      hip_check(hipMemcpyAsync(staging_dev_, src + off, static_cast<std::size_t>(chunk),
                               hipMemcpyHostToDevice, stream_),
                "hipMemcpyAsync(H2D staging)");
      hip_check(hipMemcpyAsync(dst + off, staging_dev_, static_cast<std::size_t>(chunk),
                               hipMemcpyDeviceToDevice, stream_),
                "hipMemcpyAsync(D2D staging->arena)");
    }
  }

  void copy_d2h(void* dst_host, const void* src_device, std::uint64_t bytes) override {
    if (bytes == 0) return;
    const std::uint64_t chunk_cap = ensure_staging(bytes);
    if (chunk_cap == 0) {
      hip_check(hipMemcpyAsync(dst_host, src_device, static_cast<std::size_t>(bytes),
                               hipMemcpyDeviceToHost, stream_),
                "hipMemcpyAsync(D2H direct)");
      return;
    }
    auto* dst = static_cast<std::byte*>(dst_host);
    const auto* src = static_cast<const std::byte*>(src_device);
    for (std::uint64_t off = 0; off < bytes; off += chunk_cap) {
      const std::uint64_t chunk = std::min(chunk_cap, bytes - off);
      hip_check(hipMemcpyAsync(staging_dev_, src + off, static_cast<std::size_t>(chunk),
                               hipMemcpyDeviceToDevice, stream_),
                "hipMemcpyAsync(D2D arena->staging)");
      hip_check(hipMemcpyAsync(dst + off, staging_dev_, static_cast<std::size_t>(chunk),
                               hipMemcpyDeviceToHost, stream_),
                "hipMemcpyAsync(D2H staging)");
    }
  }

  void copy_d2d(void* dst_device, const void* src_device, std::uint64_t bytes) override {
    if (bytes == 0) return;
    hip_check(hipMemcpyAsync(dst_device, src_device, static_cast<std::size_t>(bytes),
                             hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D)");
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

  void record_event() override { hip_check(hipEventRecord(event_, stream_), "hipEventRecord"); }
  bool event_ready() override {
    const hipError_t err = hipEventQuery(event_);
    if (err == hipSuccess) return true;
    if (err == hipErrorNotReady) return false;
    hip_check(err, "hipEventQuery");
    return true;  // unreachable
  }
  void stream_synchronize() override {
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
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
    if (staging_dev_ != nullptr) { (void)hipFree(staging_dev_); staging_dev_ = nullptr; }
    if (staging_host_ != nullptr) { (void)hipFreeHost(staging_host_); staging_host_ = nullptr; }
    staging_capacity_ = 0;
    if (send_arena_ != nullptr) { (void)hipFree(send_arena_); send_arena_ = nullptr; }
    if (recv_arena_ != nullptr) { (void)hipFree(recv_arena_); recv_arena_ = nullptr; }
    if (event_ != nullptr) { (void)hipEventDestroy(event_); event_ = nullptr; }
    if (stream_ != nullptr) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
  }

  BulkTransportConfig cfg_;
  ncclComm_t comm_ = nullptr;
  hipStream_t stream_ = nullptr;
  hipEvent_t event_ = nullptr;
  void* send_arena_ = nullptr;
  void* recv_arena_ = nullptr;
  void* staging_dev_ = nullptr;
  void* staging_host_ = nullptr;
  std::uint64_t staging_capacity_ = 0;
  std::uint64_t staging_limit_ = std::numeric_limits<std::uint64_t>::max();
  std::uint64_t comm_footprint_ = 0;
  bool submitting_ = false;
  std::uint64_t submit_delay_left_ = cfg_.submit_poll_delay_for_test;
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
