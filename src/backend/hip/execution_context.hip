// ExecutionContext 的 HIP 实现:S3 执行器的唯一设备资源所有者。
//
// 资源拓扑(生产固定配置):
//   · ws 流 ×1:输入搬运(H2D/D2D)、解码、门/缩放、readback;
//   · 编码通道流 ×lane_count(执行上下文 = 2):每通道独占 codec 实例
//     (守护扫描 + 压缩 scratch)与编码 IO 缓冲;查询上下文 = 0 通道;
//   · 工作集 1 份 + 解码 IO 1 份(解码 codec 自身 scratch 计入账本);
//   · pinned 上传池(2 槽,事件即可复用)+ 下载池(票据槽,最终拷出
//     后才复用;满时强制排干最旧 —— DMA 完成 ≠ 数据已拷出)。
//   Raw 编解码为恒等实现(载荷即工作集字节);有损 codec 经 DeviceCodec
//   接口接入,实例按流独占(跨流依赖全部经票据/事件,本层不做调度决策)。
//
// 票据即 hipEvent 的池化封装(Host 落点票据 = 下载交付状态)。事件回池
// 双条件:事件完成 且 引用者退出(ticket_destroy)。等待前必须已记录
// (HIP 对未记录事件的等待是 no-op —— 本层强制拒绝)。
//
// 设备预算 = 工作集 + 解码 IO + 每通道 IO + 全部 codec scratch(保守
// 估计,先判后分配);来源 = min(device_memory_budget_mb, 当前空闲 −
// 保留余量),保留余量 = max(64 MiB, 总显存 5%);超限抛
// std::invalid_argument 并列明细。
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/hip/executor.hpp"
#include "build_config.hpp"
#include "codec/block_format.hpp"
#include "codec/device_codec.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#include "spin_backoff.hpp"

namespace compqsim {
namespace {

constexpr unsigned kStagingThreads = 256;
constexpr int kMaxLanes = 2;     // qE = 2(生产固定配置)
constexpr int kDownloadSlots = 4;  // 下载票据槽(满 8 个 PersistTask 之外的有界回收)

// COMPQSIM_WITH_HIPSZP 是否把 hipszp 适配编入本二进制(CMake 注入)。
#if COMPQSIM_HIPSZP
constexpr bool kHipSZpBuilt = true;
#else
constexpr bool kHipSZpBuilt = false;
#endif

void hip_check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

// 整工作集一致标量乘(组间相对相位;D4 条件模板使用)。
__global__ void scale_working_set_kernel(double2* amps, std::uint64_t dim, double2 f) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint32_t>(blockDim.x);
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    const double2 v = amps[i];
    amps[i] = make_double2(v.x * f.x - v.y * f.y, v.x * f.y + v.y * f.x);
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

// ---- 票据池:事件票据 + Host 落点票据;回池双条件 ----
class TicketPool {
 public:
  TicketPool() = default;
  ~TicketPool() {
    if constexpr (kContractChecks) {
      if (live_count() != 0) {
        std::fprintf(stderr,
                     "compqsim: execution context destroyed with %zu live ticket(s)\n",
                     live_count());
        std::abort();
      }
    }
    for (hipEvent_t ev : pending_recycle_) {
      static_cast<void>(hipEventDestroy(ev));
    }
    for (hipEvent_t ev : event_pool_) {
      static_cast<void>(hipEventDestroy(ev));
    }
    for (auto& slot : slots_) {
      if (slot.kind == Kind::kEvent && slot.live) {
        static_cast<void>(hipEventDestroy(slot.ev));
      }
    }
  }
  TicketPool(const TicketPool&) = delete;
  TicketPool& operator=(const TicketPool&) = delete;

  enum class Kind : std::uint8_t { kEvent = 0, kHostReady = 1 };

  Ticket create(Kind kind) {
    std::uint32_t index;
    if (!free_indices_.empty()) {
      index = free_indices_.back();
      free_indices_.pop_back();
    } else {
      index = static_cast<std::uint32_t>(slots_.size());
      slots_.emplace_back();
    }
    Slot& slot = slots_[index];
    slot.kind = kind;
    slot.live = true;
    slot.recorded = false;
    slot.host_done = false;
    if (kind == Kind::kEvent) {
      if (!event_pool_.empty()) {
        slot.ev = event_pool_.back();
        event_pool_.pop_back();
      } else {
        hip_check(hipEventCreateWithFlags(&slot.ev, hipEventDisableTiming),
                  "hipEventCreate(ticket)");
      }
    } else {
      slot.ev = nullptr;
    }
    return Ticket{((static_cast<std::uint64_t>(index) + 1) << 1) |
                  static_cast<std::uint64_t>(kind)};
  }

  void record(Ticket t, hipStream_t stream) {
    Slot& slot = lookup(t);
    if (slot.kind != Kind::kEvent || slot.recorded) {
      throw std::invalid_argument(
          "compqsim: ticket record: not a recordable (event, unrecorded) ticket");
    }
    hip_check(hipEventRecord(slot.ev, stream), "hipEventRecord(ticket)");
    slot.recorded = true;
  }

  bool recorded(Ticket t) const { return lookup(t).recorded; }

  bool done(Ticket t) {
    Slot& slot = lookup(t);
    if (slot.kind == Kind::kHostReady) {
      return slot.host_done;
    }
    const hipError_t state = hipEventQuery(slot.ev);
    if (state == hipErrorNotReady) {
      return false;
    }
    hip_check(state, "hipEventQuery(ticket)");
    return true;
  }

  void destroy(Ticket t) {
    Slot& slot = lookup(t);
    if (!slot.live) {
      throw std::invalid_argument("compqsim: ticket destroy: already destroyed");
    }
    slot.live = false;
    slot.recorded = false;
    slot.host_done = false;
    free_indices_.push_back(static_cast<std::uint32_t>((t.opaque >> 1) - 1));
    if (slot.kind == Kind::kEvent) {
      // 双条件之"事件完成":未完成(NotReady)的事件挂起,完成后经
      // sweep 回池;其它错误如实失败。
      const hipError_t state = hipEventQuery(slot.ev);
      if (state == hipSuccess) {
        event_pool_.push_back(slot.ev);
      } else if (state == hipErrorNotReady) {
        pending_recycle_.push_back(slot.ev);
      } else {
        hip_check(state, "hipEventQuery(ticket recycle)");
      }
      slot.ev = nullptr;
    }
  }

  // 完成 + 已销毁的事件回池(destroy/poll 路径顺带推进)。
  void sweep() {
    std::size_t write = 0;
    for (std::size_t i = 0; i < pending_recycle_.size(); ++i) {
      const hipError_t state = hipEventQuery(pending_recycle_[i]);
      if (state == hipSuccess) {
        event_pool_.push_back(pending_recycle_[i]);
      } else if (state == hipErrorNotReady) {
        pending_recycle_[write++] = pending_recycle_[i];
      } else {
        hip_check(state, "hipEventQuery(ticket recycle)");
      }
    }
    pending_recycle_.resize(write);
  }

  // Host 落点票据交付(下载池最终拷贝后调用)。
  void mark_host_done(Ticket t) {
    Slot& slot = lookup(t);
    if (slot.kind != Kind::kHostReady || !slot.live) {
      throw std::invalid_argument("compqsim: ticket host-done: not a live host ticket");
    }
    slot.host_done = true;
  }

  // 事件句柄(等待路径用;仅事件票据)。
  hipEvent_t event_handle(Ticket t) const {
    Slot& slot = lookup(t);
    if (slot.kind != Kind::kEvent) {
      throw std::invalid_argument("compqsim: ticket is not event-backed");
    }
    return slot.ev;
  }

  std::size_t live_count() const {
    std::size_t n = 0;
    for (const auto& slot : slots_) {
      if (slot.live) {
        ++n;
      }
    }
    return n;
  }

  // 排水末尾:全部事件已完成,未销毁的挂起事件可直接回池(票据仍存活,
    // 仅事件对象提前复用安全 —— 后续 record 前提是重新 create/record)。
  void recycle_all_completed() { sweep(); }

 private:
  struct Slot {
    Kind kind = Kind::kEvent;
    hipEvent_t ev = nullptr;
    bool live = false;
    bool recorded = false;
    bool host_done = false;
  };

  Slot& lookup(Ticket t) const {
    if (t.opaque == 0) {
      throw std::invalid_argument("compqsim: null ticket");
    }
    const std::uint64_t index = (t.opaque >> 1) - 1;
    const std::uint64_t kind_bits = t.opaque & 1;
    if (index >= slots_.size() ||
        static_cast<std::uint64_t>(slots_[index].kind) != kind_bits) {
      throw std::invalid_argument("compqsim: unknown ticket identity");
    }
    return const_cast<Slot&>(slots_[index]);
  }

  std::vector<Slot> slots_;
  std::vector<std::uint32_t> free_indices_;
  std::vector<hipEvent_t> event_pool_;
  std::vector<hipEvent_t> pending_recycle_;
};

// ---- pinned 上传池(ws 流;2 槽,事件即可复用)----
class UploadPool {
 public:
  UploadPool(std::uint64_t bytes, hipStream_t stream) : stream_(stream) {
    for (auto& slot : slots_) {
      slot.bytes = bytes;
      hip_check(hipHostMalloc(&slot.ptr, bytes, hipHostMallocDefault),
                "hipHostMalloc(upload staging)");
      hip_check(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming),
                "hipEventCreate(upload staging)");
    }
  }
  ~UploadPool() {
    for (auto& slot : slots_) {
      if (slot.ptr != nullptr) {
        static_cast<void>(hipEventSynchronize(slot.done));
        static_cast<void>(hipHostFree(slot.ptr));
      }
      if (slot.done != nullptr) {
        static_cast<void>(hipEventDestroy(slot.done));
      }
    }
  }
  UploadPool(const UploadPool&) = delete;
  UploadPool& operator=(const UploadPool&) = delete;

  std::uint64_t slot_bytes() const noexcept { return slots_[0].bytes; }

  // host → pinned → 异步 H2D。成功 = 源已拷入 pinned(原始 Host 载荷
  // 读取义务完成)+ H2D 已提交;无空闲槽(两槽 H2D 均未完成)返回
  // false —— 未消费源,同一源可原样重试。
  bool try_upload(const std::byte* host, std::uint64_t len, void* dev) {
    for (auto& slot : slots_) {
      if (slot.used) {
        const hipError_t state = hipEventQuery(slot.done);
        if (state != hipSuccess) {
          if (state != hipErrorNotReady) {
            hip_check(state, "hipEventQuery(upload staging)");
          }
          continue;
        }
      }
      if (len > slot.bytes) {
        throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
      }
      std::memcpy(slot.ptr, host, len);
      hip_check(hipMemcpyAsync(dev, slot.ptr, len, hipMemcpyHostToDevice, stream_),
                "hipMemcpyAsync(H2D)");
      hip_check(hipEventRecord(slot.done, stream_), "hipEventRecord(staging H2D)");
      slot.used = true;
      return true;
    }
    return false;
  }

 private:
  struct Slot {
    void* ptr = nullptr;
    hipEvent_t done = nullptr;
    std::uint64_t bytes = 0;
    bool used = false;  // 从未用过 = 可用(未记录事件 query 恒 NotReady)
  };
  Slot slots_[2];
  hipStream_t stream_ = nullptr;
};

// ---- pinned 下载池(票据槽;提交流任意;最终拷出后才复用)----
class DownloadPool {
 public:
  DownloadPool(std::uint64_t bytes, TicketPool& tickets) : tickets_(tickets) {
    for (auto& slot : slots_) {
      slot.bytes = bytes;
      hip_check(hipHostMalloc(&slot.ptr, bytes, hipHostMallocDefault),
                "hipHostMalloc(download staging)");
      hip_check(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming),
                "hipEventCreate(download staging)");
    }
  }
  ~DownloadPool() {
    for (auto& slot : slots_) {
      if (slot.ptr != nullptr) {
        static_cast<void>(hipEventSynchronize(slot.done));
        static_cast<void>(hipHostFree(slot.ptr));
      }
      if (slot.done != nullptr) {
        static_cast<void>(hipEventDestroy(slot.done));
      }
    }
  }
  DownloadPool(const DownloadPool&) = delete;
  DownloadPool& operator=(const DownloadPool&) = delete;

  // 提交设备→pinned 的 D2H(提交流 = persist 来源通道);ready 票据以
  // 最终 pinned→host 拷贝为完成点。全忙时强制排干最旧(有界:槽位
  // 数量级)。host_dst 须存活至交付。
  void submit(hipStream_t stream, const void* dev, std::byte* host_dst,
              std::uint64_t len, Ticket ready) {
    Slot* slot = nullptr;
    for (auto& candidate : slots_) {
      if (!candidate.busy) {
        slot = &candidate;
        break;
      }
    }
    if (slot == nullptr) {
      // 全忙:排干生成号最小(最旧)者 —— 有界等待。
      Slot* oldest = &slots_[0];
      for (auto& candidate : slots_) {
        if (candidate.gen < oldest->gen) {
          oldest = &candidate;
        }
      }
      hip_check(hipEventSynchronize(oldest->done), "hipEventSynchronize(staging drain)");
      deliver(*oldest);
      slot = oldest;
    }
    if (len > slot->bytes) {
      throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
    }
    hip_check(hipMemcpyAsync(slot->ptr, dev, len, hipMemcpyDeviceToHost, stream),
              "hipMemcpyAsync(D2H)");
    hip_check(hipEventRecord(slot->done, stream), "hipEventRecord(staging D2H)");
    slot->busy = true;
    slot->gen = ++gen_;
    slot->host = host_dst;
    slot->len = len;
    slot->ready = ready;
  }

  // 推进全部在途下载:事件完成 → 最终拷贝 → ready 票据交付 → 槽空闲。
  void poll_all() {
    for (auto& slot : slots_) {
      if (!slot.busy) {
        continue;
      }
      const hipError_t state = hipEventQuery(slot.done);
      if (state == hipErrorNotReady) {
        continue;
      }
      hip_check(state, "hipEventQuery(staging D2H)");
      deliver(slot);
    }
  }

  bool any_busy() const {
    for (const auto& slot : slots_) {
      if (slot.busy) {
        return true;
      }
    }
    return false;
  }

 private:
  struct Slot {
    void* ptr = nullptr;
    hipEvent_t done = nullptr;
    std::uint64_t bytes = 0;
    bool busy = false;
    std::uint64_t gen = 0;  // 提交生成号(排干最旧用)
    std::byte* host = nullptr;
    std::uint64_t len = 0;
    Ticket ready{};
  };

  void deliver(Slot& slot) {
    std::memcpy(slot.host, slot.ptr, slot.len);
    slot.busy = false;
    if (slot.ready.valid()) {
      tickets_.mark_host_done(slot.ready);
    }
  }

  Slot slots_[kDownloadSlots];
  std::uint64_t gen_ = 0;
  TicketPool& tickets_;
};

// codec 常驻设备 scratch 的保守估计(先判后分配;账本以实例实际值为准):
// 扫描器(固定小量 + 归约中间产物)+ 压缩三数组(偏移/标志,按块容量
// 上界的元素数)+ 对齐/读回余量。
std::uint64_t codec_scratch_estimate(std::uint32_t block_qubits) {
  const std::uint64_t nb_ele = (std::uint64_t{1} << block_qubits) * 2;
  const std::uint64_t offsets = ((nb_ele + 32767) / 32768 + 2) * 4 * 3;
  return offsets + (64u << 10);
}

class HipExecutionContext : public ExecutionContext {
 public:
  HipExecutionContext(const Options& options, const ExecutionPlan& plan, int lanes)
      : options_(options), lane_count_(lanes) {
    options_.validate();
    if (options_.codec == codec::kCodecHipSZp && !kHipSZpBuilt) {
      throw std::runtime_error(
          "compqsim: hipszp codec not built in this binary "
          "(COMPQSIM_WITH_HIPSZP=OFF)");
    }
    last_block_shift_ = plan.layout.block_qubits + 4;
    layout_b_ = plan.layout.block_qubits;

    // 工作集位宽 = max(b, max over stages(b + |inner|))。
    std::uint32_t ws_qubits = plan.layout.block_qubits;
    for (const Stage& st : plan.stages) {
      ws_qubits = std::max(ws_qubits,
                           plan.layout.block_qubits +
                               static_cast<std::uint32_t>(st.inner.size()));
    }
    ws_qubits_ = ws_qubits;
    ws_amplitudes_ = std::uint64_t{1} << ws_qubits;
    ws_valid_amplitudes_ = ws_amplitudes_;  // 初始全量;Stage 边界收紧
    if ((ws_amplitudes_ << 4) < ws_amplitudes_) {  // ×16 溢出检查
      throw std::invalid_argument("compqsim: workspace byte size overflows");
    }
    const bool lossy = options_.codec == codec::kCodecHipSZp;
    const std::uint64_t codec_io_bytes =
        lossy ? codec::max_encoded_bytes(codec::kCodecHipSZp, plan.layout.block_qubits)
              : 0;

    hip_check(hipInit(0), "hipInit");
    int device_count = 0;
    hip_check(hipGetDeviceCount(&device_count), "hipGetDeviceCount");
    if (options_.device_id >= device_count) {
      throw std::invalid_argument("compqsim: Options::device_id " +
                                  std::to_string(options_.device_id) +
                                  " out of range (found " + std::to_string(device_count) +
                                  " devices)");
    }
    hip_check(hipSetDevice(options_.device_id), "hipSetDevice");
    hipDeviceProp_t props{};
    hip_check(hipGetDeviceProperties(&props, options_.device_id),
              "hipGetDeviceProperties");
    device_name_ = props.name;

    // 设备预算:需求 = 工作集 + 解码 IO + 每通道 IO + 全部 codec scratch
    // 估计 + 固定开销;先判后分配。来源 = min(用户预算, 空闲 − 保留余量)。
    const std::uint64_t codec_instances =
        lossy ? static_cast<std::uint64_t>(1 + lane_count_) : 0;
    const std::uint64_t required =
        (ws_amplitudes_ << 4) +
        static_cast<std::uint64_t>(1 + lane_count_) * codec_io_bytes +
        codec_instances * codec_scratch_estimate(plan.layout.block_qubits) +
        (4u << 20);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    hip_check(hipMemGetInfo(&free_bytes, &total_bytes), "hipMemGetInfo");
    const std::uint64_t reserve =
        std::max<std::uint64_t>(64u << 20, total_bytes / 20);
    const std::uint64_t available =
        free_bytes > reserve ? static_cast<std::uint64_t>(free_bytes) - reserve : 0;
    std::uint64_t budget = available;
    if (options_.device_memory_budget_mb != 0) {
      budget = std::min<std::uint64_t>(budget, options_.device_memory_budget_mb << 20);
    }
    if (required > budget) {
      throw std::invalid_argument(
          "compqsim: device memory budget exceeded: required " +
          std::to_string(required >> 20) + " MiB (workspace " +
          std::to_string((ws_amplitudes_ << 4) >> 20) + " MiB + io " +
          std::to_string(((1 + lane_count_) * codec_io_bytes) >> 20) + " MiB + scratch " +
          std::to_string((codec_instances *
                          codec_scratch_estimate(plan.layout.block_qubits)) >> 20) +
          " MiB), available " + std::to_string(budget >> 20) + " MiB on device " +
          device_name_);
    }

    hip_check(hipStreamCreate(&stream_), "hipStreamCreate(ws)");
    for (int l = 0; l < lane_count_; ++l) {
      hip_check(hipStreamCreate(&lane_stream_[l]), "hipStreamCreate(lane)");
    }
    // codec 实现(隔离缝:hipSZp 内核/scratch/守护细节全在 src/codec);
    // raw → nullptr。设备能力接入 MemoryManager;执行资源进同一账本。
    memory::MemoryManager::instance().attach_device_allocator(
        options_.device_id, memory::create_device_allocator(options_.device_id));
    ledger_key_ = "exec:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
#if COMPQSIM_HIPSZP
    if (lossy) {
      codec_ws_ = codec::create_device_codec(options_.codec, stream_);
      for (int l = 0; l < lane_count_; ++l) {
        codec_lane_[l] = codec::create_device_codec(options_.codec, lane_stream_[l]);
      }
    }
#endif
    hip_check(hipMalloc(&workspace_, ws_amplitudes_ << 4), "hipMalloc(workspace)");
    if (codec_io_bytes > 0) {
      hip_check(hipMalloc(&decode_io_, codec_io_bytes), "hipMalloc(decode io)");
      decode_capacity_ = codec_io_bytes;
      for (int l = 0; l < lane_count_; ++l) {
        hip_check(hipMalloc(&lane_io_[l], codec_io_bytes), "hipMalloc(lane io)");
        lane_io_capacity_ = codec_io_bytes;
      }
    }
    // staging 需同时容纳最大 raw 块字节(回退/恒等路径)与编码上界。
    const std::uint64_t raw_block_bytes =
        (std::uint64_t{1} << plan.layout.block_qubits) * 16;
    const std::uint64_t staging_bytes =
        std::max<std::uint64_t>(std::max<std::uint64_t>(16, raw_block_bytes),
                                codec_io_bytes);
    upload_ = std::make_unique<UploadPool>(staging_bytes, stream_);
    download_ = std::make_unique<DownloadPool>(staging_bytes, tickets_);
    report_ledger();

    // 计时窗口事件必须带计时能力(仅统计构建创建)。
    if constexpr (kProfiling) {
      hip_check(hipEventCreate(&device_start_), "hipEventCreate(device start)");
      hip_check(hipEventCreate(&device_end_), "hipEventCreate(device end)");
    }
  }

  ~HipExecutionContext() override {
    upload_.reset();
    download_.reset();
    for (int l = 0; l < lane_count_; ++l) {
      codec_lane_[l] = nullptr;
    }
    codec_ws_ = nullptr;
    memory::MemoryManager::instance().note_external_device_usage(
        options_.device_id, ledger_key_, 0);
    memory::MemoryManager::instance().note_external_host_usage(ledger_key_, 0);
    if (workspace_ != nullptr) {
      static_cast<void>(hipFree(workspace_));
    }
    if (decode_io_ != nullptr) {
      static_cast<void>(hipFree(decode_io_));
    }
    for (int l = 0; l < lane_count_; ++l) {
      if (lane_io_[l] != nullptr) {
        static_cast<void>(hipFree(lane_io_[l]));
      }
      if (lane_stream_[l] != nullptr) {
        static_cast<void>(hipStreamDestroy(lane_stream_[l]));
      }
    }
    if (stream_ != nullptr) {
      static_cast<void>(hipStreamDestroy(stream_));
    }
    if constexpr (kProfiling) {
      if (device_start_ != nullptr) {
        static_cast<void>(hipEventDestroy(device_start_));
      }
      if (device_end_ != nullptr) {
        static_cast<void>(hipEventDestroy(device_end_));
      }
    }
  }

  HipExecutionContext(const HipExecutionContext&) = delete;
  HipExecutionContext& operator=(const HipExecutionContext&) = delete;

  std::uint64_t workspace_amplitudes() const override { return ws_amplitudes_; }
  const void* workspace_handle() const override { return workspace_; }
  int lane_count() const override { return lane_count_; }
  std::uint64_t upload_slot_bytes() const override {
    return upload_ ? upload_->slot_bytes() : 0;
  }

  // ---- 票据 ----
  Ticket ticket_create() override {
    return tickets_.create(TicketPool::Kind::kEvent);
  }
  void ticket_record_on_ws(Ticket t) override { tickets_.record(t, stream_); }
  void ticket_record_on_lane(int lane, Ticket t) override {
    tickets_.record(t, lane_stream(lane));
  }
  bool ticket_recorded(Ticket t) const override { return tickets_.recorded(t); }
  bool ticket_done(Ticket t) override { return tickets_.done(t); }
  void ticket_destroy(Ticket t) override { tickets_.destroy(t); }
  void ws_wait_ticket(Ticket t) override {
    if (!tickets_.recorded(t)) {
      throw std::invalid_argument(
          "compqsim: ws_wait_ticket: ticket not recorded (HIP would no-op)");
    }
    hip_check(hipStreamWaitEvent(stream_, event_of(t), 0), "hipStreamWaitEvent(ws)");
  }
  void lane_wait_ticket(int lane, Ticket t) override {
    if (!tickets_.recorded(t)) {
      throw std::invalid_argument(
          "compqsim: lane_wait_ticket: ticket not recorded (HIP would no-op)");
    }
    hip_check(hipStreamWaitEvent(lane_stream(lane), event_of(t), 0),
              "hipStreamWaitEvent(lane)");
  }

  // ---- ws 流 ----
  bool try_upload_block(std::uint64_t rank, const codec::BlockMeta& meta,
                        const std::byte* payload, std::uint64_t len) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* dst = upload_target(rank, meta, len);
    const bool ok = upload_->try_upload(payload, len, dst);
    if (ok) {
      if constexpr (kProfiling) {
        stats_.bytes_h2d += len;
        host_submit_ms += submit_span_ms(t0);
      }
    }
    return ok;
  }

  void upload_block_device(std::uint64_t rank, const codec::BlockMeta& meta,
                           const void* device_payload, std::uint64_t len) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* dst = upload_target(rank, meta, len);
    hip_check(hipMemcpyAsync(dst, device_payload, len, hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D upload)");
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;  // 设备内搬运计入上传口径(来源为持久载荷)
      host_submit_ms += submit_span_ms(t0);
    }
  }

  void zero_workspace_slot(std::uint64_t rank, std::uint32_t block_qubits) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const std::uint64_t bytes = (std::uint64_t{1} << block_qubits) * 16;
    hip_check(hipMemsetAsync(slot_ptr(rank), 0, bytes, stream_),
              "hipMemsetAsync(zero slot)");
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
  }

  void set_valid_range(std::uint64_t amplitudes) override {
    ws_valid_amplitudes_ = amplitudes == 0 ? ws_amplitudes_ : amplitudes;
  }

  void decode_block(std::uint64_t rank, const codec::BlockMeta& meta) override {
    if (meta.codec == codec::kCodecRaw) {
      return;  // 恒等解码:上传已直达工作集槽位
    }
#if COMPQSIM_HIPSZP
    if (meta.codec != codec::kCodecHipSZp || codec_ws_ == nullptr) {
      throw std::runtime_error("compqsim: unknown block codec \"" + meta.codec + "\"");
    }
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    codec_ws_->decode(slot_ptr(rank), decode_io_, meta);
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
#else
    static_cast<void>(rank);
    throw std::runtime_error("compqsim: codec \"" + meta.codec +
                             "\" not built in this binary (COMPQSIM_WITH_HIPSZP=OFF)");
#endif
  }

  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const std::uint64_t dim = std::uint64_t{1} << ws_qubits;
    backend::hip::apply_gates(static_cast<double2*>(workspace_), dim, gates, count,
                              stream_);
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
  }

  void scale_working_set(std::complex<double> factor) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const double2 f = make_double2(factor.real(), factor.imag());
    const std::uint64_t dim = ws_valid_amplitudes_;  // 仅有效范围
    const std::uint64_t blocks = std::max<std::uint64_t>(1, dim / (2 * kStagingThreads));
    hipLaunchKernelGGL(scale_working_set_kernel, dim3(static_cast<unsigned>(blocks)),
                       dim3(kStagingThreads), 0, stream_,
                       static_cast<double2*>(workspace_), dim, f);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("compqsim: HIP scale kernel launch failed: ") +
                               hipGetErrorString(err));
    }
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
  }

  // ---- 编码通道 ----
  void lane_begin_encode(int lane, std::uint64_t rank, std::uint32_t block_qubits,
                         const codec::CodecParams& requested) override {
    [[maybe_unused]] const auto t0 = profile_now();
    LaneTask& task = lane_task(lane);
    if (task.phase != LaneTask::Ph::kNone) {
      throw std::invalid_argument("compqsim: lane_begin_encode: lane " +
                                  std::to_string(lane) + " already has a task");
    }
    ensure_lane_window(lane);
    task.rank = rank;
    task.block_qubits = block_qubits;
    task.requested = requested;
    task.token = ++lane_token_[lane];
    lane_result_consumed_[lane] = false;
    if (codec_lane_[lane] == nullptr) {
      if (std::holds_alternative<codec::HipSZpParams>(requested)) {
        throw std::runtime_error("compqsim: hipszp codec not built in this binary "
                                 "(COMPQSIM_WITH_HIPSZP=OFF)");
      }
      task.phase = LaneTask::Ph::kRawReady;
      if constexpr (kProfiling) {
        stats_.encode_calls_raw++;
        host_submit_ms += submit_span_ms(t0);
      }
      return;
    }
    task.phase = LaneTask::Ph::kGuardPending;
    codec_lane_[lane]->begin_guard(slot_ptr(rank), std::uint64_t{1} << block_qubits);
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
  }

  bool lane_poll_encode(int lane, EncodedResult& out) override {
    LaneTask& task = lane_task(lane);
    if (task.phase == LaneTask::Ph::kNone) {
      throw std::invalid_argument("compqsim: lane_poll_encode: no task on lane " +
                                  std::to_string(lane));
    }
    if (task.phase == LaneTask::Ph::kGuardPending) {
      codec::MaxAbsResult guard;
      if (!codec_lane_[lane]->poll_guard(guard)) {
        return false;  // 守护结果未就绪(不阻塞)
      }
      if (guard.nonfinite) {
        task.phase = LaneTask::Ph::kNone;
        throw std::runtime_error(
            "compqsim: non-finite amplitude in working set; simulation failed");
      }
      auto* req = std::get_if<codec::HipSZpParams>(&task.requested);
      if (req == nullptr) {
        task.phase = LaneTask::Ph::kNone;
        throw std::runtime_error("compqsim: hipszp encode requires hipszp params");
      }
      // rel 模式按块解析实际绝对界并回填;之后的解码只看解析后的值。
      codec_lane_[lane]->resolve_params(task.requested, guard.max_abs);
      if (!codec_lane_[lane]->quantization_safe(guard.max_abs, req->error_bound)) {
        // 有限但超支持域:Raw 回退(长度即块字节,来源 = 工作集槽位)。
        task.phase = LaneTask::Ph::kRawReady;
        if constexpr (kProfiling) {
          stats_.raw_fallbacks++;
        }
        return lane_poll_encode(lane, out);
      }
      if (guard.max_abs == 0.0) {
        // 零证书输出:guard 是该槽唯一的读者,产出即终态 —— 无 persist
        // 义务、无在途状态;槽位范围票据由引擎随后在本通道记录。
        out.meta = codec::make_zero_meta(
            codec::kCodecHipSZp, task.requested,
            static_cast<std::uint32_t>(std::uint64_t{1} << task.block_qubits));
        out.length = 0;
        out.lane = lane;
        out.ws_rank = task.rank;
        out.from_encoded_io = false;
        out.token = task.token;
        lane_result_consumed_[lane] = true;  // 产出即消费(终态)
        task.phase = LaneTask::Ph::kNone;
        if constexpr (kProfiling) {
          stats_.encode_calls_hipszp++;
        }
        return true;
      }
      const std::size_t nb_ele =
          static_cast<std::size_t>(std::uint64_t{1} << task.block_qubits) * 2;
      {
        [[maybe_unused]] const auto t0 = profile_now();
        codec_lane_[lane]->begin_compress(slot_ptr(task.rank), lane_io_[lane], nb_ele,
                                          req->error_bound);
        if constexpr (kProfiling) {
          host_submit_ms += submit_span_ms(t0);
        }
      }
      task.phase = LaneTask::Ph::kCompressPending;
      return false;
    }
    if (task.phase == LaneTask::Ph::kCompressPending) {
      std::size_t cmp_size = 0;
      const std::size_t nb_ele =
          static_cast<std::size_t>(std::uint64_t{1} << task.block_qubits) * 2;
      if (!codec_lane_[lane]->poll_compress(&cmp_size, nb_ele)) {
        return false;  // 编码长度未就绪
      }
      const std::uint64_t block_bytes = (std::uint64_t{1} << task.block_qubits) * 16;
      if (static_cast<std::uint64_t>(cmp_size) >= block_bytes) {
        // 压缩膨胀回退:Raw(长度即块字节)。编码缓冲读取义务已随本通道
        // 流序结束(下次任务同通道串行),来源转工作集槽位。
        task.phase = LaneTask::Ph::kRawReady;
        if constexpr (kProfiling) {
          stats_.raw_fallbacks++;
        }
        return lane_poll_encode(lane, out);
      }
      out.meta.codec = codec::kCodecHipSZp;
      out.meta.format_version = codec::kFormatVersion;
      out.meta.amplitude_count =
          static_cast<std::uint32_t>(std::uint64_t{1} << task.block_qubits);
      out.meta.payload_len = static_cast<std::uint32_t>(cmp_size);
      out.meta.params = task.requested;
      out.length = cmp_size;
      out.lane = lane;
      out.ws_rank = task.rank;
      out.from_encoded_io = true;  // 载荷来源 = 本通道编码缓冲(所有权)
      out.token = task.token;
      task.phase = LaneTask::Ph::kNone;
      if constexpr (kProfiling) {
        stats_.encode_calls_hipszp++;
      }
      return true;
    }
    if (task.phase == LaneTask::Ph::kRawReady) {
      out.meta.codec = codec::kCodecRaw;
      out.meta.format_version = codec::kFormatVersion;
      out.meta.amplitude_count =
          static_cast<std::uint32_t>(std::uint64_t{1} << task.block_qubits);
      out.meta.payload_len = out.meta.amplitude_count * 16;
      out.meta.params = codec::RawParams{};
      out.length = out.meta.payload_len;
      out.lane = lane;
      out.ws_rank = task.rank;
      out.from_encoded_io = false;
      out.token = task.token;
      task.phase = LaneTask::Ph::kNone;
      return true;
    }
    return false;
  }

  Ticket lane_persist_host(int lane, const EncodedResult& result, std::byte* host_dst,
                           std::uint64_t cap, Ticket* range_out) override {
    [[maybe_unused]] const auto t0 = profile_now();
    validate_persist(lane, result, cap);
    const void* src = persist_source(lane, result);
    Ticket ready = tickets_.create(TicketPool::Kind::kHostReady);
    download_->submit(lane_stream(lane), src, host_dst, result.length, ready);
    record_range(lane, range_out);
    consume_result(lane);
    if constexpr (kProfiling) {
      stats_.bytes_d2h += result.length;
      host_submit_ms += submit_span_ms(t0);
    }
    return ready;
  }

  Ticket lane_persist_device(int lane, const EncodedResult& result, void* device_dst,
                             std::uint64_t cap, Ticket* range_out) override {
    [[maybe_unused]] const auto t0 = profile_now();
    validate_persist(lane, result, cap);
    const void* src = persist_source(lane, result);
    hip_check(hipMemcpyAsync(device_dst, src, result.length, hipMemcpyDeviceToDevice,
                             lane_stream(lane)),
              "hipMemcpyAsync(D2D persist)");
    Ticket ready = tickets_.create(TicketPool::Kind::kEvent);
    tickets_.record(ready, lane_stream(lane));
    record_range(lane, range_out);
    consume_result(lane);
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
    return ready;
  }

  bool poll_persists() override {
    download_->poll_all();
    tickets_.sweep();
    return download_->any_busy();
  }

  // ---- 同步薄封装(初始化/查询等安全点;同一套异步操作推进至完成)----
  void upload_block(std::uint64_t rank, const codec::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    SpinBackoff backoff;
    while (!try_upload_block(rank, meta, payload, len)) {
      backoff.pause();
    }
  }

  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                             const codec::CodecParams& requested) override {
    if (lane_count_ == 0) {
      throw std::runtime_error("compqsim: encode_block: context has no encode lanes");
    }
    // ws → 通道依赖(通道读取须晚于 ws 已提交写入),随后推进至就绪。
    Ticket dep = tickets_.create(TicketPool::Kind::kEvent);
    tickets_.record(dep, stream_);
    lane_wait_ticket(0, dep);
    tickets_.destroy(dep);
    lane_begin_encode(0, rank, block_qubits, requested);
    EncodedResult out;
    SpinBackoff backoff;
    while (!lane_poll_encode(0, out)) {
      backoff.pause();
    }
    return out;
  }

  void persist(const EncodedResult& result, std::byte* dst, std::uint64_t cap) override {
    Ticket ready = lane_persist_host(result.lane, result, dst, cap, nullptr);
    SpinBackoff backoff;
    while (!tickets_.done(ready)) {
      download_->poll_all();
      if (tickets_.done(ready)) {
        break;
      }
      backoff.pause();
    }
    tickets_.destroy(ready);
  }

  void persist_to_device(const EncodedResult& result, void* device_dst,
                         std::uint64_t cap) override {
    Ticket ready = lane_persist_device(result.lane, result, device_dst, cap, nullptr);
    SpinBackoff backoff;
    while (!tickets_.done(ready)) {
      backoff.pause();
    }
    tickets_.destroy(ready);
  }

  void read_workspace(std::byte* out, std::uint64_t bytes) override {
    [[maybe_unused]] const auto t0 = profile_now();
    Ticket ready = tickets_.create(TicketPool::Kind::kHostReady);
    download_->submit(stream_, workspace_, out, bytes, ready);
    SpinBackoff backoff;
    while (!tickets_.done(ready)) {
      download_->poll_all();
      if (tickets_.done(ready)) {
        break;
      }
      backoff.pause();
    }
    tickets_.destroy(ready);
    if constexpr (kProfiling) {
      stats_.bytes_d2h += bytes;
      host_submit_ms += submit_span_ms(t0);
    }
  }

  void drain() override {
    if constexpr (kProfiling) {
      if (device_window_open_) {
        hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
        hip_check(hipEventSynchronize(device_end_), "hipEventSynchronize(device end)");
        float elapsed_ms = 0.0f;
        hip_check(hipEventElapsedTime(&elapsed_ms, device_start_, device_end_),
                  "hipEventElapsedTime");
        stats_.device_ms += static_cast<double>(elapsed_ms);
        for (int l = 0; l < lane_count_; ++l) {
          if (!lane_window_open_[l]) {
            continue;
          }
          hip_check(hipEventRecord(device_end_, lane_stream_[l]),
                    "hipEventRecord(device end lane)");
          hip_check(hipEventSynchronize(device_end_),
                    "hipEventSynchronize(device end lane)");
          float lane_ms = 0.0f;
          hip_check(hipEventElapsedTime(&lane_ms, device_start_, device_end_),
                    "hipEventElapsedTime");
          if (static_cast<double>(lane_ms) > static_cast<double>(elapsed_ms)) {
            stats_.device_ms += static_cast<double>(lane_ms) - static_cast<double>(elapsed_ms);
          }
          lane_window_open_[l] = false;
        }
        device_window_open_ = false;
      }
    }
    // 流同步是功能本体(staging/编码缓冲生命周期),与统计开关无关。
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize(ws)");
    for (int l = 0; l < lane_count_; ++l) {
      hip_check(hipStreamSynchronize(lane_stream_[l]), "hipStreamSynchronize(lane)");
    }
    while (download_->any_busy()) {
      download_->poll_all();
    }
    tickets_.sweep();
    if constexpr (kProfiling) {
      stats_.host_submit_ms = host_submit_ms;
    }
  }

  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }
  std::size_t live_ticket_count() const override { return tickets_.live_count(); }

 private:
  struct LaneTask {
    enum class Ph : std::uint8_t { kNone = 0, kRawReady, kGuardPending, kCompressPending };
    Ph phase = Ph::kNone;
    std::uint64_t rank = 0;
    std::uint32_t block_qubits = 0;
    codec::CodecParams requested;
    std::uint64_t token = 0;
  };

  hipStream_t lane_stream(int lane) const {
    if (lane < 0 || lane >= lane_count_) {
      throw std::invalid_argument("compqsim: lane " + std::to_string(lane) +
                                  " out of range (lane_count=" +
                                  std::to_string(lane_count_) + ")");
    }
    return lane_stream_[lane];
  }

  LaneTask& lane_task(int lane) {
    if (lane < 0 || lane >= lane_count_) {
      throw std::invalid_argument("compqsim: lane " + std::to_string(lane) +
                                  " out of range");
    }
    return lane_tasks_[lane];
  }

  hipEvent_t event_of(Ticket t) const {
    // 仅事件票据可被等待(Host 落点票据无等待语义)。
    if ((t.opaque & 1) != 0) {
      throw std::invalid_argument("compqsim: cannot wait on a host-delivery ticket");
    }
    return tickets_.event_handle(t);
  }

  // 上传目标:Raw → 工作集槽位(恒等解码直达);有损 codec → 解码 IO
  // 缓冲(随后 decode_block 物化到槽位)。
  void* upload_target(std::uint64_t rank, const codec::BlockMeta& meta,
                      std::uint64_t len) {
    if (meta.codec == codec::kCodecRaw) {
      return slot_ptr(rank);
    }
    if (meta.codec == codec::kCodecHipSZp) {
      if (decode_io_ == nullptr) {
        throw std::runtime_error("compqsim: codec \"" + meta.codec +
                                 "\" not built in this binary (COMPQSIM_WITH_HIPSZP=OFF)");
      }
      if (len > decode_capacity_) {
        throw std::invalid_argument("compqsim: encoded payload exceeds decode io");
      }
      return decode_io_;
    }
    throw std::runtime_error("compqsim: unknown block codec \"" + meta.codec + "\"");
  }

  void validate_persist(int lane, const EncodedResult& result, std::uint64_t cap) {
    if (lane < 0 || lane >= lane_count_) {
      throw std::invalid_argument("compqsim: persist: lane out of range");
    }
    if (result.token == 0 || result.token != lane_token_[lane] ||
        lane_result_consumed_[lane]) {
      throw std::invalid_argument(
          "compqsim: persist: encoded result is stale or already consumed");
    }
    if (result.lane != lane) {
      throw std::invalid_argument(
          "compqsim: persist: result belongs to lane " + std::to_string(result.lane) +
          ", submitted on lane " + std::to_string(lane));
    }
    if (cap < result.length) {
      throw std::invalid_argument("compqsim: persist capacity " + std::to_string(cap) +
                                  " < encoded length " + std::to_string(result.length));
    }
  }

  const void* persist_source(int lane, const EncodedResult& result) const {
    if (result.from_encoded_io) {
      if (lane_io_[lane] == nullptr) {
        throw std::runtime_error("compqsim: persist: lane has no encoded io (raw codec)");
      }
      return lane_io_[lane];  // 通道编码缓冲(所有权:persist 固定在本通道)
    }
    return slot_ptr(result.ws_rank);  // 工作集槽位(raw 恒等/回退)
  }

  // 范围票据:读取义务已提交后在同通道记录(后继等待即在设备时间线上
  // 严格晚于读取完成)。
  void record_range(int lane, Ticket* range_out) {
    if (range_out == nullptr) {
      return;
    }
    *range_out = tickets_.create(TicketPool::Kind::kEvent);
    tickets_.record(*range_out, lane_stream(lane));
  }

  void consume_result(int lane) { lane_result_consumed_[lane] = true; }

  void* slot_ptr(std::uint64_t rank) const {
    const std::uint64_t slot_bytes = std::uint64_t{1} << last_block_shift_;
    const std::uint64_t max_rank = (ws_amplitudes_ << 4) / slot_bytes;
    if (rank >= max_rank) {
      throw std::invalid_argument("compqsim: workspace slot rank " +
                                  std::to_string(rank) + " out of range (" +
                                  std::to_string(max_rank) + " slots)");
    }
    return static_cast<std::byte*>(workspace_) + rank * slot_bytes;
  }

  // 执行资源账本:设备(工作集 + 解码 IO + 每通道 IO + 全部 codec 实际
  // scratch);Host pinned(上传 2 槽 + 下载槽)。查询上下文同一账本。
  void report_ledger() {
    std::uint64_t device_bytes = (ws_amplitudes_ << 4) + decode_capacity_ +
                                 static_cast<std::uint64_t>(lane_count_) *
                                     lane_io_capacity_;
    if (codec_ws_) {
      device_bytes += codec_ws_->device_scratch_bytes();
    }
    for (int l = 0; l < lane_count_; ++l) {
      if (codec_lane_[l]) {
        device_bytes += codec_lane_[l]->device_scratch_bytes();
      }
    }
    const std::uint64_t staging_slots = 2 + kDownloadSlots;
    memory::MemoryManager::instance().note_external_device_usage(
        options_.device_id, ledger_key_, device_bytes);
    memory::MemoryManager::instance().note_external_host_usage(
        ledger_key_, upload_ ? staging_slots * upload_->slot_bytes() : 0);
  }

  void ensure_device_window() {
    if constexpr (kProfiling) {
      if (!device_window_open_) {
        hip_check(hipEventRecord(device_start_, stream_), "hipEventRecord(device start)");
        device_window_open_ = true;
      }
    }
  }

  void ensure_lane_window(int lane) {
    if constexpr (kProfiling) {
      ensure_device_window();
      if (!lane_window_open_[lane]) {
        hip_check(hipEventRecord(device_start_, lane_stream_[lane]),
                  "hipEventRecord(device start lane)");
        lane_window_open_[lane] = true;
      }
    }
  }

  Options options_;
  RunStats stats_;
  int lane_count_ = 0;
  std::unique_ptr<codec::DeviceCodec> codec_ws_;      // 解码(ws 流;raw = null)
  std::unique_ptr<codec::DeviceCodec> codec_lane_[kMaxLanes];  // 编码通道独占
  std::uint32_t layout_b_ = 0;
  std::string device_name_;
  std::uint32_t ws_qubits_ = 0;
  std::uint64_t ws_amplitudes_ = 0;
  std::uint64_t last_block_shift_ = 0;  // rank 槽位字节移位(b + 4)
  double host_submit_ms = 0.0;
  bool device_window_open_ = false;
  bool lane_window_open_[kMaxLanes] = {false, false};

  TicketPool tickets_;
  std::unique_ptr<UploadPool> upload_;
  std::unique_ptr<DownloadPool> download_;
  hipStream_t stream_ = nullptr;                    // ws 流(qD=1)
  hipStream_t lane_stream_[kMaxLanes] = {nullptr, nullptr};
  LaneTask lane_tasks_[kMaxLanes];
  std::uint64_t lane_token_[kMaxLanes] = {0, 0};        // 通道作用域消费身份
  bool lane_result_consumed_[kMaxLanes] = {false, false};
  void* workspace_ = nullptr;
  void* decode_io_ = nullptr;        // ws 解码 IO(有损输入上传落点)
  std::uint64_t decode_capacity_ = 0;
  void* lane_io_[kMaxLanes] = {nullptr, nullptr};  // 通道编码输出缓冲
  std::uint64_t lane_io_capacity_ = 0;
  std::uint64_t ws_valid_amplitudes_ = 0;  // 有效工作集范围(0 = 全量)
  std::string ledger_key_;           // 账本登记键(执行资源进同一账本)
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
};

}  // namespace

std::unique_ptr<ExecutionContext> create_execution_context(const Options& options,
                                                            const ExecutionPlan& plan) {
  return std::make_unique<HipExecutionContext>(options, plan, kMaxLanes);
}

std::unique_ptr<ExecutionContext> create_query_context(const Options& options,
                                                        const StateLayout& layout) {
  // 查询用最小上下文:工作集 = 单块、0 编码通道(合成空 Stage 计划)。
  ExecutionPlan single_block;
  single_block.layout = layout;
  return std::make_unique<HipExecutionContext>(options, single_block, 0);
}

}  // namespace compqsim
