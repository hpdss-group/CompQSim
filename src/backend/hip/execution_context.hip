// ExecutionContext 的 HIP 实现:单槽位阶段的唯一资源所有者。
//
// 资源:设备置位 + 单 Stream + 工作集缓冲(计划最大位宽一次分配)
// + 有界双缓冲 pinned staging(H2D/D2H 各 2 槽,事件保护复用)。
// Raw 编解码为恒等实现(载荷即工作集字节,零额外设备操作与缓冲);
// hipSZ 设备编解码在 D3 接入(本文件按 meta 分派)。
//
// 设备预算 = 工作集 + 编码 IO 设备缓冲 + Codec 设备临时;
// 来源 = min(device_memory_budget_mb, 当前空闲 − 保留余量),
// 保留余量 = max(64 MiB, 总显存 5%);超限抛 std::invalid_argument 并列明细。
#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/hip/executor.hpp"
#include "compression/block_format.hpp"

namespace compqsim {
namespace {

constexpr unsigned kStagingThreads = 256;

// COMPQSIM_WITH_HIPSZ 是否把 hipSZ 适配编入本二进制(CMake 注入)。
#if COMPQSIM_HIPSZ
constexpr bool kHipSZBuilt = true;
#else
constexpr bool kHipSZBuilt = false;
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

class PinnedStaging {
 public:
  PinnedStaging(std::uint64_t bytes, hipStream_t stream) : stream_(stream) {
    slots_[0].bytes = bytes;
    slots_[1].bytes = bytes;
    for (auto& slot : slots_) {
      hip_check(hipHostMalloc(&slot.ptr, bytes, hipHostMallocDefault),
                "hipHostMalloc(staging)");
      hip_check(hipEventCreateWithFlags(&slot.done, hipEventDisableTiming),
                "hipEventCreate(staging)");
    }
  }
  ~PinnedStaging() {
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
  PinnedStaging(const PinnedStaging&) = delete;
  PinnedStaging& operator=(const PinnedStaging&) = delete;

  // host → pinned → 异步 H2D。复用槽位前等待其事件(有界,无悬挂写)。
  void upload_async(const std::byte* host, std::uint64_t len, void* dev) {
    Slot& slot = next();
    hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging)");
    if (len > slot.bytes) {
      throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
    }
    std::memcpy(slot.ptr, host, len);
    hip_check(hipMemcpyAsync(dev, slot.ptr, len, hipMemcpyHostToDevice, stream_),
              "hipMemcpyAsync(H2D)");
    hip_check(hipEventRecord(slot.done, stream_), "hipEventRecord(staging H2D)");
  }

  void download_async(std::byte* host, std::uint64_t len, const void* dev) {
    Slot& slot = next();
    hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging)");
    if (len > slot.bytes) {
      throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
    }
    hip_check(hipMemcpyAsync(slot.ptr, dev, len, hipMemcpyDeviceToHost, stream_),
              "hipMemcpyAsync(D2H)");
    hip_check(hipEventRecord(slot.done, stream_), "hipEventRecord(staging D2H)");
    hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging D2H)");
    std::memcpy(host, slot.ptr, len);
  }

 private:
  struct Slot {
    void* ptr = nullptr;
    hipEvent_t done = nullptr;
    std::uint64_t bytes = 0;
  };

  Slot& next() { return slots_[cursor_++ & 1]; }

  Slot slots_[2];
  std::uint64_t cursor_ = 0;
  hipStream_t stream_ = nullptr;
};

class HipExecutionContext : public ExecutionContext {
 public:
  HipExecutionContext(const Options& options, const ExecutionPlan& plan)
      : options_(options) {
    options_.validate();
    if (options_.codec == compression::kCodecHipSZ && !kHipSZBuilt) {
      throw std::runtime_error(
          "compqsim: hipSZ codec not built in this binary "
          "(COMPQSIM_WITH_HIPSZ=OFF)");
    }
    last_block_shift_ = plan.layout.block_qubits + 4;

    // 工作集位宽 = max(b, max over stages(b + |inner|))。
    std::uint32_t ws_qubits = plan.layout.block_qubits;
    for (const Stage& st : plan.stages) {
      ws_qubits = std::max(ws_qubits,
                           plan.layout.block_qubits +
                               static_cast<std::uint32_t>(st.inner.size()));
    }
    ws_qubits_ = ws_qubits;
    ws_amplitudes_ = std::uint64_t{1} << ws_qubits;
    if ((ws_amplitudes_ << 4) < ws_amplitudes_) {  // ×16 溢出检查
      throw std::invalid_argument("compqsim: workspace byte size overflows");
    }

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

    // 设备预算:需求 = 工作集 + 编码 IO 上界(按请求 codec 的每块上界 × 1 槽)
    //            + 固定开销;来源 = min(用户预算, 空闲 − 保留余量)。
    std::uint64_t requested_codec_bytes = 0;
    try {
      requested_codec_bytes =
          compression::max_encoded_bytes(options_.codec, plan.layout.block_qubits);
    } catch (const std::invalid_argument&) {
      throw;  // 未知 codec 在此明确失败
    }
    const std::uint64_t required =
        (ws_amplitudes_ << 4) + requested_codec_bytes + (4u << 20);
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
          std::to_string((ws_amplitudes_ << 4) >> 20) + " MiB + codec io " +
          std::to_string(requested_codec_bytes >> 20) + " MiB), available " +
          std::to_string(budget >> 20) + " MiB on device " + device_name_);
    }

    hip_check(hipStreamCreate(&stream_), "hipStreamCreate");
    hip_check(hipMalloc(&workspace_, ws_amplitudes_ << 4), "hipMalloc(workspace)");
    if (requested_codec_bytes > 0 &&
        options_.codec == compression::kCodecHipSZ) {
      hip_check(hipMalloc(&encoded_io_, requested_codec_bytes), "hipMalloc(encoded io)");
    }
    staging_ = std::make_unique<PinnedStaging>(
        std::max<std::uint64_t>(16, requested_codec_bytes), stream_);

    // 计时窗口事件必须带计时能力(DisableTiming 事件不能用于 ElapsedTime)。
    hip_check(hipEventCreate(&device_start_), "hipEventCreate(device start)");
    hip_check(hipEventCreate(&device_end_), "hipEventCreate(device end)");
  }

  ~HipExecutionContext() override {
    if (staging_) {
      staging_.reset();  // 先于 stream 销毁(等待未完成事件)
    }
    if (workspace_ != nullptr) {
      static_cast<void>(hipFree(workspace_));
    }
    if (encoded_io_ != nullptr) {
      static_cast<void>(hipFree(encoded_io_));
    }
    if (stream_ != nullptr) {
      static_cast<void>(hipStreamDestroy(stream_));
    }
    if (device_start_ != nullptr) {
      static_cast<void>(hipEventDestroy(device_start_));
    }
    if (device_end_ != nullptr) {
      static_cast<void>(hipEventDestroy(device_end_));
    }
  }

  HipExecutionContext(const HipExecutionContext&) = delete;
  HipExecutionContext& operator=(const HipExecutionContext&) = delete;

  std::uint64_t workspace_amplitudes() const override { return ws_amplitudes_; }
  const void* workspace_handle() const override { return workspace_; }

  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    const auto t0 = std::chrono::steady_clock::now();
    ensure_device_window();
    if (meta.codec != compression::kCodecRaw) {
      throw std::runtime_error("compqsim: codec \"" + meta.codec +
                               "\" decode not built in this binary "
                               "(COMPQSIM_WITH_HIPSZ=OFF)");
    }
    void* dst = slot_ptr(rank);
    staging_->upload_async(payload, len, dst);
    stats_.bytes_h2d += len;
    host_submit_ms += ms_since(t0);
  }

  void decode_block(std::uint64_t, const compression::BlockMeta& meta) override {
    if (meta.codec != compression::kCodecRaw) {
      throw std::runtime_error("compqsim: codec \"" + meta.codec +
                               "\" decode not built in this binary "
                               "(COMPQSIM_WITH_HIPSZ=OFF)");
    }
    // Raw 恒等解码:上传已直达工作集槽位。
  }

  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override {
    const auto t0 = std::chrono::steady_clock::now();
    ensure_device_window();
    const std::uint64_t dim = std::uint64_t{1} << ws_qubits;
    backend::hip::apply_gates(static_cast<double2*>(workspace_), dim, gates, count,
                              stream_);
    host_submit_ms += ms_since(t0);
  }

  void scale_working_set(std::complex<double> factor) override {
    const auto t0 = std::chrono::steady_clock::now();
    ensure_device_window();
    const double2 f = make_double2(factor.real(), factor.imag());
    const std::uint64_t dim = std::uint64_t{1} << ws_qubits_;
    const std::uint64_t blocks = std::max<std::uint64_t>(1, dim / (2 * kStagingThreads));
    hipLaunchKernelGGL(scale_working_set_kernel, dim3(static_cast<unsigned>(blocks)),
                       dim3(kStagingThreads), 0, stream_,
                       static_cast<double2*>(workspace_), dim, f);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("compqsim: HIP scale kernel launch failed: ") +
                               hipGetErrorString(err));
    }
    host_submit_ms += ms_since(t0);
  }

  void encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                    const compression::CodecParams& requested,
                    compression::BlockMeta& out_meta,
                    std::uint64_t& out_len) override {
    const auto t0 = std::chrono::steady_clock::now();
    ensure_device_window();
    if (std::holds_alternative<compression::HipSZParams>(requested) && !kHipSZBuilt) {
      throw std::runtime_error(
          "compqsim: hipSZ codec not built in this binary "
          "(COMPQSIM_WITH_HIPSZ=OFF)");
    }
    // Raw 恒等编码:载荷即工作集槽位字节。
    out_meta.codec = compression::kCodecRaw;
    out_meta.format_version = compression::kFormatVersion;
    out_meta.amplitude_count = static_cast<std::uint32_t>(std::uint64_t{1} << block_qubits);
    out_meta.payload_len = static_cast<std::uint32_t>(out_meta.amplitude_count * 16);
    out_meta.params = compression::RawParams{};
    out_len = out_meta.payload_len;
    static_cast<void>(rank);
    stats_.encode_calls_raw++;
    host_submit_ms += ms_since(t0);
  }

  void download_block(std::uint64_t rank, std::uint32_t block_qubits,
                      std::byte* payload, std::uint64_t cap) override {
    const auto t0 = std::chrono::steady_clock::now();
    const std::uint64_t len = std::uint64_t{1} << (block_qubits + 4);
    if (cap < len) {
      throw std::invalid_argument("compqsim: download_block capacity " +
                                  std::to_string(cap) + " < block bytes " +
                                  std::to_string(len));
    }
    const void* src = slot_ptr(rank);
    staging_->download_async(payload, len, src);
    stats_.bytes_d2h += len;
    host_submit_ms += ms_since(t0);
  }

  void synchronize() override {
    const auto t0 = std::chrono::steady_clock::now();
    if (device_window_open_) {
      hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
      hip_check(hipEventSynchronize(device_end_), "hipEventSynchronize(device end)");
      float elapsed_ms = 0.0f;
      hip_check(hipEventElapsedTime(&elapsed_ms, device_start_, device_end_),
                "hipEventElapsedTime");
      stats_.device_ms += static_cast<double>(elapsed_ms);
      device_window_open_ = false;
    }
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    stats_.host_submit_ms = host_submit_ms;
    static_cast<void>(t0);
  }

  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }

 private:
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

  void ensure_device_window() {
    if (!device_window_open_) {
      hip_check(hipEventRecord(device_start_, stream_), "hipEventRecord(device start)");
      device_window_open_ = true;
    }
  }

  static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  }

  Options options_;
  RunStats stats_;
  std::string device_name_;
  std::uint32_t ws_qubits_ = 0;
  std::uint64_t ws_amplitudes_ = 0;
  std::uint64_t last_block_shift_ = 0;  // rank 槽位字节移位(b + 4)
  double host_submit_ms = 0.0;
  bool device_window_open_ = false;

  hipStream_t stream_ = nullptr;
  void* workspace_ = nullptr;
  void* encoded_io_ = nullptr;
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
  std::unique_ptr<PinnedStaging> staging_;
};

}  // namespace

std::unique_ptr<ExecutionContext> create_execution_context(const Options& options,
                                                            const ExecutionPlan& plan) {
  return std::make_unique<HipExecutionContext>(options, plan);
}

}  // namespace compqsim
