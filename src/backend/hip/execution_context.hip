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
#include <cmath>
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
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#if COMPQSIM_HIPSZ
#include "backend/hip/hipsz_codec.hpp"
#endif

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

  std::uint64_t slot_bytes() const noexcept { return slots_[0].bytes; }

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
    // 设备能力接入 MemoryManager(幂等:同设备重复挂载覆盖旧实例);
    // 执行资源进同一账本(会话设备占用 + Host pinned staging)。
    memory::MemoryManager::instance().attach_device_allocator(
        options_.device_id, memory::create_device_allocator(options_.device_id));
    ledger_key_ = "exec:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
    hip_check(hipMalloc(&workspace_, ws_amplitudes_ << 4), "hipMalloc(workspace)");
    if (requested_codec_bytes > 0 &&
        options_.codec == compression::kCodecHipSZ) {
      ensure_encoded_io(requested_codec_bytes);
    }
    report_ledger();
    // staging 需同时容纳最大 raw 块字节(回退/恒等路径)与编码上界。
    const std::uint64_t raw_block_bytes =
        (std::uint64_t{1} << plan.layout.block_qubits) * 16;
    staging_ = std::make_unique<PinnedStaging>(
        std::max<std::uint64_t>(std::max<std::uint64_t>(16, raw_block_bytes),
                                requested_codec_bytes),
        stream_);

    // 计时窗口事件必须带计时能力(DisableTiming 事件不能用于 ElapsedTime)。
    // 仅统计构建创建:计时事件是纯统计用途;staging 生命周期
    // 事件(PinnedStaging::Slot::done)与此无关,恒保留。
    if constexpr (kProfiling) {
      hip_check(hipEventCreate(&device_start_), "hipEventCreate(device start)");
      hip_check(hipEventCreate(&device_end_), "hipEventCreate(device end)");
    }
  }

  ~HipExecutionContext() override {
    if (staging_) {
      staging_.reset();  // 先于 stream 销毁(等待未完成事件)
    }
    memory::MemoryManager::instance().note_external_device_usage(
        options_.device_id, ledger_key_, 0);
    memory::MemoryManager::instance().note_external_host_usage(ledger_key_, 0);
    if (workspace_ != nullptr) {
      static_cast<void>(hipFree(workspace_));
    }
    if (encoded_io_ != nullptr) {
      static_cast<void>(hipFree(encoded_io_));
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

  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* dst = nullptr;
    if (meta.codec == compression::kCodecRaw) {
      dst = slot_ptr(rank);  // 恒等解码:上传直达工作集槽位
    } else if (meta.codec == compression::kCodecHipSZ) {
#if COMPQSIM_HIPSZ
      ensure_encoded_io(std::max<std::uint64_t>(
          len, compression::max_encoded_bytes(compression::kCodecHipSZ, layout_b_)));
      dst = encoded_io_;
#else
      throw std::runtime_error("compqsim: codec \"" + meta.codec +
                               "\" decode not built in this binary "
                               "(COMPQSIM_WITH_HIPSZ=OFF)");
#endif
    } else {
      throw std::runtime_error("compqsim: unknown block codec \"" + meta.codec + "\"");
    }
    staging_->upload_async(payload, len, dst);
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms += ms_since(t0);
    }
  }

  void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                           const void* device_payload, std::uint64_t len) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* dst = nullptr;
    if (meta.codec == compression::kCodecRaw) {
      dst = slot_ptr(rank);  // 恒等解码:D2D 直达工作集槽位
    } else if (meta.codec == compression::kCodecHipSZ) {
#if COMPQSIM_HIPSZ
      ensure_encoded_io(std::max<std::uint64_t>(
          len, compression::max_encoded_bytes(compression::kCodecHipSZ, layout_b_)));
      dst = encoded_io_;
#else
      throw std::runtime_error("compqsim: codec \"" + meta.codec +
                               "\" decode not built in this binary "
                               "(COMPQSIM_WITH_HIPSZ=OFF)");
#endif
    } else {
      throw std::runtime_error("compqsim: unknown block codec \"" + meta.codec + "\"");
    }
    hip_check(hipMemcpyAsync(dst, device_payload, len, hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D upload)");
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;  // 设备内搬运计入上传口径(来源为持久载荷)
      host_submit_ms += ms_since(t0);
    }
  }

  void set_valid_range(std::uint64_t amplitudes) override {
    // 有效范围收紧到当前 Stage 的组规模;缩放/扫描按此作用。
    ws_valid_amplitudes_ = amplitudes == 0 ? ws_amplitudes_ : amplitudes;
  }

  void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) override {
    if (meta.codec == compression::kCodecRaw) {
      return;  // 恒等解码:上传已直达工作集槽位
    }
#if COMPQSIM_HIPSZ
    if (meta.codec != compression::kCodecHipSZ) {
      throw std::runtime_error("compqsim: unknown block codec \"" + meta.codec + "\"");
    }
    const auto* params = std::get_if<compression::HipSZParams>(&meta.params);
    if (params == nullptr) {
      throw std::runtime_error("compqsim: hipsz block missing hipsz params");
    }
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* slot = slot_ptr(rank);
      const std::size_t nb_ele =
          static_cast<std::size_t>(meta.amplitude_count) * 2;  // 交错 re/im
      // 清零契约:rate-0 块不解码写入,输出必须先 memset 0。
      hip_check(hipMemsetAsync(slot, 0,
                               static_cast<std::size_t>(meta.amplitude_count) * 16, stream_),
                "hipMemsetAsync(decode zero)");
    if (!codec_scratch_) {
      codec_scratch_ = std::make_unique<backend::hip::HipSZCodecScratch>();
    }
    backend::hip::hipsz_decompress(slot, static_cast<const unsigned char*>(encoded_io_),
                                   nb_ele, meta.payload_len, params->error_bound,
                                   stream_, *codec_scratch_);
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize(decode)");
    if constexpr (kProfiling) {
      host_submit_ms += ms_since(t0);
    }
#else
    static_cast<void>(rank);
    throw std::runtime_error("compqsim: codec \"" + meta.codec +
                             "\" decode not built in this binary "
                             "(COMPQSIM_WITH_HIPSZ=OFF)");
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
      host_submit_ms += ms_since(t0);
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
      host_submit_ms += ms_since(t0);
    }
  }

  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                             const compression::CodecParams& requested) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
#if COMPQSIM_HIPSZ
    if (const auto* req = std::get_if<compression::HipSZParams>(&requested)) {
      // hipSZ 真设备编码:守护 → max-abs(含非有限检测)→ 压缩 → 回退判定。
      const std::uint64_t block_amps = std::uint64_t{1} << block_qubits;
      const std::uint64_t block_bytes = block_amps * 16;
      const std::size_t nb_ele = static_cast<std::size_t>(block_amps) * 2;
      ensure_encoded_io(compression::max_encoded_bytes(compression::kCodecHipSZ,
                                                       block_qubits));
      void* slot = slot_ptr(rank);

      // 扫描器延迟创建:Raw 编码路径不分配;归约输出缓冲为实例私有
      //(不共享 static,多上下文/多设备并发安全)。
      if (!maxabs_) {
        maxabs_ = std::make_unique<backend::hip::MaxAbsScanner>();
      }
      if (!codec_scratch_) {
        codec_scratch_ = std::make_unique<backend::hip::HipSZCodecScratch>();
      }
      const std::size_t scratch_before = codec_scratch_->bytes();
      const backend::hip::MaxAbsResult scan =
          maxabs_->scan(slot, block_amps, stream_);
      if (scan.nonfinite) {
        // 非有限振幅:模拟失败,不是 Raw 回退。
        throw std::runtime_error(
            "compqsim: non-finite amplitude in working set; simulation failed");
      }
      if (!backend::hip::hipsz_quantization_safe(scan.max_abs, req->error_bound)) {
        // 有限但超支持域:该块回退 Raw(载荷即工作集字节)。
        if constexpr (kProfiling) {
          stats_.raw_fallbacks++;
          host_submit_ms += ms_since(t0);
        }
        return finish_raw(rank, block_qubits);
      }
      std::size_t cmp_size = 0;
      backend::hip::hipsz_compress(slot, static_cast<unsigned char*>(encoded_io_),
                                   nb_ele, req->error_bound, &cmp_size, stream_,
                                   *codec_scratch_);
      if (codec_scratch_->bytes() != scratch_before) {
        report_ledger();  // scratch 增长入账
      }
      if (static_cast<std::uint64_t>(cmp_size) >= block_bytes) {
        if constexpr (kProfiling) {
          stats_.raw_fallbacks++;
          host_submit_ms += ms_since(t0);
        }
        return finish_raw(rank, block_qubits);
      }
      EncodedResult result;
      result.meta.codec = compression::kCodecHipSZ;
      result.meta.format_version = compression::kFormatVersion;
      result.meta.amplitude_count = static_cast<std::uint32_t>(block_amps);
      result.meta.payload_len = static_cast<std::uint32_t>(cmp_size);
      compression::HipSZParams actual = *req;
      actual.error_bound = req->error_bound;  // 实际编码采用的界
      result.meta.params = actual;
      result.length = cmp_size;
      result.ws_rank = rank;
      result.from_encoded_io = true;  // 载荷来源:设备编码缓冲
      result.token = issue_result_token();
      if constexpr (kProfiling) {
        stats_.encode_calls_hipsz++;
        host_submit_ms += ms_since(t0);
      }
      return result;
    }
#endif
    if (std::holds_alternative<compression::HipSZParams>(requested)) {
      throw std::runtime_error(
          "compqsim: hipSZ codec not built in this binary "
          "(COMPQSIM_WITH_HIPSZ=OFF)");
    }
    // Raw 恒等编码:载荷即工作集槽位字节。
    if constexpr (kProfiling) {
      stats_.encode_calls_raw++;
      host_submit_ms += ms_since(t0);
    }
    return finish_raw(rank, block_qubits);
  }

  void persist(const EncodedResult& result, std::byte* dst, std::uint64_t cap) override {
    [[maybe_unused]] const auto t0 = profile_now();
    // 消费身份校验:陈旧/已消费/外来结果不得 persist(载荷来源不可信)。
    if (result.token == 0 || result.token != result_token_ || result_consumed_) {
      throw std::invalid_argument(
          "compqsim: persist: encoded result is stale or already consumed");
    }
    if (cap < result.length) {
      throw std::invalid_argument("compqsim: persist capacity " + std::to_string(cap) +
                                  " < encoded length " + std::to_string(result.length));
    }
    const void* src = nullptr;
    if (result.from_encoded_io) {
      src = encoded_io_;  // 设备编码缓冲(来源存活至本次读取完成)
    } else {
      src = slot_ptr(result.ws_rank);  // 工作集槽位(raw 回退/恒等)
    }
    staging_->download_async(dst, result.length, src);
    result_consumed_ = true;  // 临时编码结果自此消费,来源可复用
    if constexpr (kProfiling) {
      stats_.bytes_d2h += result.length;
      host_submit_ms += ms_since(t0);
    }
  }

  void persist_to_device(const EncodedResult& result, void* device_dst,
                         std::uint64_t cap) override {
    [[maybe_unused]] const auto t0 = profile_now();
    if (result.token == 0 || result.token != result_token_ || result_consumed_) {
      throw std::invalid_argument(
          "compqsim: persist_to_device: encoded result is stale or already consumed");
    }
    if (cap < result.length) {
      throw std::invalid_argument("compqsim: persist_to_device capacity " +
                                  std::to_string(cap) + " < encoded length " +
                                  std::to_string(result.length));
    }
    const void* src = result.from_encoded_io ? static_cast<const void*>(encoded_io_)
                                            : slot_ptr(result.ws_rank);
    hip_check(hipMemcpyAsync(device_dst, src, result.length, hipMemcpyDeviceToDevice,
                             stream_),
              "hipMemcpyAsync(D2D persist)");
    result_consumed_ = true;
    if constexpr (kProfiling) {
      host_submit_ms += ms_since(t0);
    }
  }

  void read_workspace(std::byte* out, std::uint64_t bytes) override {
    [[maybe_unused]] const auto t0 = profile_now();
    staging_->download_async(out, bytes, workspace_);
    if constexpr (kProfiling) {
      stats_.bytes_d2h += bytes;
      host_submit_ms += ms_since(t0);
    }
  }

  void synchronize() override {
    if constexpr (kProfiling) {
      if (device_window_open_) {
        hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
        hip_check(hipEventSynchronize(device_end_), "hipEventSynchronize(device end)");
        float elapsed_ms = 0.0f;
        hip_check(hipEventElapsedTime(&elapsed_ms, device_start_, device_end_),
                  "hipEventElapsedTime");
        stats_.device_ms += static_cast<double>(elapsed_ms);
        device_window_open_ = false;
      }
    }
    // 流同步是功能本体(staging/编码缓冲生命周期),与统计开关无关。
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    if constexpr (kProfiling) {
      stats_.host_submit_ms = host_submit_ms;
    }
  }

  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }

 private:
  // Raw 结果构造(恒等编码:载荷即工作集槽位字节)。
  EncodedResult finish_raw(std::uint64_t rank, std::uint32_t block_qubits) {
    EncodedResult result;
    result.meta.codec = compression::kCodecRaw;
    result.meta.format_version = compression::kFormatVersion;
    result.meta.amplitude_count = static_cast<std::uint32_t>(std::uint64_t{1} << block_qubits);
    result.meta.payload_len = static_cast<std::uint32_t>(result.meta.amplitude_count * 16);
    result.meta.params = compression::RawParams{};
    result.length = result.meta.payload_len;
    result.ws_rank = rank;
    result.from_encoded_io = false;
    result.token = issue_result_token();
    return result;
  }

  // 临时编码结果的消费身份:同槽位至多一个未消费结果(接口约束)。
  std::uint64_t issue_result_token() {
    result_consumed_ = false;
    return ++result_token_;
  }

  void ensure_encoded_io(std::uint64_t bytes) {
    if (encoded_capacity_ >= bytes) {
      return;
    }
    if (encoded_io_ != nullptr) {
      hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize(realloc io)");
      hip_check(hipFree(encoded_io_), "hipFree(encoded io)");
      encoded_io_ = nullptr;
      encoded_capacity_ = 0;
    }
    hip_check(hipMalloc(&encoded_io_, bytes), "hipMalloc(encoded io)");
    encoded_capacity_ = bytes;
    report_ledger();
  }

  // 执行资源账本:设备(工作集 + 编码 IO + codec scratch)计入会话设备
  // 占用;Host pinned staging 计入 Host 外部占用。查询上下文同一账本。
  void report_ledger() {
    std::uint64_t device_bytes = (ws_amplitudes_ << 4) + encoded_capacity_;
#if COMPQSIM_HIPSZ
    if (codec_scratch_) {
      device_bytes += codec_scratch_->bytes();
    }
#endif
    memory::MemoryManager::instance().note_external_device_usage(
        options_.device_id, ledger_key_, device_bytes);
    memory::MemoryManager::instance().note_external_host_usage(
        ledger_key_, staging_ ? 2 * staging_->slot_bytes() : 0);
  }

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
    if constexpr (kProfiling) {
      if (!device_window_open_) {
        hip_check(hipEventRecord(device_start_, stream_), "hipEventRecord(device start)");
        device_window_open_ = true;
      }
    }
  }

  Options options_;
  RunStats stats_;
  std::uint32_t layout_b_ = 0;
  std::string device_name_;
  std::uint32_t ws_qubits_ = 0;
  std::uint64_t ws_amplitudes_ = 0;
  std::uint64_t last_block_shift_ = 0;  // rank 槽位字节移位(b + 4)
  double host_submit_ms = 0.0;
  bool device_window_open_ = false;

#if COMPQSIM_HIPSZ
  std::unique_ptr<backend::hip::MaxAbsScanner> maxabs_;
  std::unique_ptr<backend::hip::HipSZCodecScratch> codec_scratch_;
#endif
  hipStream_t stream_ = nullptr;
  void* workspace_ = nullptr;
  void* encoded_io_ = nullptr;
  std::uint64_t encoded_capacity_ = 0;
  std::uint64_t result_token_ = 0;   // 编码结果消费身份(单调)
  bool result_consumed_ = false;     // 当前结果是否已被 persist 消费
  std::uint64_t ws_valid_amplitudes_ = 0;  // 有效工作集范围(0 = 全量)
  std::string ledger_key_;           // 账本登记键(执行资源进同一账本)
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
  std::unique_ptr<PinnedStaging> staging_;
};

}  // namespace

std::unique_ptr<ExecutionContext> create_execution_context(const Options& options,
                                                            const ExecutionPlan& plan) {
  return std::make_unique<HipExecutionContext>(options, plan);
}

std::unique_ptr<ExecutionContext> create_query_context(const Options& options,
                                                        const StateLayout& layout) {
  // 查询用最小上下文:工作集 = 单块(合成空 Stage 计划)。
  ExecutionPlan single_block;
  single_block.layout = layout;
  return std::make_unique<HipExecutionContext>(options, single_block);
}

}  // namespace compqsim
