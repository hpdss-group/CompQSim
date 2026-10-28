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
#include "spin_backoff.hpp"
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
__global__ void scale_working_set_kernel(float2* amps, std::uint64_t dim, float2 f) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint32_t>(blockDim.x);
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    const float2 v = amps[i];
    amps[i] = make_float2(v.x * f.x - v.y * f.y, v.x * f.y + v.y * f.x);
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

class PinnedStaging {
 public:
  PinnedStaging(std::uint64_t bytes, hipStream_t stream) : stream_(stream) {
    for (auto* slot : {&upload_[0], &upload_[1], &down_[0], &down_[1]}) {
      slot->bytes = bytes;
      hip_check(hipHostMalloc(&slot->ptr, bytes, hipHostMallocDefault),
                "hipHostMalloc(staging)");
      hip_check(hipEventCreateWithFlags(&slot->done, hipEventDisableTiming),
                "hipEventCreate(staging)");
    }
  }
  ~PinnedStaging() {
    for (auto* slot : {&upload_[0], &upload_[1], &down_[0], &down_[1]}) {
      if (slot->ptr != nullptr) {
        static_cast<void>(hipEventSynchronize(slot->done));
        static_cast<void>(hipHostFree(slot->ptr));
      }
      if (slot->done != nullptr) {
        static_cast<void>(hipEventDestroy(slot->done));
      }
    }
  }
  PinnedStaging(const PinnedStaging&) = delete;
  PinnedStaging& operator=(const PinnedStaging&) = delete;

 private:
  struct Slot {
    void* ptr = nullptr;
    hipEvent_t done = nullptr;
    std::uint64_t bytes = 0;
  };

 public:
  std::uint64_t slot_bytes() const noexcept { return upload_[0].bytes; }

  // host → pinned → 异步 H2D(上传专用槽)。复用前等待该槽事件:事件
  // 完成即 pinned 源字节已被 DMA 取走,覆写安全。
  void upload_async(const std::byte* host, std::uint64_t len, void* dev) {
    Slot& slot = upload_[up_cursor_++ & 1];
    hip_check(hipEventSynchronize(slot.done), "hipEventSynchronize(staging up)");
    if (len > slot.bytes) {
      throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
    }
    std::memcpy(slot.ptr, host, len);
    hip_check(hipMemcpyAsync(dev, slot.ptr, len, hipMemcpyHostToDevice, stream_),
              "hipMemcpyAsync(H2D)");
    hip_check(hipEventRecord(slot.done, stream_), "hipEventRecord(staging H2D)");
  }

  void download_async(std::byte* host, std::uint64_t len, const void* dev) {
    // 同步语义封装(查询/初始化等安全点路径):纯等待循环 → 有界退避。
    DownloadPending pending = download_submit(host, len, dev);
    SpinBackoff backoff;
    while (poll_download(pending)) {
      backoff.pause();
    }
  }

  // 未完成的异步下载:票据身份 + 最终落点。host 须存活至 poll 报告完成
  // 或该票据被强制排干(见 download_submit)。
  struct DownloadPending {
    void* slot = nullptr;      // 下载槽(不透明)
    std::uint64_t ticket = 0;  // 提交票据:识别本提交(槽可能已被复用)
    std::byte* host = nullptr;
    std::uint64_t len = 0;
  };

  // ④:提交设备→pinned 的 D2H(不等待);最终 pinned→host 拷贝由
  // poll_download 在事件完成后执行。下载槽在被消费(或强制排干)前
  // 绝不复用 —— 设备事件完成只证明 DMA 结束,不证明数据已被拷出;
  // 与上传槽彻底分离,消除 H2D/D2H 混用覆写。两下载槽均在途时,
  // 同步排干最旧提交(有界:至多两个未消费下载)。
  DownloadPending download_submit(std::byte* host, std::uint64_t len, const void* dev) {
    if (len > down_[0].bytes) {
      throw std::invalid_argument("compqsim: staging payload exceeds staging capacity");
    }
    // 选槽:未被在途下载占用的槽;全忙 → 排干最旧。
    Slot* slot = nullptr;
    if (down_ticket_slot_[0] == 0) {
      slot = &down_[0];
    } else if (down_ticket_slot_[1] == 0) {
      slot = &down_[1];
    } else {
      // 两槽均在途:排干票据较小(最旧)者 —— 有界等待,至多两个未消费下载。
      const int idx = down_ticket_slot_[0] < down_ticket_slot_[1] ? 0 : 1;
      force_drain(&down_[idx]);
      slot = &down_[idx];
    }
    hip_check(hipEventSynchronize(slot->done), "hipEventSynchronize(staging down)");
    hip_check(hipMemcpyAsync(slot->ptr, dev, len, hipMemcpyDeviceToHost, stream_),
              "hipMemcpyAsync(D2H)");
    hip_check(hipEventRecord(slot->done, stream_), "hipEventRecord(staging D2H)");
    const std::uint64_t ticket = ++ticket_;
    down_ticket_slot_[slot == &down_[0] ? 0 : 1] = ticket;
    down_host_[slot == &down_[0] ? 0 : 1] = host;
    down_len_[slot == &down_[0] ? 0 : 1] = len;
    return DownloadPending{slot, ticket, host, len};
  }

  // 推进单个提交:事件完成 → 执行最终 pinned→host 拷贝并返回 false;
  // 未完成返回 true(不阻塞)。票据已被强制排干 → 直接返回 false。
  bool poll_download(const DownloadPending& pending) {
    const int idx = pending.slot == &down_[0] ? 0 : 1;
    if (down_ticket_slot_[idx] != pending.ticket) {
      return false;  // 已被强制排干(数据已落 host)
    }
    const hipError_t state = hipEventQuery(down_[idx].done);
    if (state == hipErrorNotReady) {
      return true;
    }
    hip_check(state, "hipEventQuery(staging D2H)");
    deliver(idx);
    return false;
  }

 private:
  // 把已完成的下载槽数据拷出到其落点并释放槽。
  void deliver(int idx) {
    std::memcpy(down_host_[idx], down_[idx].ptr, down_len_[idx]);
    down_ticket_slot_[idx] = 0;  // 槽空闲,可复用
  }

  // 强制排干:等待事件并立即拷出(用于两槽全忙时的有界回收)。
  void force_drain(Slot* slot) {
    const int idx = slot == &down_[0] ? 0 : 1;
    hip_check(hipEventSynchronize(slot->done), "hipEventSynchronize(staging drain)");
    deliver(idx);
  }

  Slot upload_[2];   // H2D 专用(事件即可复用)
  Slot down_[2];     // D2H 专用(消费后才可复用)
  std::uint64_t up_cursor_ = 0;
  std::uint64_t ticket_ = 0;                 // 提交票据单调递增
  std::uint64_t down_ticket_slot_[2] = {0, 0};  // 0 = 槽空闲
  std::byte* down_host_[2] = {nullptr, nullptr};
  std::uint64_t down_len_[2] = {0, 0};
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
    last_block_shift_ = plan.layout.block_qubits + 3;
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
    if ((ws_amplitudes_ << 3) < ws_amplitudes_) {  // ×8 溢出检查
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
        (ws_amplitudes_ << 3) + requested_codec_bytes + (4u << 20);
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
          std::to_string((ws_amplitudes_ << 3) >> 20) + " MiB + codec io " +
          std::to_string(requested_codec_bytes >> 20) + " MiB), available " +
          std::to_string(budget >> 20) + " MiB on device " + device_name_);
    }

    hip_check(hipStreamCreate(&stream_), "hipStreamCreate");
    // 设备能力接入 MemoryManager(幂等:同设备重复挂载覆盖旧实例);
    // 执行资源进同一账本(会话设备占用 + Host pinned staging)。
    memory::MemoryManager::instance().attach_device_allocator(
        options_.device_id, memory::create_device_allocator(options_.device_id));
    ledger_key_ = "exec:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
    hip_check(hipMalloc(&workspace_, ws_amplitudes_ << 3), "hipMalloc(workspace)");
    if (requested_codec_bytes > 0 &&
        options_.codec == compression::kCodecHipSZ) {
      ensure_encoded_io(requested_codec_bytes);
    }
    report_ledger();
    // staging 需同时容纳最大 raw 块字节(回退/恒等路径)与编码上界。
    const std::uint64_t raw_block_bytes =
        (std::uint64_t{1} << plan.layout.block_qubits) * 8;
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
#if COMPQSIM_HIPSZ
    if (zero_tmpl_dev_ != nullptr) {
      static_cast<void>(hipFree(zero_tmpl_dev_));
    }
#endif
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
      host_submit_ms += submit_span_ms(t0);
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
      host_submit_ms += submit_span_ms(t0);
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
                               static_cast<std::size_t>(meta.amplitude_count) * 8, stream_),
                "hipMemsetAsync(decode zero)");
    if (!codec_scratch_) {
      codec_scratch_ = std::make_unique<backend::hip::HipSZCodecScratch>();
    }
    // ④:解码按流序推进(门计算/编码同流等待);边界 fence 统一收口。
    backend::hip::hipsz_decompress(slot, static_cast<const unsigned char*>(encoded_io_),
                                   nb_ele, meta.payload_len, params->error_bound,
                                   stream_, *codec_scratch_);
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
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
    backend::hip::apply_gates(static_cast<float2*>(workspace_), dim, gates, count,
                              stream_);
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
  }

  void scale_working_set(std::complex<double> factor) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const float2 f = make_float2(static_cast<float>(factor.real()),
                                 static_cast<float>(factor.imag()));
    const std::uint64_t dim = ws_valid_amplitudes_;  // 仅有效范围
    const std::uint64_t blocks = std::max<std::uint64_t>(1, dim / (2 * kStagingThreads));
    hipLaunchKernelGGL(scale_working_set_kernel, dim3(static_cast<unsigned>(blocks)),
                       dim3(kStagingThreads), 0, stream_,
                       static_cast<float2*>(workspace_), dim, f);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      throw std::runtime_error(std::string("compqsim: HIP scale kernel launch failed: ") +
                               hipGetErrorString(err));
    }
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
  }

  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                             const compression::CodecParams& requested) override {
    // 同步语义 = 异步机器推进至就绪(查询/初始化等安全点路径)。纯等待
    // 循环:自旋数次后让出核(见 spin_backoff.hpp 的使用边界)。
    AsyncEncode state = begin_encode(rank, block_qubits, requested);
    EncodedResult out;
    SpinBackoff backoff;
    while (!advance_encode(state, out)) {
      backoff.pause();
    }
    return out;
  }

  AsyncEncode begin_encode(std::uint64_t rank, std::uint32_t block_qubits,
                           const compression::CodecParams& requested) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    AsyncEncode state;
    state.ws_rank = rank;
    state.block_qubits = block_qubits;
    state.requested = requested;
    state.token = issue_result_token();
    if (!std::holds_alternative<compression::HipSZParams>(requested)) {
      if (std::holds_alternative<compression::HipSZParams>(requested)) {
        throw std::runtime_error("compqsim: hipSZ codec not built in this binary "
                                 "(COMPQSIM_WITH_HIPSZ=OFF)");
      }
      state.phase = AsyncEncode::Phase::kRawReady;
      if constexpr (kProfiling) {
        stats_.encode_calls_raw++;
        host_submit_ms += submit_span_ms(t0);
      }
      return state;
    }
#if COMPQSIM_HIPSZ
    // hipSZ:提交守护扫描(异步读回);决策在 advance(守护结果就绪)。
    ensure_encoded_io(compression::max_encoded_bytes(compression::kCodecHipSZ,
                                                     block_qubits));
    if (!maxabs_) {
      maxabs_ = std::make_unique<backend::hip::MaxAbsScanner>();
    }
    if (!codec_scratch_) {
      codec_scratch_ = std::make_unique<backend::hip::HipSZCodecScratch>();
      report_ledger();
    }
    maxabs_->scan_async(slot_ptr(rank), std::uint64_t{1} << block_qubits, stream_);
    state.phase = AsyncEncode::Phase::kGuardPending;
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
    return state;
#else
    throw std::runtime_error("compqsim: hipSZ codec not built in this binary "
                             "(COMPQSIM_WITH_HIPSZ=OFF)");
#endif
  }

  bool advance_encode(AsyncEncode& state, EncodedResult& out) override {
    // 计时口径:本方法被驱动循环以百万次/秒量级轮询,整函数计时会把
    // 轮询等待重复累计进 host_submit_ms(实测失真);仅对真实提交点
    //(compress 提交)局部计时。
#if COMPQSIM_HIPSZ
    if (state.phase == AsyncEncode::Phase::kGuardPending) {
      backend::hip::MaxAbsResult guard;
      if (!maxabs_->poll_scan(guard)) {
        return false;  // 守护结果未就绪(不阻塞)
      }
      auto* req = std::get_if<compression::HipSZParams>(&state.requested);
      if (guard.nonfinite) {
        state.phase = AsyncEncode::Phase::kFailed;
        throw std::runtime_error(
            "compqsim: non-finite amplitude in working set; simulation failed");
      }
      float effective_bound = 0.0f;
      if (!backend::hip::hipsz_effective_bound(req->error_bound, effective_bound) ||
          !backend::hip::hipsz_quantization_safe(guard.max_abs, double(effective_bound))) {
        // 有限但超支持域:Raw 回退(长度即块字节,来源 = 工作集槽位)。
        state.phase = AsyncEncode::Phase::kRawReady;
        if constexpr (kProfiling) {
          stats_.raw_fallbacks++;
        }
        return advance_encode(state, out);
      }
      // 元数据和零模板记录实际传给 f32 内核的界,不记录向上舍入的请求值。
      req->error_bound = double(effective_bound);
      if (guard.max_abs == 0.0) {
        // 全零块快路径:逐块压缩需读满整块才能确认无有效数据(稀疏族
        // 大规模的主导成本);模板与逐块输出逐字节相同,直接产出。
        ensure_zero_template(state.block_qubits, req->error_bound, state.requested);
        out.meta = zero_tmpl_meta_;
        out.length = zero_tmpl_len_;
        out.ws_rank = state.ws_rank;
        out.from_encoded_io = false;
        out.from_zero_template = true;
        out.token = state.token;
        state.phase = AsyncEncode::Phase::kRawReady;  // 终态复用(已消费)
        if constexpr (kProfiling) {
          stats_.encode_calls_hipsz++;
        }
        return true;
      }
      const std::size_t nb_ele =
          static_cast<std::size_t>(std::uint64_t{1} << state.block_qubits) * 2;
      {
        [[maybe_unused]] const auto t0 = profile_now();
        backend::hip::hipsz_compress_async(slot_ptr(state.ws_rank),
                                           static_cast<unsigned char*>(encoded_io_), nb_ele,
                                           req->error_bound, stream_, *codec_scratch_);
        if constexpr (kProfiling) {
          host_submit_ms += submit_span_ms(t0);
        }
      }
      state.phase = AsyncEncode::Phase::kCompressPending;
      return false;
    }
    if (state.phase == AsyncEncode::Phase::kCompressPending) {
      std::size_t cmp_size = 0;
      const std::size_t nb_ele =
          static_cast<std::size_t>(std::uint64_t{1} << state.block_qubits) * 2;
      if (!backend::hip::poll_compress(&cmp_size, stream_, *codec_scratch_, nb_ele)) {
        return false;  // 编码长度未就绪
      }
      const std::uint64_t block_bytes = (std::uint64_t{1} << state.block_qubits) * 8;
      if (static_cast<std::uint64_t>(cmp_size) >= block_bytes) {
        // 压缩膨胀回退:Raw(长度即块字节)。
        state.phase = AsyncEncode::Phase::kRawReady;
        if constexpr (kProfiling) {
          stats_.raw_fallbacks++;
        }
        return advance_encode(state, out);
      }
      // 长度就绪:填出显式结果(载荷来源 = 设备编码缓冲)。
      out.meta.codec = compression::kCodecHipSZ;
      out.meta.format_version = compression::kFormatVersion;
      out.meta.amplitude_count =
          static_cast<std::uint32_t>(std::uint64_t{1} << state.block_qubits);
      out.meta.payload_len = static_cast<std::uint32_t>(cmp_size);
      out.meta.params = state.requested;
      out.length = cmp_size;
      out.ws_rank = state.ws_rank;
      out.from_encoded_io = true;
      out.from_zero_template = false;
      out.token = state.token;
      state.phase = AsyncEncode::Phase::kRawReady;  // 终态复用(已消费)
      if constexpr (kProfiling) {
        stats_.encode_calls_hipsz++;
      }
      return true;
    }
#endif
    if (state.phase == AsyncEncode::Phase::kRawReady) {
      // Raw(恒等/回退):长度即块字节,载荷来源 = 工作集槽位。
      out.meta.codec = compression::kCodecRaw;
      out.meta.format_version = compression::kFormatVersion;
      out.meta.amplitude_count =
          static_cast<std::uint32_t>(std::uint64_t{1} << state.block_qubits);
      out.meta.payload_len = out.meta.amplitude_count * 8;
      out.meta.params = compression::RawParams{};
      out.length = out.meta.payload_len;
      out.ws_rank = state.ws_rank;
      out.from_encoded_io = false;
      out.from_zero_template = false;
      out.token = state.token;
      return true;
    }
    if (state.phase == AsyncEncode::Phase::kFailed) {
      throw std::runtime_error("compqsim: encode advancement already failed");
    }
    return false;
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
    if (result.from_zero_template) {
      src = zero_tmpl_dev_;  // 全零块模板(只读;与逐块压缩输出逐字节相同)
    } else if (result.from_encoded_io) {
      src = encoded_io_;  // 设备编码缓冲(来源存活至本次读取完成)
    } else {
      src = slot_ptr(result.ws_rank);  // 工作集槽位(raw 回退/恒等)
    }
    staging_->download_async(dst, result.length, src);
    result_consumed_ = true;  // 临时编码结果自此消费,来源可复用
    if constexpr (kProfiling) {
      stats_.bytes_d2h += result.length;
      host_submit_ms += submit_span_ms(t0);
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
    const void* src = result.from_zero_template
                          ? static_cast<const void*>(zero_tmpl_dev_)
                          : (result.from_encoded_io ? static_cast<const void*>(encoded_io_)
                                                    : slot_ptr(result.ws_rank));
    hip_check(hipMemcpyAsync(device_dst, src, result.length, hipMemcpyDeviceToDevice,
                             stream_),
              "hipMemcpyAsync(D2D persist)");
    result_consumed_ = true;
    if constexpr (kProfiling) {
      host_submit_ms += submit_span_ms(t0);
    }
  }

  void persist_async(const EncodedResult& result, std::byte* dst,
                     std::uint64_t cap) override {
    [[maybe_unused]] const auto t0 = profile_now();
    if (result.token == 0 || result.token != result_token_ || result_consumed_) {
      throw std::invalid_argument(
          "compqsim: persist_async: encoded result is stale or already consumed");
    }
    if (cap < result.length) {
      throw std::invalid_argument("compqsim: persist_async capacity " +
                                  std::to_string(cap) + " < encoded length " +
                                  std::to_string(result.length));
    }
    const void* src = result.from_zero_template
                          ? static_cast<const void*>(zero_tmpl_dev_)
                          : (result.from_encoded_io ? static_cast<const void*>(encoded_io_)
                                                    : slot_ptr(result.ws_rank));
    pending_downloads_.push_back(staging_->download_submit(dst, result.length, src));
    result_consumed_ = true;  // 来源的最后一次读取已提交,临时结果消费
    if constexpr (kProfiling) {
      stats_.bytes_d2h += result.length;
      host_submit_ms += submit_span_ms(t0);
    }
  }

  bool poll_persists() override {
    // 推进全部未完成异步下载(事件查询;完成即执行最终 pinned→host 拷贝)。
    std::size_t write = 0;
    for (std::size_t i = 0; i < pending_downloads_.size(); ++i) {
      if (staging_->poll_download(pending_downloads_[i])) {
        pending_downloads_[write++] = pending_downloads_[i];  // 仍在途
      }
    }
    pending_downloads_.resize(write);
    return !pending_downloads_.empty();
  }

  void read_workspace(std::byte* out, std::uint64_t bytes) override {
    [[maybe_unused]] const auto t0 = profile_now();
    staging_->download_async(out, bytes, workspace_);
    if constexpr (kProfiling) {
      stats_.bytes_d2h += bytes;
      host_submit_ms += submit_span_ms(t0);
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
  // 临时编码结果的消费身份:同槽位至多一个未消费结果(接口约束)。
  std::uint64_t issue_result_token() {
    result_consumed_ = false;
    return ++result_token_;
  }

#if COMPQSIM_HIPSZ
  // 全零块模板:一次性同步构建(零源 → compress → 长度 → 拷出)。
  // 流序安全:模板构建对 encoded_io_ 的写入排在先前在途 persist 读取
  // 之后(in-order 流);构建完成后模板独立于 encoded_io_。
  void ensure_zero_template(std::uint32_t b, double error_bound,
                            const compression::CodecParams& requested) {
    if (zero_tmpl_ready_ && zero_tmpl_b_ == b && zero_tmpl_eb_ == error_bound) {
      return;
    }
    ensure_device_window();
    ensure_encoded_io(
        compression::max_encoded_bytes(compression::kCodecHipSZ, b));
    if (!codec_scratch_) {
      codec_scratch_ = std::make_unique<backend::hip::HipSZCodecScratch>();
      report_ledger();
    }
    const std::uint64_t block_bytes = (std::uint64_t{1} << b) * 8;
    const std::size_t nb_ele = static_cast<std::size_t>(std::uint64_t{1} << b) * 2;
    void* zero_src = nullptr;
    hip_check(hipMalloc(&zero_src, block_bytes), "hipMalloc(zero template src)");
    hip_check(hipMemsetAsync(zero_src, 0, block_bytes, stream_),
              "hipMemsetAsync(zero template src)");
    backend::hip::hipsz_compress_async(zero_src,
                                       static_cast<unsigned char*>(encoded_io_), nb_ele,
                                       error_bound, stream_, *codec_scratch_);
    hip_check(hipEventSynchronize(codec_scratch_->len_done),
              "hipEventSynchronize(zero template)");
    std::size_t cmp_size = 0;
    while (!backend::hip::poll_compress(&cmp_size, stream_, *codec_scratch_, nb_ele)) {
    }
    if (static_cast<std::uint64_t>(cmp_size) >= block_bytes) {
      // 膨胀回退(理论不可达,保守保留):Raw 全零模板 = 零字节块。
      zero_tmpl_meta_.codec = compression::kCodecRaw;
      zero_tmpl_len_ = static_cast<std::size_t>(block_bytes);
      zero_tmpl_meta_.params = compression::RawParams{};
    } else {
      zero_tmpl_meta_.codec = compression::kCodecHipSZ;
      zero_tmpl_len_ = cmp_size;
      zero_tmpl_meta_.params = requested;  // 与常规编码路径同参数(逐字节一致)
    }
    zero_tmpl_meta_.format_version = compression::kFormatVersion;
    zero_tmpl_meta_.amplitude_count = static_cast<std::uint32_t>(std::uint64_t{1} << b);
    zero_tmpl_meta_.payload_len = static_cast<std::uint32_t>(zero_tmpl_len_);
    if (zero_tmpl_dev_ != nullptr) {
      hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize(zero tmpl grow)");
      static_cast<void>(hipFree(zero_tmpl_dev_));
      zero_tmpl_dev_ = nullptr;
    }
    hip_check(hipMalloc(&zero_tmpl_dev_, zero_tmpl_len_), "hipMalloc(zero template)");
    if (zero_tmpl_meta_.codec == compression::kCodecHipSZ) {
      hip_check(hipMemcpyAsync(zero_tmpl_dev_, encoded_io_, zero_tmpl_len_,
                               hipMemcpyDeviceToDevice, stream_),
                "hipMemcpyAsync(zero template)");
    } else {
      hip_check(hipMemsetAsync(zero_tmpl_dev_, 0, zero_tmpl_len_, stream_),
                "hipMemsetAsync(zero template raw)");
    }
    hip_check(hipFree(zero_src), "hipFree(zero template src)");
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize(zero template)");
    zero_tmpl_ready_ = true;
    zero_tmpl_b_ = b;
    zero_tmpl_eb_ = error_bound;
    report_ledger();
  }
#endif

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
    std::uint64_t device_bytes = (ws_amplitudes_ << 3) + encoded_capacity_;
#if COMPQSIM_HIPSZ
    if (maxabs_) {
      device_bytes += maxabs_->device_bytes();
    }
    if (codec_scratch_) {
      device_bytes += codec_scratch_->bytes();
    }
    if (zero_tmpl_dev_ != nullptr) {
      device_bytes += zero_tmpl_len_;
    }
#endif
    memory::MemoryManager::instance().note_external_device_usage(
        options_.device_id, ledger_key_, device_bytes);
    memory::MemoryManager::instance().note_external_host_usage(
        ledger_key_, staging_ ? 2 * staging_->slot_bytes() : 0);
  }

  void* slot_ptr(std::uint64_t rank) const {
    const std::uint64_t slot_bytes = std::uint64_t{1} << last_block_shift_;
    const std::uint64_t max_rank = (ws_amplitudes_ << 3) / slot_bytes;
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
  std::uint64_t last_block_shift_ = 0;  // rank 槽位字节移位(b + 3)
  double host_submit_ms = 0.0;
  bool device_window_open_ = false;

#if COMPQSIM_HIPSZ
  std::unique_ptr<backend::hip::MaxAbsScanner> maxabs_;
  std::unique_ptr<backend::hip::HipSZCodecScratch> codec_scratch_;
  // 全零块编码模板(按 (b, eb) 键;首次判零时惰性同步构建,此后只读):
  // 元数据 + 模板长度 + 设备模板缓冲。与逐块压缩输出逐字节相同。
  bool zero_tmpl_ready_ = false;
  std::uint32_t zero_tmpl_b_ = 0;
  double zero_tmpl_eb_ = 0.0;
  std::size_t zero_tmpl_len_ = 0;
  compression::BlockMeta zero_tmpl_meta_{};
  void* zero_tmpl_dev_ = nullptr;
#endif
  hipStream_t stream_ = nullptr;
  void* workspace_ = nullptr;
  void* encoded_io_ = nullptr;
  std::uint64_t encoded_capacity_ = 0;
  std::uint64_t result_token_ = 0;   // 编码结果消费身份(单调)
  bool result_consumed_ = false;     // 当前结果是否已被 persist 消费
  std::vector<PinnedStaging::DownloadPending> pending_downloads_;  // ④在途异步 persist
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
