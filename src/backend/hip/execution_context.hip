// ExecutionContext 的 HIP 实现:单槽位阶段的唯一资源所有者。
//
// 资源:设备置位 + 单 Stream + 工作集缓冲(计划最大位宽一次分配)
// + 有界双缓冲 pinned staging(H2D/D2H 各 2 槽,事件保护复用)。
// Raw 载荷保持 AoS 字节序;SoA 工作态仅在上传/持久化边界转换。
// 有损块经 PlanarCodec 分平面编码、真解码验收,按块元数据分派。
//
// 设备预算 = 工作集 + 编码 IO 设备缓冲 + Codec 设备临时;
// 私有分配先计入全局占用准入;同时核对实际空闲与保留余量。
// 保留余量 = max(64 MiB, 总显存 5%);超限抛 std::invalid_argument 并列明细。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <hip/hip_runtime.h>

#include "backend/execution_context.hpp"
#include "backend/hip/executor.hpp"
#include "backend/hip/complex_view.hpp"
#include "backend/workspace_layout.hpp"
#include "build_config.hpp"
#include "compression/block_format.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "profile_clock.hpp"
#include "spin_backoff.hpp"
#include "backend/hip/planar_codec.hpp"
#if COMPQSIM_HIPSZ
#include "backend/hip/hipsz_codec.hpp"
#endif

namespace compqsim {
namespace {

constexpr unsigned kStagingThreads = 256;

void hip_check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

// 整工作集一致标量乘(组间相对相位;D4 条件模板使用)。
template <WorkspaceLayout Layout>
__global__ void scale_working_set_kernel(backend::hip::ComplexView amps, std::uint64_t dim, float2 f) {
  const std::uint64_t stride =
      static_cast<std::uint64_t>(gridDim.x) * static_cast<std::uint32_t>(blockDim.x);
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < dim; i += stride) {
    const float2 v = backend::hip::load<Layout>(amps, i);
    backend::hip::store<Layout>(amps, i,
        make_float2(v.x * f.x - v.y * f.y, v.x * f.y + v.y * f.x));
  }
  return;  // DTK clang 对含 <<<>>> 的 void 函数误报 -Wreturn-type
}

class PinnedStaging {
 public:
  PinnedStaging(std::uint64_t bytes, hipStream_t stream) : stream_(stream) {
    try {
      for (auto* slot : {&upload_[0], &upload_[1], &down_[0], &down_[1]}) {
        slot->bytes = bytes;
        hip_check(hipHostMalloc(&slot->ptr, bytes, hipHostMallocDefault),
                  "hipHostMalloc(staging)");
        hip_check(hipEventCreateWithFlags(&slot->done, hipEventDisableTiming),
                  "hipEventCreate(staging)");
      }
    } catch (...) {
      release_slots();
      throw;
    }
  }
  ~PinnedStaging() { release_slots(); }
  PinnedStaging(const PinnedStaging&) = delete;
  PinnedStaging& operator=(const PinnedStaging&) = delete;

 private:
  void release_slots() noexcept {
    for (auto* slot : {&upload_[0], &upload_[1], &down_[0], &down_[1]}) {
      if (slot->done != nullptr) static_cast<void>(hipEventSynchronize(slot->done));
      if (slot->ptr != nullptr) static_cast<void>(hipHostFree(slot->ptr));
      if (slot->done != nullptr) static_cast<void>(hipEventDestroy(slot->done));
      slot->ptr = nullptr;
      slot->done = nullptr;
    }
  }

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
      : options_(options), workspace_layout_(workspace_layout_for_options(options)) {
    options_.validate();
    layout_b_ = plan.layout.block_qubits;
    if (layout_b_ >= 29) {
      throw std::invalid_argument("compqsim: FP32 Raw block exceeds the u32 payload limit");
    }
    block_amplitudes_ = std::uint64_t{1} << layout_b_;
    raw_block_bytes_ = block_amplitudes_ * sizeof(float2);
    ws_qubits_ = layout_b_;
    for (const Stage& stage : plan.stages) {
      ws_qubits_ = std::max(ws_qubits_, layout_b_ + static_cast<std::uint32_t>(stage.inner.size()));
    }
    if (ws_qubits_ >= 61) {
      throw std::invalid_argument("compqsim: workspace byte size overflows");
    }
    ws_amplitudes_ = std::uint64_t{1} << ws_qubits_;
    ws_valid_amplitudes_ = ws_amplitudes_;
    ws_bytes_ = ws_amplitudes_ * sizeof(float2);
    ledger_key_ = "exec:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));

    try {
      hip_check(hipInit(0), "hipInit");
      int count = 0;
      hip_check(hipGetDeviceCount(&count), "hipGetDeviceCount");
      if (options_.device_id < 0 || options_.device_id >= count) {
        throw std::invalid_argument("compqsim: execution device is out of range");
      }
      hip_check(hipSetDevice(options_.device_id), "hipSetDevice");
      device_selected_ = true;
      auto& manager = memory::MemoryManager::instance();
      if (!manager.has_device_allocator(options_.device_id)) {
        manager.attach_device_allocator(options_.device_id,
                                         memory::create_device_allocator(options_.device_id));
      }
      const bool interleaved = options_.codec == compression::kCodecHipSZ &&
          options_.error_control == ErrorControl::kAbsolute &&
          options_.hipsz_layout == HipSZLayout::kInterleaved;
      const bool lossy = compression::is_lossy_codec(options_.codec) && !interleaved;
      const auto packet_layout = quality_packet_layout();
      const std::uint64_t codec_estimate = lossy
          ? backend::hip::PlanarCodec::estimate_device_bytes(options_.codec, block_amplitudes_, packet_layout, workspace_layout_) : 0;
      const std::uint64_t io_estimate = lossy ? raw_block_bytes_ : 0;
      const std::uint64_t device_estimate = checked_sum(checked_sum(ws_bytes_, io_estimate), codec_estimate);
      const std::uint64_t host_estimate = checked_sum(raw_block_bytes_ * 4,
          native_host_estimate(lossy ? options_.codec : "raw", packet_layout));
      require_device_capacity(device_estimate);
      require_host_capacity(host_estimate);
      // Reserve the complete footprint before creating any private buffers.
      manager.note_external_device_usage(options_.device_id, ledger_key_, device_estimate);
      manager.note_external_host_usage(ledger_key_, host_estimate);
      hip_check(hipStreamCreate(&stream_), "hipStreamCreate");
      hip_check(hipMalloc(&workspace_, ws_bytes_), "hipMalloc(workspace)");
      if (lossy) {
        hip_check(hipMalloc(&encoded_io_, io_estimate), "hipMalloc(encoded input)");
        encoded_capacity_ = io_estimate;
        planar_codec_ = std::make_unique<backend::hip::PlanarCodec>(
            options_.codec, block_amplitudes_, stream_, packet_layout, workspace_layout_);
        planar_codec_name_ = options_.codec;
        planar_codec_layout_ = packet_layout;
        verify_codec_allocation(codec_estimate, native_host_estimate(options_.codec, packet_layout));
      }
      staging_ = std::make_unique<PinnedStaging>(raw_block_bytes_, stream_);
      report_ledger();
      if (interleaved) ensure_interleaved_codec();
      if constexpr (kProfiling) {
        hip_check(hipEventCreate(&device_start_), "hipEventCreate(device start)");
        hip_check(hipEventCreate(&device_end_), "hipEventCreate(device end)");
      }
      report_ledger();
    } catch (...) {
      release_resources();
      throw;
    }
  }

  ~HipExecutionContext() override { release_resources(); }
  HipExecutionContext(const HipExecutionContext&) = delete;
  HipExecutionContext& operator=(const HipExecutionContext&) = delete;

  std::uint64_t workspace_amplitudes() const override { return ws_amplitudes_; }
  const void* workspace_handle() const override { return workspace_; }

  void upload_block(std::uint64_t rank, const compression::BlockMeta& meta,
                    const std::byte* payload, std::uint64_t len) override {
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null block payload");
    compression::validate_host_block_payload(meta, payload, len);
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* destination = workspace_layout_ == WorkspaceLayout::kSoA ? encoded_io_ : slot_ptr(rank);
    if (meta.codec != compression::kCodecRaw) {
      ensure_payload_codec(meta);
      destination = encoded_io_;
    }
    staging_->upload_async(payload, len, destination);
    if (workspace_layout_ == WorkspaceLayout::kSoA && meta.codec == compression::kCodecRaw) {
      // Device Raw queries intentionally upload then read without decode_block.
      planar_codec_->decode(meta, encoded_io_, slot_view(rank));
    }
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += submit_span_ms(t0);
    }
  }

  void upload_block_device(std::uint64_t rank, const compression::BlockMeta& meta,
                           const void* payload, std::uint64_t len) override {
    // Internal device payloads are emitted by our guarded native encoder;
    // external host/wire payloads are structurally checked before upload.
    validate_upload(rank, meta, len);
    if (len == 0) return;
    if (payload == nullptr) throw std::invalid_argument("compqsim: null device block payload");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    void* destination = workspace_layout_ == WorkspaceLayout::kSoA ? encoded_io_ : slot_ptr(rank);
    if (meta.codec != compression::kCodecRaw) {
      ensure_payload_codec(meta);
      destination = encoded_io_;
    }
    hip_check(hipMemcpyAsync(destination, payload, len, hipMemcpyDeviceToDevice, stream_),
              "hipMemcpyAsync(D2D upload)");
    if (workspace_layout_ == WorkspaceLayout::kSoA && meta.codec == compression::kCodecRaw) {
      planar_codec_->decode(meta, encoded_io_, slot_view(rank));
    }
    if constexpr (kProfiling) {
      stats_.bytes_h2d += len;
      host_submit_ms_ += submit_span_ms(t0);
    }
  }

  void set_valid_range(std::uint64_t amplitudes) override {
    if (amplitudes > ws_amplitudes_) {
      throw std::invalid_argument("compqsim: valid workspace range exceeds capacity");
    }
    ws_valid_amplitudes_ = amplitudes == 0 ? ws_amplitudes_ : amplitudes;
  }

  void decode_block(std::uint64_t rank, const compression::BlockMeta& meta) override {
    validate_meta(meta);
    const auto output = slot_view(rank);
    if (meta.codec == compression::kCodecRaw) return;
    ensure_device_window();
    if (meta.codec == compression::kCodecZero) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        // Keep the original asynchronous Zero decode contract.
        hip_check(hipMemsetAsync(output.real, 0, block_amplitudes_ * sizeof(float), stream_),
                  "clear zero real plane");
        hip_check(hipMemsetAsync(output.imaginary, 0, block_amplitudes_ * sizeof(float), stream_),
                  "clear zero imaginary plane");
      } else {
        hip_check(hipMemsetAsync(output.aos, 0, raw_block_bytes_, stream_), "hipMemsetAsync(zero block)");
      }
      return;
    }
    ensure_payload_codec(meta);
    const auto start = std::chrono::steady_clock::now();
    if (use_legacy_hipsz_decoder(meta)) {
#if COMPQSIM_HIPSZ
      const auto& params = std::get<compression::HipSZParams>(meta.params);
      // Original f32 decoder leaves rate-zero lanes untouched.
      hip_check(hipMemsetAsync(output.aos, 0, raw_block_bytes_, stream_), "clear interleaved decode");
      backend::hip::hipsz_decompress(output.aos, static_cast<const unsigned char*>(encoded_io_),
          2 * block_amplitudes_, meta.payload_len, params.error_bound, stream_, *interleaved_scratch_);
#endif
    } else {
      planar_codec_->decode(meta, encoded_io_, output);
    }
    stats_.codec_decode_ms += milliseconds_since(start);
    report_ledger();
  }

  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override {
    if (ws_qubits > ws_qubits_) throw std::invalid_argument("compqsim: gate workspace exceeds capacity");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    backend::hip::apply_gates(workspace_view(), std::uint64_t{1} << ws_qubits,
                              gates, count, stream_, workspace_layout_);
    if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
  }

  void scale_working_set(std::complex<double> factor) override {
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    const float2 f = make_float2(static_cast<float>(factor.real()), static_cast<float>(factor.imag()));
    const std::uint64_t blocks = std::max<std::uint64_t>(1, ws_valid_amplitudes_ / (2 * kStagingThreads));
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      hipLaunchKernelGGL((scale_working_set_kernel<WorkspaceLayout::kSoA>),
                         dim3(static_cast<unsigned>(blocks)), dim3(kStagingThreads), 0,
                         stream_, workspace_view(), ws_valid_amplitudes_, f);
    } else {
      hipLaunchKernelGGL((scale_working_set_kernel<WorkspaceLayout::kAoS>),
                         dim3(static_cast<unsigned>(blocks)), dim3(kStagingThreads), 0,
                         stream_, workspace_view(), ws_valid_amplitudes_, f);
    }
    hip_check(hipGetLastError(), "scale kernel launch");
    if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
  }

  void configure_trial(double bound, bool exact,
                       std::size_t expected_blocks) override {
    if (!(bound >= 0.0) || !std::isfinite(bound)) {
      throw std::invalid_argument("compqsim: invalid trial bound");
    }
    collect_quality_ = false;
    expected_trial_blocks_ = 0;
    trial_quality_.clear();
    if (expected_blocks > trial_quality_.max_size()) {
      throw std::length_error("compqsim: trial quality stage size exceeds the vector limit");
    }
    if (trial_quality_.capacity() < expected_blocks) {
      // Admit the entire stage before its first window. The old capacity stays
      // in the ledger while reserve temporarily owns both allocations.
      require_host_capacity(std::uint64_t(expected_blocks) * sizeof(compression::BlockQuality));
      trial_quality_.reserve(expected_blocks);
    }
    trial_bound_ = bound;
    exact_trial_ = exact;
    expected_trial_blocks_ = expected_blocks;
    collect_quality_ = true;
    report_ledger();
  }

  std::vector<compression::BlockQuality> take_trial_quality() override {
    auto result = std::move(trial_quality_);
    trial_quality_ = {};
    collect_quality_ = false;
    expected_trial_blocks_ = 0;
    report_ledger();
    return result;
  }

  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits,
                             const compression::CodecParams& requested) override {
    AsyncEncode state = begin_encode(rank, block_qubits, requested);
    EncodedResult result;
    SpinBackoff backoff;
    while (!advance_encode(state, result)) backoff.pause();
    return result;
  }

  AsyncEncode begin_encode(std::uint64_t rank, std::uint32_t block_qubits,
                           const compression::CodecParams& requested) override {
    if (block_qubits != layout_b_) {
      throw std::invalid_argument("compqsim: encode block geometry differs from the context");
    }
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    AsyncEncode state;
    state.ws_rank = rank;
    state.block_qubits = block_qubits;
    state.requested = requested;
    state.token = issue_result_token();
    const auto input = backend::hip::as_const(slot_view(rank));
    const bool raw_request = std::holds_alternative<compression::RawParams>(requested);
    if (raw_request && !collect_quality_) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        // Borrow codec output storage; the token protects it until persist queues
        // its final source read. Query packing uses the separate input buffer.
        if (!planar_codec_ || planar_codec_layout_ != compression::PayloadLayout::kPlanar)
          ensure_planar_codec(compression::kCodecRaw, compression::PayloadLayout::kPlanar);
        planar_source_ = planar_codec_->pack_raw(input, block_amplitudes_);
      }
      state.phase = AsyncEncode::Phase::kRawReady;
      if constexpr (kProfiling) {
        ++stats_.encode_calls_raw;
        host_submit_ms_ += submit_span_ms(t0);
      }
      return state;
    }

    std::string codec = compression::kCodecRaw;
    double bound = 0.0;
    if (const auto* params = std::get_if<compression::PlanarParams>(&requested)) {
      codec = params->codec;
      bound = params->planes[0].error_bound;
      if (params->planes[1].error_bound != bound) {
        throw std::invalid_argument("compqsim: ABS requests require a common component bound");
      }
    } else if (const auto* legacy = std::get_if<compression::HipSZParams>(&requested)) {
      if (legacy->mode != 0 || legacy->component_layout != 0) {
        throw std::invalid_argument("compqsim: unsupported legacy hipSZ request");
      }
      codec = compression::kCodecHipSZ;
      bound = legacy->error_bound;
    } else if (!raw_request) {
      throw std::invalid_argument("compqsim: unsupported codec request");
    }
    if (collect_quality_) bound = exact_trial_ ? 0.0 : trial_bound_;
    if (codec == compression::kCodecHipSZ && !collect_quality_ &&
        options_.hipsz_layout == HipSZLayout::kInterleaved) {
      ensure_interleaved_codec();
#if COMPQSIM_HIPSZ
      state.requested = compression::HipSZParams{0, bound, 0};
      interleaved_started_ = std::chrono::steady_clock::now();
      interleaved_scanner_->scan_async(input.aos, block_amplitudes_, stream_);
      state.phase = AsyncEncode::Phase::kGuardPending;
      if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
      return state;
#endif
    }
    ensure_planar_codec(codec, quality_packet_layout());
    const bool relative = collect_quality_ && !exact_trial_ &&
        options_.fidelity_proposal != FidelityProposal::kAbsolute;
    const auto encoded = planar_codec_->encode(input, bound, relative);
    if (encoded.quality.moments.nonfinite != 0) {
      throw std::runtime_error("compqsim: non-finite amplitude in working set; simulation failed");
    }
    compression::validate_block_meta(encoded.meta);
    ready_result_.meta = encoded.meta;
    ready_result_.length = encoded.meta.payload_len;
    ready_result_.token = state.token;
    ready_result_.ws_rank = rank;
    ready_result_.from_encoded_io = true;
    ready_result_.from_zero_template = false;
    planar_source_ = encoded.device_payload;
    if (ready_result_.length != 0 && planar_source_ == nullptr) {
      throw std::runtime_error("compqsim: planar encoder returned a null nonempty payload");
    }
    stats_.native_compress_calls += encoded.stats.native_compress_calls;
    // Historical work counters count retained native streams per attempt;
    // final StorageSummary::native_planes remains planar-only.
    stats_.native_planes += encoded.stats.native_planes + encoded.stats.native_streams;
    stats_.abs_rejections += encoded.stats.abs_rejected ? 1 : 0;
    stats_.codec_compress_ms += encoded.stats.compress_ms;
    stats_.codec_validation_ms += encoded.stats.validation_ms;
    stats_.codec_split_join_ms += encoded.stats.split_join_ms;
    if (collect_quality_) append_quality(encoded.quality);
    if constexpr (kProfiling) {
      if (codec == compression::kCodecHipSZ) ++stats_.encode_calls_hipsz;
      if (encoded.meta.codec == compression::kCodecRaw) ++stats_.encode_calls_raw;
      if (encoded.stats.raw_fallback) ++stats_.raw_fallbacks;
      host_submit_ms_ += submit_span_ms(t0);
    }
    report_ledger();
    state.phase = AsyncEncode::Phase::kPlanarReady;
    return state;
  }

  bool advance_encode(AsyncEncode& state, EncodedResult& out) override {
    if (state.token == 0 || state.token != result_token_ || result_consumed_) {
      throw std::invalid_argument("compqsim: stale encode state");
    }
    if (state.phase == AsyncEncode::Phase::kPlanarReady ||
        state.phase == AsyncEncode::Phase::kInterleavedReady) {
      out = ready_result_;
      return true;
    }
#if COMPQSIM_HIPSZ
    if (state.phase == AsyncEncode::Phase::kGuardPending) {
      backend::hip::MaxAbsResult guard;
      if (!interleaved_scanner_->poll_scan(guard)) return false;
      stats_.codec_validation_ms += milliseconds_since(interleaved_started_);
      auto& request = std::get<compression::HipSZParams>(state.requested);
      if (guard.nonfinite) {
        state.phase = AsyncEncode::Phase::kFailed;
        throw std::runtime_error("compqsim: non-finite amplitude in working set; simulation failed");
      }
      float effective = 0.0f;
      if (!backend::hip::hipsz_effective_bound(request.error_bound, effective) ||
          !backend::hip::hipsz_quantization_safe(guard.max_abs, double(effective))) {
        state.phase = AsyncEncode::Phase::kRawReady;
        if constexpr (kProfiling) ++stats_.raw_fallbacks;
        return advance_encode(state, out);
      }
      request.error_bound = double(effective);
      interleaved_zero_build_ = guard.max_abs == 0.0;
      if (interleaved_zero_build_ && zero_template_ready_ &&
          zero_template_bound_ == request.error_bound) {
        ready_interleaved(state, zero_template_meta_, true);
        out = ready_result_;
        return true;
      }
      interleaved_started_ = std::chrono::steady_clock::now();
      backend::hip::hipsz_compress_async(slot_ptr(state.ws_rank),
          static_cast<unsigned char*>(encoded_io_), 2 * block_amplitudes_,
          request.error_bound, stream_, *interleaved_scratch_);
      ++stats_.native_compress_calls;
      state.phase = AsyncEncode::Phase::kCompressPending;
      return false;
    }
    if (state.phase == AsyncEncode::Phase::kCompressPending) {
      std::size_t length = 0;
      if (!backend::hip::poll_compress(&length, stream_, *interleaved_scratch_,
                                       2 * block_amplitudes_)) return false;
      stats_.codec_compress_ms += milliseconds_since(interleaved_started_);
      if (length > encoded_capacity_) throw std::runtime_error("compqsim: hipSZ packet exceeds native capacity");
      compression::BlockMeta meta;
      meta.amplitude_count = static_cast<std::uint32_t>(block_amplitudes_);
      if (length >= raw_block_bytes_) {
        // Preserve the original payload-size fallback, including tiny blocks.
        if constexpr (kProfiling) ++stats_.raw_fallbacks;
        if (!interleaved_zero_build_) {
          state.phase = AsyncEncode::Phase::kRawReady;
          return advance_encode(state, out);
        }
        meta.payload_len = static_cast<std::uint32_t>(raw_block_bytes_);
        hip_check(hipMemsetAsync(zero_template_, 0, raw_block_bytes_, stream_), "clear Raw zero template");
      } else {
        meta.codec = compression::kCodecHipSZ;
        meta.params = state.requested;
        meta.payload_len = static_cast<std::uint32_t>(length);
        if (interleaved_zero_build_)
          hip_check(hipMemcpyAsync(zero_template_, encoded_io_, length, hipMemcpyDeviceToDevice,
                                   stream_), "copy interleaved zero template");
      }
      if (interleaved_zero_build_) {
        zero_template_meta_ = meta;
        zero_template_bound_ = std::get<compression::HipSZParams>(state.requested).error_bound;
        zero_template_ready_ = true;
      }
      ready_interleaved(state, meta, interleaved_zero_build_);
      out = ready_result_;
      return true;
    }
#endif
    if (state.phase == AsyncEncode::Phase::kRawReady) {
      out.meta.codec = compression::kCodecRaw;
      out.meta.format_version = compression::kFormatVersion;
      out.meta.scalar_type = compression::ScalarType::kFp32;
      out.meta.layout = compression::PayloadLayout::kAoS;
      out.meta.amplitude_count = static_cast<std::uint32_t>(block_amplitudes_);
      out.meta.payload_len = static_cast<std::uint32_t>(raw_block_bytes_);
      out.meta.params = compression::RawParams{};
      out.length = raw_block_bytes_;
      out.ws_rank = state.ws_rank;
      out.token = state.token;
      out.from_encoded_io = workspace_layout_ == WorkspaceLayout::kSoA;
      out.from_zero_template = false;
      return true;
    }
    throw std::logic_error("compqsim: invalid encode phase");
  }

  void persist(const EncodedResult& result, std::byte* destination, std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.length != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      staging_->download_async(destination, result.length, result_source(result));
      if constexpr (kProfiling) {
        stats_.bytes_d2h += result.length;
        host_submit_ms_ += submit_span_ms(t0);
      }
    }
    result_consumed_ = true;
  }

  void persist_to_device(const EncodedResult& result, void* destination,
                         std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.length != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      hip_check(hipMemcpyAsync(destination, result_source(result), result.length,
                               hipMemcpyDeviceToDevice, stream_), "hipMemcpyAsync(D2D persist)");
      if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
    }
    result_consumed_ = true;
  }

  void persist_async(const EncodedResult& result, std::byte* destination,
                     std::uint64_t capacity) override {
    validate_persist(result, destination, capacity);
    if (result.length != 0) {
      [[maybe_unused]] const auto t0 = profile_now();
      pending_downloads_.push_back(staging_->download_submit(destination, result.length,
                                                            result_source(result)));
      if constexpr (kProfiling) {
        stats_.bytes_d2h += result.length;
        host_submit_ms_ += submit_span_ms(t0);
      }
    }
    // A zero packet consumes the token without any memcpy. Nonzero source
    // reads are now queued on the same stream that the next codec use waits on.
    result_consumed_ = true;
  }

  bool poll_persists() override {
    std::size_t write = 0;
    for (std::size_t i = 0; i < pending_downloads_.size(); ++i) {
      if (staging_->poll_download(pending_downloads_[i])) pending_downloads_[write++] = pending_downloads_[i];
    }
    pending_downloads_.resize(write);
    return !pending_downloads_.empty();
  }

  void read_workspace(std::byte* output, std::uint64_t bytes) override {
    if (bytes > ws_bytes_) throw std::invalid_argument("compqsim: workspace read exceeds capacity");
    if (bytes == 0) return;
    if (output == nullptr) throw std::invalid_argument("compqsim: null workspace read output");
    [[maybe_unused]] const auto t0 = profile_now();
    if (workspace_layout_ == WorkspaceLayout::kSoA) {
      // Preserve the external AoS byte prefix, including a partial final
      // amplitude, without allocating an AoS mirror of the whole workspace.
      std::uint64_t offset = 0;
      while (offset < bytes) {
        const auto length = std::min(raw_block_bytes_, bytes - offset);
        const auto amplitudes = (length + sizeof(float2) - 1) / sizeof(float2);
        const auto input = backend::hip::as_const(backend::hip::offset_view(
            workspace_view(), offset / sizeof(float2)));
        backend::hip::pack_interleaved(input, workspace_layout_, amplitudes,
            static_cast<float2*>(encoded_io_), stream_);
        staging_->download_async(output + offset, length, encoded_io_);
        offset += length;
      }
    } else {
      staging_->download_async(output, bytes, workspace_);
    }
    if constexpr (kProfiling) {
      stats_.bytes_d2h += bytes;
      host_submit_ms_ += submit_span_ms(t0);
    }
  }

  void synchronize() override {
    if constexpr (kProfiling) {
      if (device_window_open_) {
        hip_check(hipEventRecord(device_end_, stream_), "hipEventRecord(device end)");
        hip_check(hipEventSynchronize(device_end_), "hipEventSynchronize(device end)");
        float elapsed = 0.0f;
        hip_check(hipEventElapsedTime(&elapsed, device_start_, device_end_), "hipEventElapsedTime");
        stats_.device_ms += double(elapsed);
        device_window_open_ = false;
      }
    }
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize");
    if constexpr (kProfiling) stats_.host_submit_ms = host_submit_ms_;
  }

  const RunStats& stats() const override { return stats_; }
  RunStats& stats() override { return stats_; }

 private:
  static std::uint64_t checked_sum(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
      throw std::overflow_error("compqsim: context memory size overflows");
    }
    return a + b;
  }

  static double milliseconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  }

  compression::PayloadLayout quality_packet_layout() const {
    return options_.error_control == ErrorControl::kFidelity &&
        options_.fidelity_layout == FidelityLayout::kInterleaved
            ? compression::PayloadLayout::kAoS : compression::PayloadLayout::kPlanar;
  }

  std::uint64_t native_host_estimate(const std::string& codec,
      compression::PayloadLayout layout = compression::PayloadLayout::kPlanar) const {
    const auto scalars = block_amplitudes_ * (layout == compression::PayloadLayout::kAoS ? 2 : 1);
    if (codec == compression::kCodecPcodec && (scalars * 4) % 16384 == 0) return 16;
    return codec == compression::kCodecHipSZ ? 4 : 0;
  }

  void require_device_capacity(std::uint64_t additional) const {
    auto& manager = memory::MemoryManager::instance();
    const auto occupied = manager.device_occupied_bytes(options_.device_id);
    const auto budget = manager.device_budget_bytes(options_.device_id, options_.device_memory_budget_mb);
    // Private buffers and native scratch are fully included in additional.
    // Driver headroom belongs to the physical free-memory check below; charging
    // it again to the user's allocation budget can reject a small query even
    // after its larger execution context has been destroyed.
    const auto required = additional;
    std::size_t free = 0, total = 0;
    hip_check(hipMemGetInfo(&free, &total), "hipMemGetInfo(context admission)");
    const std::uint64_t reserve = std::max<std::uint64_t>(std::uint64_t{64} << 20, total / 20);
    const std::uint64_t available = free > reserve ? free - reserve : 0;
    if (occupied > budget || required > budget - occupied || required > available) {
      throw std::invalid_argument("compqsim: device memory budget exceeded before context allocation: occupied " +
                                  std::to_string(occupied) + ", additional " + std::to_string(required) +
                                  ", budget " + std::to_string(budget));
    }
  }

  void require_host_capacity(std::uint64_t additional) const {
    if (options_.host_memory_budget_mb == 0) return;
    auto& manager = memory::MemoryManager::instance();
    const auto occupied_bytes = [&]() {
      const auto host = manager.global_accounting(MemoryTier::kHost);
      return checked_sum(checked_sum(host.reserved_in_use, host.reserved_idle_retained),
                         checked_sum(manager.external_host_bytes(), manager.metadata_bytes()));
    };
    const std::uint64_t budget = options_.host_memory_budget_mb << 20;
    std::uint64_t occupied = occupied_bytes();
    if (occupied > budget || additional > budget - occupied) {
      manager.reclaim_idle(false);
      occupied = occupied_bytes();
    }
    if (occupied > budget || additional > budget - occupied) {
      throw std::invalid_argument("compqsim: host memory budget exceeded before context allocation");
    }
  }

  void verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const {
    if (planar_codec_->workspace_bytes() > device_estimate ||
        planar_codec_->host_workspace_bytes() > host_estimate) {
      throw std::runtime_error("compqsim: native codec allocation exceeded its reserved estimate");
    }
  }

  void ensure_payload_codec(const compression::BlockMeta& meta) {
    if (use_legacy_hipsz_decoder(meta))
      ensure_interleaved_codec();
    else
      ensure_planar_codec(meta.codec, meta.layout);
  }

  bool use_legacy_hipsz_decoder(const compression::BlockMeta& meta) const {
    // The same hipSZ AoS format is used by the original ABS path and measured
    // H candidates. Keep ABS's async decoder; H reuses its roundtrip workspace.
    return meta.codec == compression::kCodecHipSZ &&
        meta.layout == compression::PayloadLayout::kAoS &&
        options_.error_control != ErrorControl::kFidelity;
  }

  void ensure_interleaved_codec() {
#if COMPQSIM_HIPSZ
    if (interleaved_scratch_) return;
    const auto scalars = 2 * block_amplitudes_;
    // Native plain-f32 output can exceed Raw before the completed-size check.
    const auto capacity = 129 * ((scalars + 31) / 32) +
                          1024 * ((scalars + 32767) / 32768);
    const auto offsets = (scalars + 32767) / 32768 + 1;
    const auto scratch_bytes = 3 * ((offsets * 4 + 255) & ~std::uint64_t(255));
    const auto growth = capacity > encoded_capacity_ ? capacity - encoded_capacity_ : 0;
    // Scanner is 6156 device bytes / 16 pinned bytes; reserve a conservative
    // bound before allocating it. The final ledger uses its actual sizes.
    const auto extra_device = checked_sum(growth, checked_sum(raw_block_bytes_, scratch_bytes + 8192));
    require_device_capacity(extra_device);
    require_host_capacity(32);
    auto& manager = memory::MemoryManager::instance();
    manager.note_external_device_usage(options_.device_id, ledger_key_,
        checked_sum(device_bytes(), extra_device));
    manager.note_external_host_usage(ledger_key_, checked_sum(host_bytes(), 32));
    hip_check(hipStreamSynchronize(stream_), "drain before interleaved codec allocation");
    if (growth != 0) {
      if (encoded_io_) hip_check(hipFree(encoded_io_), "free smaller encoded input");
      encoded_io_ = nullptr;
      encoded_capacity_ = 0;
      hip_check(hipMalloc(&encoded_io_, capacity), "allocate interleaved native output");
      encoded_capacity_ = capacity;
    }
    hip_check(hipMalloc(&zero_template_, raw_block_bytes_), "allocate interleaved zero template");
    interleaved_scanner_ = std::make_unique<backend::hip::MaxAbsScanner>();
    interleaved_scratch_ = std::make_unique<backend::hip::HipSZCodecScratch>();
    interleaved_scratch_->ensure(offsets, stream_);
    interleaved_scratch_->ensure_len_readback();
    if (interleaved_scratch_->bytes() > scratch_bytes || interleaved_scanner_->device_bytes() > 8192)
      throw std::runtime_error("compqsim: interleaved codec exceeds its reserved estimate");
    report_ledger();
#else
    throw std::runtime_error("compqsim: hipSZ support is disabled");
#endif
  }

#if COMPQSIM_HIPSZ
  void ready_interleaved(AsyncEncode& state, const compression::BlockMeta& meta, bool zero) {
    compression::validate_block_meta(meta);
    ready_result_.meta = meta;
    ready_result_.length = meta.payload_len;
    ready_result_.ws_rank = state.ws_rank;
    ready_result_.token = state.token;
    ready_result_.from_encoded_io = !zero;
    ready_result_.from_zero_template = zero;
    planar_source_ = encoded_io_;
    state.phase = AsyncEncode::Phase::kInterleavedReady;
    if constexpr (kProfiling) ++stats_.encode_calls_hipsz;
  }
#endif

  void ensure_planar_codec(const std::string& codec,
      compression::PayloadLayout layout = compression::PayloadLayout::kPlanar) {
    if (planar_codec_ && planar_codec_name_ == codec && planar_codec_layout_ == layout) return;
    // Drain borrowed output reads before replacing the context that owns it.
    hip_check(hipStreamSynchronize(stream_), "hipStreamSynchronize(codec replacement)");
    planar_codec_.reset();
    planar_codec_name_.clear();
    report_ledger();
    const std::uint64_t estimate = backend::hip::PlanarCodec::estimate_device_bytes(codec, block_amplitudes_, layout, workspace_layout_);
    const std::uint64_t input_growth = codec != compression::kCodecRaw && encoded_capacity_ == 0
                                        ? raw_block_bytes_ : 0;
    const std::uint64_t host_estimate = native_host_estimate(codec, layout);
    require_device_capacity(checked_sum(estimate, input_growth));
    require_host_capacity(host_estimate);
    auto& manager = memory::MemoryManager::instance();
    manager.note_external_device_usage(options_.device_id, ledger_key_,
        checked_sum(device_bytes(), checked_sum(estimate, input_growth)));
    manager.note_external_host_usage(ledger_key_, checked_sum(host_bytes(), host_estimate));
    try {
      if (input_growth != 0) {
        hip_check(hipMalloc(&encoded_io_, input_growth), "hipMalloc(encoded input)");
        encoded_capacity_ = input_growth;
      }
      planar_codec_ = std::make_unique<backend::hip::PlanarCodec>(codec, block_amplitudes_, stream_, layout, workspace_layout_);
      planar_codec_name_ = codec;
      planar_codec_layout_ = layout;
      verify_codec_allocation(estimate, host_estimate);
    } catch (...) {
      planar_codec_.reset();
      planar_codec_name_.clear();
      if (input_growth != 0 && encoded_io_ != nullptr) {
        static_cast<void>(hipFree(encoded_io_));
        encoded_io_ = nullptr;
        encoded_capacity_ = 0;
      }
      report_ledger();
      throw;
    }
    report_ledger();
  }

  void validate_meta(const compression::BlockMeta& meta) const {
    compression::validate_block_meta(meta);
    if (meta.amplitude_count != block_amplitudes_ || meta.payload_len > raw_block_bytes_) {
      throw std::invalid_argument("compqsim: block metadata differs from context geometry");
    }
  }

  void validate_upload(std::uint64_t rank, const compression::BlockMeta& meta, std::uint64_t len) const {
    validate_meta(meta);
    validate_slot(rank);
    if (len != meta.payload_len) throw std::invalid_argument("compqsim: upload payload length mismatch");
  }

  void validate_persist(const EncodedResult& result, const void* destination,
                        std::uint64_t capacity) const {
    if (result.token == 0 || result.token != result_token_ || result_consumed_) {
      throw std::invalid_argument("compqsim: persist: encoded result is stale or already consumed");
    }
    validate_meta(result.meta);
    if (result.length != result.meta.payload_len || result.length > capacity ||
        (result.length != 0 && destination == nullptr)) {
      throw std::invalid_argument("compqsim: persist capacity or payload length is invalid");
    }
  }

  const void* result_source(const EncodedResult& result) const {
#if COMPQSIM_HIPSZ
    if (result.from_zero_template) return zero_template_;
#endif
    return result.from_encoded_io ? planar_source_ : slot_ptr(result.ws_rank);
  }

  std::uint64_t issue_result_token() {
    result_consumed_ = false;
    planar_source_ = nullptr;
    return ++result_token_;
  }

  void append_quality(const compression::BlockQuality& quality) {
    if (trial_quality_.size() >= expected_trial_blocks_) {
      throw std::logic_error("compqsim: trial quality protocol exceeded the expected stage block count");
    }
    trial_quality_.push_back(quality);
  }

  std::uint64_t device_bytes() const {
    return (workspace_ ? ws_bytes_ : 0) + encoded_capacity_ +
#if COMPQSIM_HIPSZ
           (interleaved_scratch_ ? interleaved_scratch_->bytes() : 0) +
           (interleaved_scanner_ ? interleaved_scanner_->device_bytes() : 0) +
           (zero_template_ ? raw_block_bytes_ : 0) +
#endif
           (planar_codec_ ? planar_codec_->workspace_bytes() : 0);
  }

  std::uint64_t host_bytes() const {
    return (staging_ ? 4 * staging_->slot_bytes() : 0) +
#if COMPQSIM_HIPSZ
           (interleaved_scanner_ ? sizeof(backend::hip::MaxAbsResult) : 0) +
           (interleaved_scratch_ && interleaved_scratch_->pinned_len ? sizeof(unsigned int) : 0) +
#endif
           (planar_codec_ ? planar_codec_->host_workspace_bytes() : 0) +
           std::uint64_t(trial_quality_.capacity()) * sizeof(compression::BlockQuality);
  }

  void report_ledger() {
    auto& manager = memory::MemoryManager::instance();
    manager.note_external_device_usage(options_.device_id, ledger_key_, device_bytes());
    manager.note_external_host_usage(ledger_key_, host_bytes());
  }

  void validate_slot(std::uint64_t rank) const {
    if (rank >= ws_amplitudes_ / block_amplitudes_) {
      throw std::invalid_argument("compqsim: workspace slot rank is out of range");
    }
  }

  backend::hip::ComplexView workspace_view() const {
    if (workspace_layout_ == WorkspaceLayout::kAoS)
      return {static_cast<float2*>(workspace_), nullptr, nullptr};
    auto* real = static_cast<float*>(workspace_);
    // The plane stride is allocated capacity, never the stage's valid extent.
    return {nullptr, real, real + ws_amplitudes_};
  }

  backend::hip::ComplexView slot_view(std::uint64_t rank) const {
    validate_slot(rank);
    return backend::hip::offset_view(workspace_view(), rank * block_amplitudes_);
  }

  void* slot_ptr(std::uint64_t rank) const {
    if (workspace_layout_ != WorkspaceLayout::kAoS)
      throw std::logic_error("compqsim: contiguous slot pointer requested for SoA workspace");
    return slot_view(rank).aos;
  }

  void ensure_device_window() {
    if (result_token_ != 0 && !result_consumed_) {
      throw std::logic_error("compqsim: consume the encoded result before reusing its source");
    }
    hip_check(hipSetDevice(options_.device_id), "hipSetDevice(context)");
    if constexpr (kProfiling) {
      if (!device_window_open_) {
        hip_check(hipEventRecord(device_start_, stream_), "hipEventRecord(device start)");
        device_window_open_ = true;
      }
    }
  }

  void release_resources() noexcept {
    if (device_selected_) static_cast<void>(hipSetDevice(options_.device_id));
    if (stream_) static_cast<void>(hipStreamSynchronize(stream_));
    staging_.reset();
    planar_codec_.reset();
#if COMPQSIM_HIPSZ
    interleaved_scratch_.reset();
    interleaved_scanner_.reset();
    if (zero_template_) static_cast<void>(hipFree(zero_template_));
    zero_template_ = nullptr;
#endif
    if (workspace_) static_cast<void>(hipFree(workspace_));
    if (encoded_io_) static_cast<void>(hipFree(encoded_io_));
    if (device_start_) static_cast<void>(hipEventDestroy(device_start_));
    if (device_end_) static_cast<void>(hipEventDestroy(device_end_));
    if (stream_) static_cast<void>(hipStreamDestroy(stream_));
    workspace_ = nullptr;
    encoded_io_ = nullptr;
    stream_ = nullptr;
    if (device_selected_) {
      auto& manager = memory::MemoryManager::instance();
      manager.note_external_device_usage(options_.device_id, ledger_key_, 0);
      manager.note_external_host_usage(ledger_key_, 0);
    }
  }

  Options options_;
  WorkspaceLayout workspace_layout_ = WorkspaceLayout::kAoS;
  RunStats stats_;
  std::uint32_t layout_b_ = 0;
  std::uint32_t ws_qubits_ = 0;
  std::uint64_t block_amplitudes_ = 0;
  std::uint64_t raw_block_bytes_ = 0;
  std::uint64_t ws_amplitudes_ = 0;
  std::uint64_t ws_valid_amplitudes_ = 0;
  std::uint64_t ws_bytes_ = 0;
  bool device_selected_ = false;
  hipStream_t stream_ = nullptr;
  void* workspace_ = nullptr;
  void* encoded_io_ = nullptr;
  std::uint64_t encoded_capacity_ = 0;
  std::unique_ptr<backend::hip::PlanarCodec> planar_codec_;
#if COMPQSIM_HIPSZ
  std::unique_ptr<backend::hip::HipSZCodecScratch> interleaved_scratch_;
  std::unique_ptr<backend::hip::MaxAbsScanner> interleaved_scanner_;
  void* zero_template_ = nullptr;
  compression::BlockMeta zero_template_meta_;
  double zero_template_bound_ = 0.0;
  bool zero_template_ready_ = false;
  bool interleaved_zero_build_ = false;
  std::chrono::steady_clock::time_point interleaved_started_;
#endif
  std::string planar_codec_name_;
  compression::PayloadLayout planar_codec_layout_ = compression::PayloadLayout::kPlanar;
  const void* planar_source_ = nullptr;
  EncodedResult ready_result_;
  std::uint64_t result_token_ = 0;
  bool result_consumed_ = false;
  bool collect_quality_ = false;
  bool exact_trial_ = false;
  double trial_bound_ = 0.0;
  std::size_t expected_trial_blocks_ = 0;
  std::vector<compression::BlockQuality> trial_quality_;
  std::vector<PinnedStaging::DownloadPending> pending_downloads_;
  std::unique_ptr<PinnedStaging> staging_;
  std::string ledger_key_;
  double host_submit_ms_ = 0.0;
  bool device_window_open_ = false;
  hipEvent_t device_start_ = nullptr;
  hipEvent_t device_end_ = nullptr;
};

}  // namespace

std::unique_ptr<ExecutionContext> create_execution_context(const Options& options,
                                                          const ExecutionPlan& plan) {
  return std::make_unique<HipExecutionContext>(options, plan);
}

std::unique_ptr<ExecutionContext> create_query_context(const Options& options,
                                                      const StateLayout& layout) {
  ExecutionPlan plan;
  plan.layout = layout;
  return std::make_unique<HipExecutionContext>(options, plan);
}

}  // namespace compqsim
