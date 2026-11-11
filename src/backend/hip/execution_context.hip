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
#include <cstdlib>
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
    const char* pipeline = std::getenv("COMPQSIM_S3_PIPELINE");
    if (pipeline && std::strcmp(pipeline, "0") != 0 && std::strcmp(pipeline, "1") != 0)
      throw std::invalid_argument("compqsim: COMPQSIM_S3_PIPELINE must be 0 or 1");
    pipeline_enabled_ = pipeline && pipeline[0] == '1';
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
      const bool lossy = compression::is_lossy_codec(options_.codec);
      const auto admission = device_admission();
      if (lossy) batch_width_ = select_batch_width(admission);
      stats_.native_batch_capacity_blocks = batch_width_;
      const std::uint64_t codec_estimate = lossy
          ? backend::hip::PlanarCodec::estimate_device_bytes(
              block_amplitudes_, workspace_layout_, options_.codec, batch_width_) : 0;
      const std::uint64_t io_estimate = lossy ? raw_block_bytes_ * std::max<std::size_t>(1, batch_width_) : 0;
      const std::uint64_t device_estimate = checked_sum(checked_sum(ws_bytes_, io_estimate), codec_estimate);
      // Select the original native width first. Both explicit A/B modes reserve
      // the same extra bank; an unavailable bank never reduces native width.
      const bool multigroup = std::any_of(plan.stages.begin(), plan.stages.end(), [&](const Stage& stage) {
        return layout_b_ + stage.inner.size() < plan.layout.num_qubits;
      });
      const bool second_bank = pipeline && multigroup && layout_b_ == 16 &&
          workspace_layout_ == WorkspaceLayout::kSoA && options_.codec == compression::kCodecPcodec &&
          batch_width_ == backend::hip::PlanarCodec::kPcodecBatchBlocks &&
          ws_bytes_ <= std::numeric_limits<std::uint64_t>::max() - device_estimate &&
          admission.fits(device_estimate + ws_bytes_);
      const auto resident_bytes = device_estimate + (second_bank ? ws_bytes_ : 0);
      const std::uint64_t native_host_estimate = lossy
          ? backend::hip::PlanarCodec::estimate_host_bytes(
              block_amplitudes_, workspace_layout_, options_.codec, batch_width_) : 0;
      const std::uint64_t host_estimate = checked_sum(raw_block_bytes_ * 4, native_host_estimate);
      require_device_capacity(device_estimate, admission);
      require_host_capacity(host_estimate);
      // Reserve the complete footprint before creating any private buffers.
      manager.note_external_device_usage(options_.device_id, ledger_key_, resident_bytes);
      manager.note_external_host_usage(ledger_key_, host_estimate);
      if (second_bank)
        hip_check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "create pipeline producer");
      else
        hip_check(hipStreamCreate(&stream_), "hipStreamCreate");
      hip_check(hipMalloc(&workspace_, ws_bytes_), "hipMalloc(workspace)");
      if (lossy) {
        hip_check(hipMalloc(&encoded_io_, io_estimate), "hipMalloc(encoded input)");
        encoded_capacity_ = io_estimate;
        planar_codec_ = std::make_unique<backend::hip::PlanarCodec>(
            block_amplitudes_, stream_, workspace_layout_, options_.codec, batch_width_);
        planar_codec_name_ = options_.codec;
        verify_codec_allocation(codec_estimate, native_host_estimate);
      }
      staging_ = std::make_unique<PinnedStaging>(raw_block_bytes_, stream_);
      if (second_bank) {
        hip_check(hipMalloc(&secondary_workspace_, ws_bytes_), "allocate second group workspace");
        hip_check(hipStreamCreateWithFlags(&gate_stream_, hipStreamNonBlocking), "create group gate stream");
        for (unsigned bank = 0; bank < 2; ++bank) {
          hip_check(hipEventCreateWithFlags(&gate_inputs_ready_[bank], hipEventDisableTiming),
                    "create group input fence");
          hip_check(hipEventCreateWithFlags(&gate_done_[bank], hipEventDisableTiming),
                    "create group gate fence");
        }
      }
      report_ledger();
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

  bool stage_pipeline_enabled() const noexcept override {
    return pipeline_enabled_ && secondary_workspace_;
  }

  void select_group_workspace(unsigned bank) override {
    if (bank > (secondary_workspace_ ? 1u : 0u))
      throw std::invalid_argument("compqsim: group workspace is unavailable");
    if (bank == workspace_bank_) return;
    if (gate_submission_active_ || (result_token_ != 0 && !result_consumed_))
      throw std::logic_error("compqsim: cannot switch an active group workspace");
    workspace_bank_ = bank;
  }

  void begin_overlap_gates() override {
    if (!gate_stream_) return;
    if (gate_submission_active_ || gate_wait_pending_[workspace_bank_])
      throw std::logic_error("compqsim: group gates already pending");
    ensure_device_window();
    hip_check(hipEventRecord(gate_inputs_ready_[workspace_bank_], stream_), "record group inputs");
    hip_check(hipStreamWaitEvent(gate_stream_, gate_inputs_ready_[workspace_bank_], 0),
              "wait for group inputs");
    gate_submission_active_ = true;
  }

  void end_overlap_gates() override {
    if (!gate_stream_) return;
    if (!gate_submission_active_) throw std::logic_error("compqsim: no group gate submission");
    hip_check(hipEventRecord(gate_done_[workspace_bank_], gate_stream_), "record group gates");
    gate_wait_pending_[workspace_bank_] = true;
    gate_submission_active_ = false;
  }

  bool overlap_gates_running(unsigned bank) override {
    if (!gate_stream_ || !gate_wait_pending_[bank]) return false;
    const auto status = hipEventQuery(gate_done_[bank]);
    if (status == hipErrorNotReady) return true;
    hip_check(status, "query group gate completion");
    return false;
  }

  void wait_overlap_gates() override {
    if (!gate_stream_ || !gate_wait_pending_[workspace_bank_]) return;
    hip_check(hipStreamWaitEvent(stream_, gate_done_[workspace_bank_], 0), "wait for group gates");
    gate_wait_pending_[workspace_bank_] = false;
  }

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
    planar_codec_->decode(meta, encoded_io_, output);
    stats_.codec_decode_ms += milliseconds_since(start);
    report_ledger();
  }

  std::size_t reload_group_native(std::uint64_t first_rank,
      const compression::CompressedBlock* const* blocks, std::size_t remaining) override {
    if (batch_width_ < 2 || encoded_capacity_ < batch_width_ * raw_block_bytes_) return 0;
    const auto layout = workspace_layout_ == WorkspaceLayout::kSoA
        ? compression::PayloadLayout::kPlanar : compression::PayloadLayout::kAoS;
    const auto limit = std::min(remaining, batch_width_);
    std::size_t count = 0;
    while (count < limit && blocks[count]->meta.codec == options_.codec &&
           blocks[count]->meta.layout == layout) ++count;
    if (count < 2) return 0;

    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    ensure_codec(options_.codec);
    auto& manager = memory::MemoryManager::instance();
    native_reload_items_.clear();
    native_reload_items_.reserve(count);
    for (std::size_t offset = 0; offset < count; ++offset) {
      const auto rank = first_rank + offset;
      const auto& block = *blocks[offset];
      const auto& meta = block.meta;
      const auto length = meta.payload_len;
      validate_upload(rank, meta, length);
      const void* payload = nullptr;
      if (block.payload.tier == MemoryTier::kDevice) {
        payload = manager.device_read(block.payload);
        if (!payload) throw std::invalid_argument("compqsim: null device block payload");
      } else {
        const auto* source = memory::block_payload_read(block);
        if (!source) throw std::invalid_argument("compqsim: null block payload");
        compression::validate_host_block_payload(meta, source, length);
        auto* destination = static_cast<std::byte*>(encoded_io_) + offset * raw_block_bytes_;
        staging_->upload_async(source, length, destination);
        payload = destination;
      }
      native_reload_items_.push_back({&meta, payload, slot_view(rank)});
      if constexpr (kProfiling) stats_.bytes_h2d += length;
    }
    if constexpr (kProfiling) host_submit_ms_ += submit_span_ms(t0);
    const auto started = std::chrono::steady_clock::now();
    const auto streams = planar_codec_->decode_native_batch(native_reload_items_);
    stats_.native_batched_reload_streams += streams;
    record_batch_width(count, streams);
    stats_.codec_decode_ms += milliseconds_since(started);
    report_ledger();
    return count;
  }

  void apply_gates_ws(const PreparedGate* gates, std::size_t count,
                      std::uint32_t ws_qubits) override {
    if (ws_qubits > ws_qubits_) throw std::invalid_argument("compqsim: gate workspace exceeds capacity");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    backend::hip::apply_gates(workspace_view(), std::uint64_t{1} << ws_qubits,
                              gates, count, gate_submission_stream(), workspace_layout_);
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
                         gate_submission_stream(), workspace_view(), ws_valid_amplitudes_, f);
    } else {
      hipLaunchKernelGGL((scale_working_set_kernel<WorkspaceLayout::kAoS>),
                         dim3(static_cast<unsigned>(blocks)), dim3(kStagingThreads), 0,
                         gate_submission_stream(), workspace_view(), ws_valid_amplitudes_, f);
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

  void append_zero_quality(std::size_t count) override {
    if (!collect_quality_ || exact_trial_ ||
        count > expected_trial_blocks_ - trial_quality_.size()) {
      throw std::logic_error("compqsim: skipped Zero quality is outside the active lossy trial");
    }
    // configure_trial reserved the complete stage; this cannot allocate.
    trial_quality_.resize(trial_quality_.size() + count);
  }

  std::vector<compression::BlockQuality> take_trial_quality() override {
    if (gate_submission_active_ || gate_wait_pending_[0] || gate_wait_pending_[1])
      throw std::logic_error("compqsim: stage quality requested before group gates were consumed");
    auto result = std::move(trial_quality_);
    trial_quality_ = {};
    collect_quality_ = false;
    expected_trial_blocks_ = 0;
    report_ledger();
    return result;
  }

  EncodedResult encode_block(std::uint64_t rank, std::uint32_t block_qubits) override {
    AsyncEncode state = begin_encode(rank, block_qubits);
    EncodedResult result;
    SpinBackoff backoff;
    while (!advance_encode(state, result)) backoff.pause();
    return result;
  }

  void prepare_group_encode_batch(std::uint64_t first_rank, std::uint64_t remaining) override {
    prepare_group_encode_batch(first_rank, remaining, nullptr, nullptr);
  }

  void prepare_group_encode_batch(std::uint64_t first_rank, std::uint64_t remaining,
                                  void (*after_submit)(void*), void* user) override {
    const auto bank = workspace_bank_;
    const auto check_bank = [&] {
      if (workspace_bank_ != bank || gate_submission_active_)
        throw std::logic_error("compqsim: gate callback did not restore the encoding workspace");
    };
    if (!collect_quality_ || exact_trial_ || !(trial_bound_ > 0.0) || layout_b_ != 16) return;
    if (encode_batch_next_ < encode_batch_inputs_.size()) {
      if (workspace_bank_ != encode_batch_bank_ || first_rank != encode_batch_first_rank_ + encode_batch_next_)
        throw std::logic_error("compqsim: batch ranks must be consumed in order");
      return;
    }
    if (remaining < 2 || (!batch_width_ && options_.codec == compression::kCodecPcodec))
      return;
    [[maybe_unused]] const auto t0 = profile_now();
    [[maybe_unused]] const auto prior_host_submit = host_submit_ms_;
    ensure_device_window();
    ensure_codec(options_.codec);
    const auto limit = batch_width_ ? batch_width_ : backend::hip::PlanarCodec::kScanBatchBlocks;
    const auto count = std::min<std::uint64_t>(remaining, limit);
    encode_batch_inputs_.clear();
    encode_batch_inputs_.reserve(count);
    for (std::uint64_t offset = 0; offset < count; ++offset)
      encode_batch_inputs_.push_back(backend::hip::as_const(slot_view(first_rank + offset)));
    const auto streams = planar_codec_->prepare_encode_batch(encode_batch_inputs_, trial_bound_,
                                                             after_submit, user);
    check_bank();
    stats_.native_batched_encode_streams += streams;
    record_batch_width(count, streams);
    encode_batch_first_rank_ = first_rank;
    encode_batch_bank_ = bank;
    encode_batch_next_ = 0;
    if constexpr (kProfiling)
      host_submit_ms_ += std::max(0.0, submit_span_ms(t0) - (host_submit_ms_ - prior_host_submit));
  }

  AsyncEncode begin_encode(std::uint64_t rank, std::uint32_t block_qubits) override {
    if (block_qubits != layout_b_)
      throw std::invalid_argument("compqsim: encode block geometry differs from the context");
    [[maybe_unused]] const auto t0 = profile_now();
    ensure_device_window();
    AsyncEncode state;
    state.ws_rank = rank;
    state.token = issue_result_token();
    const auto input = backend::hip::as_const(slot_view(rank));
    if (!collect_quality_) {
      if (workspace_layout_ == WorkspaceLayout::kSoA) {
        ensure_codec(options_.codec);
        planar_source_ = planar_codec_->pack_raw(input, block_amplitudes_);
      }
      state.phase = AsyncEncode::Phase::kRawReady;
      if constexpr (kProfiling) {
        ++stats_.encode_calls_raw;
        host_submit_ms_ += submit_span_ms(t0);
      }
      return state;
    }
    ensure_codec(options_.codec);
    const bool prepared = encode_batch_next_ < encode_batch_inputs_.size();
    if (prepared && (exact_trial_ || workspace_bank_ != encode_batch_bank_ ||
                     rank != encode_batch_first_rank_ + encode_batch_next_))
      throw std::logic_error("compqsim: prepared encode does not match the active trial");
    const auto encoded = prepared ? planar_codec_->encode_prepared(encode_batch_next_)
        : exact_trial_ ? planar_codec_->encode_raw(input) : planar_codec_->encode(input, trial_bound_);
    if (prepared) ++encode_batch_next_;
    if (encoded.quality.moments.nonfinite != 0)
      throw std::runtime_error("compqsim: non-finite amplitude in working set; simulation failed");
    compression::validate_block_meta(encoded.meta);
    ready_result_.meta = encoded.meta;
    ready_result_.length = encoded.meta.payload_len;
    ready_result_.token = state.token;
    ready_result_.ws_rank = rank;
    ready_result_.from_encoded_io = true;
    planar_source_ = encoded.device_payload;
    if (ready_result_.length != 0 && planar_source_ == nullptr)
      throw std::runtime_error("compqsim: encoder returned a null nonempty payload");
    stats_.native_compress_calls += encoded.stats.native_compress_calls;
    stats_.native_batched_scan_blocks += encoded.stats.prepared_scan;
    stats_.native_batched_quality_blocks += encoded.stats.prepared_quality;
    stats_.native_planes += encoded.stats.native_planes + encoded.stats.native_streams;
    stats_.abs_rejections += encoded.stats.abs_rejected ? 1 : 0;
    stats_.codec_compress_ms += encoded.stats.compress_ms;
    stats_.codec_validation_ms += encoded.stats.validation_ms;
    stats_.codec_prepare_ms += encoded.stats.prepare_ms;
    append_quality(encoded.quality);
    if constexpr (kProfiling) {
      // Count returned block results per trial, including later-rejected stages.
      // Exact Zero blocks are excluded; native plane attempts have a separate counter.
      if (compression::is_lossy_codec(encoded.meta.codec)) ++stats_.encode_calls_lossy;
      if (encoded.meta.codec == compression::kCodecRaw) ++stats_.encode_calls_raw;
      if (encoded.stats.raw_fallback) ++stats_.raw_fallbacks;
      host_submit_ms_ += submit_span_ms(t0);
    }
    report_ledger();
    state.phase = AsyncEncode::Phase::kReady;
    return state;
  }

  bool advance_encode(AsyncEncode& state, EncodedResult& out) override {
    if (state.token == 0 || state.token != result_token_ || result_consumed_) {
      throw std::invalid_argument("compqsim: stale encode state");
    }
    if (state.phase == AsyncEncode::Phase::kReady) {
      out = ready_result_;
      return true;
    }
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





  struct DeviceAdmission {
    std::uint64_t occupied, budget, available;
    bool fits(std::uint64_t required) const noexcept {
      return occupied <= budget && required <= budget - occupied && required <= available;
    }
  };

  DeviceAdmission device_admission() const {
    auto& manager = memory::MemoryManager::instance();
    const auto occupied = manager.device_occupied_bytes(options_.device_id);
    const auto budget = manager.device_budget_bytes(options_.device_id, options_.device_memory_budget_mb);
    // The physical reserve belongs to free memory, outside the user budget.
    std::size_t free = 0, total = 0;
    hip_check(hipMemGetInfo(&free, &total), "hipMemGetInfo(context admission)");
    const std::uint64_t reserve = std::max<std::uint64_t>(std::uint64_t{64} << 20, total / 20);
    return {occupied, budget, free > reserve ? free - reserve : 0};
  }

  void require_device_capacity(std::uint64_t required, const DeviceAdmission& capacity) const {
    if (!capacity.fits(required))
      throw std::invalid_argument("compqsim: device memory budget exceeded before context allocation: occupied " +
                                  std::to_string(capacity.occupied) + ", additional " + std::to_string(required) +
                                  ", budget " + std::to_string(capacity.budget));
  }

  void require_device_capacity(std::uint64_t required) const {
    require_device_capacity(required, device_admission());
  }

  bool host_capacity_fits(std::uint64_t additional) const {
    if (options_.host_memory_budget_mb == 0) return true;
    auto& manager = memory::MemoryManager::instance();
    const auto host = manager.global_accounting(MemoryTier::kHost);
    const auto occupied = checked_sum(checked_sum(host.reserved_in_use, host.reserved_idle_retained),
                                     checked_sum(manager.external_host_bytes(), manager.metadata_bytes()));
    const auto budget = options_.host_memory_budget_mb << 20;
    return occupied <= budget && additional <= budget - occupied;
  }

  void require_host_capacity(std::uint64_t additional) const {
    if (host_capacity_fits(additional)) return;
    memory::MemoryManager::instance().reclaim_idle(false);
    if (!host_capacity_fits(additional))
      throw std::invalid_argument("compqsim: host memory budget exceeded before context allocation");
  }

  void record_batch_width(std::size_t blocks, std::size_t streams) {
    if (streams)
      stats_.native_max_submitted_batch_blocks =
          std::max<std::uint64_t>(stats_.native_max_submitted_batch_blocks, blocks);
  }

  std::size_t select_batch_width(const DeviceAdmission& admission) const {
    using backend::hip::PlanarCodec;
    if (layout_b_ != 16 || options_.fidelity_error_budget == 0.0) return 0;
    const bool pcodec = options_.codec == compression::kCodecPcodec;
    const auto limit = std::min<std::uint64_t>(ws_amplitudes_ / block_amplitudes_,
        pcodec ? PlanarCodec::kPcodecBatchBlocks : PlanarCodec::kPfplBatchBlocks);
    // PFPL workers use scalar for singletons. Allocating two one-block slots
    // would therefore reserve workspaces without batching AoS packets.
    const auto minimum = pcodec ? 2u : 4u;
    for (std::size_t width = limit; width >= minimum; width = pcodec ? width - 1 : width / 2) {
      const auto codec_bytes = PlanarCodec::estimate_device_bytes(
          block_amplitudes_, workspace_layout_, options_.codec, width);
      const auto host_bytes = PlanarCodec::estimate_host_bytes(
          block_amplitudes_, workspace_layout_, options_.codec, width);
      const auto device = checked_sum(checked_sum(ws_bytes_, raw_block_bytes_ * width), codec_bytes);
      if (admission.fits(device) && host_capacity_fits(checked_sum(raw_block_bytes_ * 4, host_bytes)))
        return width;
    }
    return 0;
  }

  void verify_codec_allocation(std::uint64_t device_estimate, std::uint64_t host_estimate) const {
    if (planar_codec_->workspace_bytes() != device_estimate ||
        planar_codec_->host_workspace_bytes() != host_estimate) {
      throw std::runtime_error("compqsim: native codec allocation exceeded its reserved estimate");
    }
  }

  void ensure_payload_codec(const compression::BlockMeta& meta) {
    const auto layout = workspace_layout_ == WorkspaceLayout::kSoA
        ? compression::PayloadLayout::kPlanar : compression::PayloadLayout::kAoS;
    if (!compression::is_lossy_codec(meta.codec) || meta.layout != layout)
      throw std::invalid_argument("compqsim: packet layout differs from the selected profile");
    ensure_codec(meta.codec);
  }

  void ensure_codec(const std::string& codec) {
    if (planar_codec_ && planar_codec_name_ == codec) return;
    hip_check(hipStreamSynchronize(stream_), "drain before codec replacement");
    planar_codec_.reset();
    planar_codec_name_.clear();
    report_ledger();
    const auto width = codec == options_.codec ? batch_width_ : 0;
    const auto estimate = backend::hip::PlanarCodec::estimate_device_bytes(
        block_amplitudes_, workspace_layout_, codec, width);
    const auto host_estimate = backend::hip::PlanarCodec::estimate_host_bytes(
        block_amplitudes_, workspace_layout_, codec, width);
    const auto input_growth = encoded_capacity_ == 0 ? raw_block_bytes_ : 0;
    require_device_capacity(checked_sum(estimate, input_growth));
    require_host_capacity(host_estimate);
    auto& manager = memory::MemoryManager::instance();
    manager.note_external_device_usage(options_.device_id, ledger_key_,
        checked_sum(device_bytes(), checked_sum(estimate, input_growth)));
    manager.note_external_host_usage(ledger_key_, checked_sum(host_bytes(), host_estimate));
    try {
      if (input_growth) {
        hip_check(hipMalloc(&encoded_io_, input_growth), "allocate encoded input");
        encoded_capacity_ = input_growth;
      }
      planar_codec_ = std::make_unique<backend::hip::PlanarCodec>(
          block_amplitudes_, stream_, workspace_layout_, codec, width);
      planar_codec_name_ = codec;
      verify_codec_allocation(estimate, host_estimate);
    } catch (...) {
      planar_codec_.reset();
      planar_codec_name_.clear();
      if (input_growth && encoded_io_) {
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
    return (workspace_ ? ws_bytes_ : 0) + (secondary_workspace_ ? ws_bytes_ : 0) + encoded_capacity_ +
           (planar_codec_ ? planar_codec_->workspace_bytes() : 0);
  }

  std::uint64_t host_bytes() const {
    return (staging_ ? 4 * staging_->slot_bytes() : 0) +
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

  hipStream_t gate_submission_stream() const {
    return gate_submission_active_ ? gate_stream_ : stream_;
  }

  backend::hip::ComplexView workspace_view() const {
    void* workspace = workspace_bank_ == 0 ? workspace_ : secondary_workspace_;
    if (workspace_layout_ == WorkspaceLayout::kAoS)
      return {static_cast<float2*>(workspace), nullptr, nullptr};
    auto* real = static_cast<float*>(workspace);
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
    if (gate_stream_) static_cast<void>(hipStreamSynchronize(gate_stream_));
    staging_.reset();
    planar_codec_.reset();
    if (workspace_) static_cast<void>(hipFree(workspace_));
    if (secondary_workspace_) static_cast<void>(hipFree(secondary_workspace_));
    if (encoded_io_) static_cast<void>(hipFree(encoded_io_));
    if (device_start_) static_cast<void>(hipEventDestroy(device_start_));
    if (device_end_) static_cast<void>(hipEventDestroy(device_end_));
    for (unsigned bank = 0; bank < 2; ++bank) {
      if (gate_inputs_ready_[bank]) static_cast<void>(hipEventDestroy(gate_inputs_ready_[bank]));
      if (gate_done_[bank]) static_cast<void>(hipEventDestroy(gate_done_[bank]));
    }
    if (gate_stream_) static_cast<void>(hipStreamDestroy(gate_stream_));
    if (stream_) static_cast<void>(hipStreamDestroy(stream_));
    workspace_ = nullptr;
    secondary_workspace_ = nullptr;
    gate_stream_ = nullptr;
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
  hipStream_t gate_stream_ = nullptr;
  hipEvent_t gate_inputs_ready_[2]{};
  hipEvent_t gate_done_[2]{};
  bool gate_wait_pending_[2]{};
  bool gate_submission_active_ = false;
  bool pipeline_enabled_ = false;
  unsigned workspace_bank_ = 0;
  void* workspace_ = nullptr;
  void* secondary_workspace_ = nullptr;
  void* encoded_io_ = nullptr;
  std::uint64_t encoded_capacity_ = 0;
  std::unique_ptr<backend::hip::PlanarCodec> planar_codec_;
  std::string planar_codec_name_;
  std::size_t batch_width_ = 0;
  std::uint64_t encode_batch_first_rank_ = 0;
  unsigned encode_batch_bank_ = 0;
  std::size_t encode_batch_next_ = 0;
  std::vector<backend::hip::ConstComplexView> encode_batch_inputs_;
  std::vector<backend::hip::NativeDecodeItem> native_reload_items_;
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
