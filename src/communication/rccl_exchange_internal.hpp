#pragma once
// RcclBlockExchange 内部共享结构与 RcclOp 异步状态机声明(Task 12):
// 协议准备/目录交换/波次 W 协商留在 rccl_exchange.cpp;
// RcclOp 异步传输完成状态机独立位于 rccl_op.cpp。
#include "communication/rccl_exchange.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "communication/bulk_wave_plan.hpp"
#include "communication/mpi_session.hpp"

namespace compqsim {
namespace communication {

struct RcclBlockExchange::State {
  bulk::DeviceBulkTransport* transport = nullptr;
  PayloadTransferPort* port = nullptr;
  RcclExchangeConfig cfg;
  std::shared_ptr<const ClusterTopology> topology;
  RcclBlockExchange::DirectoryStats directories;
  int rank = 0;
  int size = 1;
  bool op_open = false;
  bool poisoned = false;
  std::uint64_t round_seq = 0;
};

namespace rccl_detail {

constexpr std::uint64_t kStagingCapBytes = std::uint64_t{8} << 20;
// W-vote error bit: wave counts are bounded by kMaxWaves (<< 2^63), so the
// top bit of the single MAX allreduce unambiguously signals prepare failure.
constexpr std::uint64_t kVoteErrorBit = std::uint64_t{1} << 63;

[[noreturn]] inline void throw_rccl(const std::string& what) {
  throw std::runtime_error("compqsim: rccl exchange: " + what);
}

// 准备阶段错误记录:固定容量、首错优先、记录过程不分配内存。任何需要
// 动态字符串拼接的路径都不得出现在 NBX/投票前;致命路径直接 fail_job。
struct PrepareError {
  bool has = false;
  std::array<char, 256> message{};

  void set(const char* what) noexcept {
    if (has || what == nullptr || what[0] == '\0') return;
    has = true;
    std::snprintf(message.data(), message.size(), "%s", what);
  }
  void set(const std::exception& e) noexcept { set(e.what()); }
  const char* text() const noexcept { return message.data(); }
  std::string str() const { return has ? std::string(message.data()) : std::string{}; }
};

// 数据面只传载荷字节(信封唯一存在于 RCL1 目录);边内游标顺序推进,
// 每条目至多访问一次(O(B+W),非每波全量扫描)。
struct OutEntry {
  BlockId id = 0;
  compression::BlockMeta meta;
  BufferHandle payload;
};

struct OutEdge {
  int dst = -1;
  bool self = false;
  std::vector<OutEntry> entries;
  std::vector<std::byte> directory;
  std::uint64_t total = 0;  // 纯载荷总长
  WaveSlicer slicer;
  std::size_t cursor_entry = 0;
  std::uint64_t cursor_off = 0;  // 当前条目内载荷偏移
};

struct InEntry {
  BlockId id = 0;
  compression::BlockMeta meta;
  BufferHandle landing;
};

struct InEdge {
  int src = -1;
  bool self = false;
  std::vector<InEntry> entries;
  std::uint64_t total = 0;
  WaveSlicer slicer;
  std::size_t cursor_entry = 0;
  std::uint64_t cursor_off = 0;
};

// Only group disjoint slices of one gather or one scatter. Keep no pending
// descriptors across a host staging pause, a send, or the completion event.
class WaveCopies {
 public:
  explicit WaveCopies(bulk::DeviceBulkTransport& transport) : transport_(transport) {}

  void add(void* dst, const void* src, std::uint64_t bytes) {
    // Large contiguous transfers keep the native asynchronous copy path.
    if (bytes > (1u << 20)) {
      flush();
      transport_.copy_d2d(dst, src, bytes);
      return;
    }
    batch_.items[count_++] = {static_cast<const unsigned char*>(src),
                              static_cast<unsigned char*>(dst), static_cast<std::uint32_t>(bytes)};
    if (count_ == batch_.capacity) flush();
  }

  void flush() {
    if (!count_) return;
    transport_.copy_d2d_batch(batch_, count_);
    count_ = 0;
  }

 private:
  bulk::DeviceBulkTransport& transport_;
  bulk::DeviceCopyBatch batch_{};
  std::size_t count_ = 0;
};

struct WavePlan {
  std::vector<bulk::WaveIo> sends;
  std::vector<bulk::WaveIo> recvs;
  // 每条非自入边本波 chunk 长度(与迭代同序,含零块),供 scatter 对齐。
  // 发送侧零 chunk 边由 WaveIo 的 peer 序列缺项表达,gather 按 peer 匹配。
  std::vector<std::uint64_t> recv_chunks;
};


struct RcclOp final : ExchangeOperation::Impl {
  RcclBlockExchange::State* owner = nullptr;
  std::optional<bulk::ExclusiveTransportLease> lease_;  // begin 取得,complete/abandon 释放
  ReadLeaseSet leases;
  std::vector<OutEdge> out_edges;  // dst 升序
  std::vector<InEdge> in_edges;    // src 升序
  std::uint64_t waves_total = 0;
  std::uint64_t wave = 0;
  WavePlan plan;
  bool round_open = false;
  // W 成功票通过后置位:此后任何执行故障都直接作业级终止。单 rank 同步
  // 路径不经 W,不使用此标志(其设备入队中途异常由 queue_self_copies_sync
  // 先排干再重抛)。
  bool committed = false;
  std::uint64_t seq = 0;
  enum class Phase { kGather, kSubmitting, kInFlight, kDone };
  Phase phase = Phase::kDone;
  // 自边单一阶段:gather 只推进一次,H2D 暂停从原 entry/偏移恢复;
  // kD2h 表示 gather 已完成且 D2H 只入队一次。
  enum class SelfStage { kNone, kGather, kD2h, kDone };
  SelfStage self_stage = SelfStage::kNone;
  bool self_async_ = false;  // 自边已排队异步拷贝(H2D/D2D),waves==0 时需要事件
  // gather 最小进度(其余信息由 WavePlan 与 OutEdge 游标推导):
  std::size_t gather_out_idx = 0;      // out_edges 绝对下标
  std::size_t gather_send_idx = 0;     // plan.sends 下标(按 peer 与边序对齐)
  std::uint64_t gather_copied = 0;     // 当前 send chunk 已接受字节
  std::vector<compression::CompressedBlock> result_;  // W 前按已知块数预留


  [[noreturn]] void fail_job(const char* what);
  void cleanup_prepare();
  void close_round();
  void prepare_wave_plan();
  bool advance_gather();
  bool advance_self_gather();
  void queue_self_d2h();
  void queue_self_copies_sync();
  void queue_scatter();
  void submit_current_wave();
  const InEdge* self_in_edge() const;
  std::uint64_t host_staging_bytes() const;
  bool poll() override;
  std::vector<compression::CompressedBlock> complete() override;
  void abandon() override;
};

}  // namespace rccl_detail
}  // namespace communication
}  // namespace compqsim
