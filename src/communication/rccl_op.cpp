// RcclOp 异步传输完成状态机实现(Task 12):
// Gather -> Submitting(poll_submit) -> InFlight(Scatter+Event) -> Host commit -> Next wave/Done。
// 严格保护 op.committed 提交边界、读租约生命周期与异常作业级中止语义。
#include "communication/rccl_exchange_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>

#include "communication/mpi_internal.hpp"
#include "communication/mpi_session.hpp"
#include "core/errors.hpp"

namespace compqsim {
namespace communication {
namespace rccl_detail {

void RcclOp::fail_job(const char* what) {
  std::fprintf(stderr,
               "compqsim: rccl exchange rank %d round %llu wave %llu: %s "
               "(job abort 42)\n",
               owner->rank, static_cast<unsigned long long>(seq),
               static_cast<unsigned long long>(wave), what);
  std::fflush(stderr);
  session_abort(42);
}


void RcclOp::cleanup_prepare() {
  leases.release();
  for (auto& edge : in_edges) {
    for (auto& entry : edge.entries) {
      if (!entry.landing.null()) {
        owner->port->release_payload_handle(entry.landing);
        entry.landing = kNullBuffer;
      }
    }
  }
  lease_.reset();
}


void RcclOp::close_round() {
  if (round_open) {
    round_open = false;
    detail::note_exchange_round_closed();
    owner->op_open = false;
  }
}


void RcclOp::prepare_wave_plan() {
  plan.sends.clear();
  plan.recvs.clear();
  plan.recv_chunks.clear();
  std::uint64_t recv_slot = 0;
  for (auto& in : in_edges) {
    if (in.self) continue;
    const std::uint64_t chunk = in.slicer.take();
    plan.recv_chunks.push_back(chunk);
    if (chunk > 0) {
      plan.recvs.push_back(bulk::WaveIo{in.src, recv_slot, chunk});
      recv_slot += chunk;
    }
  }
  std::uint64_t send_slot = 0;
  for (auto& out : out_edges) {
    if (out.self) continue;
    const std::uint64_t chunk = out.slicer.take();
    if (chunk > 0) {
      plan.sends.push_back(bulk::WaveIo{out.dst, send_slot, chunk});
      send_slot += chunk;
    }
  }
  gather_out_idx = 0;
  gather_send_idx = 0;
  gather_copied = 0;
}


bool RcclOp::advance_gather() {
  auto* transport = owner->transport;
  auto* send_base = static_cast<std::byte*>(transport->send_arena());
  WaveCopies copies(*transport);
  while (gather_out_idx < out_edges.size()) {
    auto& out = out_edges[gather_out_idx];
    if (out.self) {
      ++gather_out_idx;
      continue;
    }
    // 边序与 sends 均按 dst 升序、每 dst 至多一条边:peer 不匹配即本边
    // 的 chunk 为零(无 WaveIo),直接跳过。
    if (gather_send_idx >= plan.sends.size() ||
        plan.sends[gather_send_idx].peer != out.dst) {
      ++gather_out_idx;
      continue;
    }
    const auto& io = plan.sends[gather_send_idx];
    const std::uint64_t chunk = io.bytes;
    while (gather_copied < chunk) {
      const auto& entry = out.entries[out.cursor_entry];
      const std::uint64_t avail = entry.meta.payload_len - out.cursor_off;
      if (avail == 0) {
        ++out.cursor_entry;
        out.cursor_off = 0;
        continue;
      }
      const std::uint64_t want = std::min(avail, chunk - gather_copied);
      const bool is_dev = entry.payload.tier == MemoryTier::kDevice &&
                          !entry.payload.null();
      const void* src = is_dev
                            ? owner->port->device_read(entry.payload)
                            : owner->port->host_read(entry.payload,
                                                     entry.meta.payload_len);
      const std::byte* src_ptr = static_cast<const std::byte*>(src) + out.cursor_off;
      std::byte* dst_ptr = send_base + io.arena_offset + gather_copied;
      std::uint64_t accepted = 0;
      if (is_dev) {
        copies.add(dst_ptr, src_ptr, want);
        accepted = want;
      } else {
        copies.flush();
        accepted = transport->copy_h2d(dst_ptr, src_ptr, want);
      }
      if (accepted == 0) return false;
      if (accepted > want) fail_job("copy_h2d accepted more bytes than requested");
      gather_copied += accepted;
      out.cursor_off += accepted;
      if (out.cursor_off == entry.meta.payload_len) {
        ++out.cursor_entry;
        out.cursor_off = 0;
      }
    }
    ++gather_out_idx;
    ++gather_send_idx;
    gather_copied = 0;
  }
  copies.flush();
  return true;
}


void RcclOp::submit_current_wave() {
  auto* transport = owner->transport;
  if (waves_total == 0) {
    queue_self_d2h();
    if (self_async_) {
      transport->record_event();
      phase = Phase::kInFlight;
    } else {
      phase = Phase::kDone;
    }
    return;
  }
  transport->submit_wave(plan.sends.data(), plan.sends.size(), plan.recvs.data(),
                         plan.recvs.size());
  if (!transport->submit_in_progress()) {
    queue_scatter();
    transport->record_event();
    phase = Phase::kInFlight;
  } else {
    phase = Phase::kSubmitting;
  }
}


const InEdge* RcclOp::self_in_edge() const {
  for (const auto& cand : in_edges) {
    if (cand.self) return &cand;
  }
  return nullptr;
}


std::uint64_t RcclOp::host_staging_bytes() const {
  std::uint64_t bytes = 0;
  for (const auto& edge : out_edges) {
    if (edge.self) continue;
    for (const auto& entry : edge.entries) {
      if (entry.meta.payload_len == 0) continue;
      const bool src_dev =
          entry.payload.tier == MemoryTier::kDevice && !entry.payload.null();
      if (!src_dev) bytes += entry.meta.payload_len;
    }
  }
  for (const auto& in : in_edges) {
    if (in.self) continue;
    for (const auto& entry : in.entries) {
      if (entry.landing.tier == MemoryTier::kHost) {
        bytes += entry.meta.payload_len;
      }
    }
  }
  const InEdge* self = self_in_edge();
  if (self != nullptr) {
    for (const auto& out : out_edges) {
      if (!out.self) continue;
      const std::size_t n = std::min(out.entries.size(), self->entries.size());
      for (std::size_t i = 0; i < n; ++i) {
        const auto& oe = out.entries[i];
        if (oe.meta.payload_len == 0) continue;
        const bool src_dev =
            oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
        const bool dst_dev = self->entries[i].landing.tier == MemoryTier::kDevice;
        if (src_dev != dst_dev) bytes += oe.meta.payload_len;
      }
    }
  }
  return bytes;
}


bool RcclOp::poll() {
  if (phase == Phase::kDone) return true;
  auto* transport = owner->transport;
  if (transport == nullptr) {
    phase = Phase::kDone;
    return true;
  }
  try {
    if (phase == Phase::kGather) {
      if (!advance_gather()) return false;
      if (wave == 0 && self_stage == SelfStage::kGather &&
          !advance_self_gather()) {
        return false;
      }
      submit_current_wave();
      return phase == Phase::kDone;
    }
    if (phase == Phase::kSubmitting) {
      if (!transport->poll_submit()) return false;
      queue_scatter();
      transport->record_event();
      phase = Phase::kInFlight;
      return false;
    }
    // kInFlight:事件推进期间持续检查 communicator 异步错误。
    // event_ready 内部排干 D2H tile 队列后才查波次事件。
    transport->check_async_error();
    if (!transport->event_ready()) return false;
    ++wave;
    if (wave < waves_total) {
      prepare_wave_plan();
      phase = Phase::kGather;
      return false;
    }
    phase = Phase::kDone;
    return true;
  } catch (const std::exception& e) {
    fail_job(e.what());
  } catch (...) {
    fail_job("unknown exception during exchange poll");
  }
}


std::vector<compression::CompressedBlock> RcclOp::complete() {
  if (finished) {
    throw std::invalid_argument("compqsim: rccl exchange: complete() called twice");
  }
  while (!poll()) {
    std::this_thread::yield();
  }
  // 结果容器已在 W 前按入边条目数预留:此处只做所有权转移,不分配。
  try {
    for (auto& in : in_edges) {
      for (auto& entry : in.entries) {
        compression::CompressedBlock block;
        block.id = entry.id;
        block.meta = entry.meta;
        block.payload = entry.landing;
        entry.landing = kNullBuffer;  // 所有权转移至结果块
        result_.push_back(std::move(block));
      }
    }
    leases.release();
    lease_.reset();
  } catch (const std::exception& e) {
    if (committed) fail_job(e.what());
    throw;
  }
  finished = true;
  close_round();
  return std::move(result_);
}


void RcclOp::abandon() {
  if (finished) return;
  if (committed) {
    fail_job("exchange operation abandoned after commitment");
  }
  owner->poisoned = true;
  cleanup_prepare();
  finished = true;
  close_round();
}


// 自边 gather(可恢复):out.entries 与对应 in.entries 同目录同序,借用自边
// OutEdge 的 cursor_entry/cursor_off 作进度(自边不走远端 gather)。全部
// entry 消费完成返回 true 并转入 kD2h;Host→Device 部分接受时返回 false。
bool RcclOp::advance_self_gather() {
  if (self_stage == SelfStage::kNone) {
    self_stage = SelfStage::kDone;
    return true;
  }
  if (self_stage != SelfStage::kGather) return true;
  const InEdge* in = self_in_edge();
  if (in == nullptr) throw_rccl("self edge without landing edge");
  auto* transport = owner->transport;
  for (auto& out : out_edges) {
    if (!out.self) continue;
    while (out.cursor_entry < out.entries.size()) {
      const auto& oe = out.entries[out.cursor_entry];
      const auto& ie = in->entries[out.cursor_entry];
      const std::uint64_t len = oe.meta.payload_len;
      if (len == 0 || out.cursor_off >= len) {
        ++out.cursor_entry;
        out.cursor_off = 0;
        continue;
      }
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      const std::uint64_t remaining = len - out.cursor_off;
      if (src_dev && dst_dev) {
        auto* dst = static_cast<std::byte*>(
                        owner->port->device_write(ie.landing, len)) +
                    out.cursor_off;
        const auto* src = static_cast<const std::byte*>(
                              owner->port->device_read(oe.payload)) +
                          out.cursor_off;
        transport->copy_d2d(dst, src, remaining);
        self_async_ = true;
        ++out.cursor_entry;
        out.cursor_off = 0;
      } else if (!src_dev && dst_dev) {
        auto* dst = static_cast<std::byte*>(
                        owner->port->device_write(ie.landing, len)) +
                    out.cursor_off;
        const auto* src = owner->port->host_read(oe.payload, len) + out.cursor_off;
        const std::uint64_t accepted = transport->copy_h2d(dst, src, remaining);
        if (accepted > remaining) fail_job("copy_h2d accepted more bytes than requested");
        self_async_ = true;
        out.cursor_off += accepted;
        if (accepted < remaining) return false;
        ++out.cursor_entry;
        out.cursor_off = 0;
      } else if (!src_dev && !dst_dev) {
        std::memcpy(owner->port->host_write(ie.landing, len) + out.cursor_off,
                    owner->port->host_read(oe.payload, len) + out.cursor_off,
                    static_cast<std::size_t>(remaining));
        ++out.cursor_entry;
        out.cursor_off = 0;
      } else {  // src_dev && !dst_dev:queue_self_d2h 处理
        ++out.cursor_entry;
        out.cursor_off = 0;
      }
    }
  }
  self_stage = SelfStage::kD2h;
  return true;
}

void RcclOp::queue_self_d2h() {
  if (self_stage != SelfStage::kD2h) return;
  self_stage = SelfStage::kDone;
  const InEdge* in = self_in_edge();
  if (in == nullptr) return;
  auto* transport = owner->transport;
  for (const auto& out : out_edges) {
    if (!out.self) continue;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
      const auto& oe = out.entries[i];
      const auto& ie = in->entries[i];
      if (oe.meta.payload_len == 0) continue;
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      if (src_dev && !dst_dev) {
        transport->copy_d2h(owner->port->host_write(ie.landing, ie.meta.payload_len),
                            owner->port->device_read(oe.payload), oe.meta.payload_len);
        self_async_ = true;
      }
    }
  }
}

void RcclOp::queue_scatter() {
  // recv arena → 落点:Device 落点同波批量 D2D 入队;Host 落点仅入队内部 D2H 队列
  // (transport 按 tile 打包/切片,record_event/event_ready 时排干)。
  auto* transport = owner->transport;
  WaveCopies copies(*transport);
  std::uint64_t slot = 0;
  std::size_t range = 0;
  for (auto& in : in_edges) {
    if (in.self) continue;
    const std::uint64_t chunk = plan.recv_chunks[range++];
    std::uint64_t remaining = chunk;
    std::uint64_t chunk_done = 0;
    while (remaining > 0) {
      auto& entry = in.entries[in.cursor_entry];
      const std::uint64_t avail = entry.meta.payload_len - in.cursor_off;
      if (avail == 0) {
        ++in.cursor_entry;
        in.cursor_off = 0;
        continue;
      }
      const std::uint64_t n = std::min(avail, remaining);
      const std::byte* arena_src =
          static_cast<const std::byte*>(transport->recv_arena()) + slot + chunk_done;
      if (entry.landing.tier == MemoryTier::kDevice) {
        void* dst = static_cast<std::byte*>(
                        owner->port->device_write(entry.landing, entry.meta.payload_len)) +
                    in.cursor_off;
        copies.add(dst, arena_src, n);
      } else {
        copies.flush();
        if (transport->staging_in_use() == 0) {
          throw_rccl("host landing without prepared pinned staging");
        }
        std::byte* dst = owner->port->host_write(entry.landing, entry.meta.payload_len) +
                         in.cursor_off;
        transport->copy_d2h(dst, arena_src, n);
      }
      chunk_done += n;
      remaining -= n;
      in.cursor_off += n;
      if (in.cursor_off == entry.meta.payload_len) {
        ++in.cursor_entry;
        in.cursor_off = 0;
      }
    }
    slot += chunk;
  }
  copies.flush();
  if (wave == 0) queue_self_d2h();
}

void RcclOp::queue_self_copies_sync() {
  // R==1 同步路径(port 批量原语;末尾统一同步流)。入队中途异常时必须先
  // 排干拷贝流再允许上层释放源/落点;排干失败则拷贝完成状态不可确认,
  // 直接作业级终止,禁止普通清理后继续执行。
  bool has_self_out = false;
  for (const auto& out : out_edges) has_self_out = has_self_out || out.self;
  if (!has_self_out) return;
  const InEdge* in = self_in_edge();
  if (in == nullptr) throw_rccl("self edge without landing edge");
  const ScratchBudget budget{owner->cfg.device_memory_budget_mb,
                              owner->cfg.host_memory_budget_mb};
  const int device_id = owner->cfg.device_id;
  try {
  for (const auto& out : out_edges) {
    if (!out.self) continue;
    for (std::size_t i = 0; i < out.entries.size(); ++i) {
      const auto& oe = out.entries[i];
      const auto& ie = in->entries[i];
      if (oe.meta.payload_len == 0) continue;
      const bool src_dev = oe.payload.tier == MemoryTier::kDevice && !oe.payload.null();
      const bool dst_dev = ie.landing.tier == MemoryTier::kDevice;
      if (src_dev && dst_dev) {
        const ScatterItem item{owner->port->device_write(ie.landing, ie.meta.payload_len), 0,
                               oe.meta.payload_len};
        owner->port->scatter_d2d(owner->cfg.device_id, owner->port->device_read(oe.payload),
                                 &item, 1, false, budget);
      } else if (!src_dev && dst_dev) {
        const ScatterItem item{owner->port->device_write(ie.landing, ie.meta.payload_len), 0,
                               oe.meta.payload_len};
        owner->port->scatter_h2d_batch(owner->cfg.device_id,
                                       owner->port->host_read(oe.payload, oe.meta.payload_len),
                                       &item, 1, budget);
      } else if (src_dev && !dst_dev) {
        const GatherItem item{owner->port->device_read(oe.payload), 0, oe.meta.payload_len};
        owner->port->gather_d2h_batch(owner->cfg.device_id,
                                      owner->port->host_write(ie.landing, ie.meta.payload_len),
                                      &item, 1, budget);
      } else {
        std::memcpy(owner->port->host_write(ie.landing, ie.meta.payload_len),
                    owner->port->host_read(oe.payload, oe.meta.payload_len),
                    oe.meta.payload_len);
      }
    }
  }
  } catch (...) {
    if (device_id >= 0) {
      try {
        owner->port->sync_copy_stream(device_id);
      } catch (...) {
        fail_job("single-rank copy drain failed after enqueue error");
      }
    }
    throw;
  }
  try {
    if (device_id >= 0) owner->port->sync_copy_stream(device_id);
  } catch (const std::exception& e) {
    fail_job(e.what());
  }
}


}  // namespace rccl_detail
}  // namespace communication
}  // namespace compqsim
