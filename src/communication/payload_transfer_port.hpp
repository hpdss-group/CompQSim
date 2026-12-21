// PayloadTransferPort: communication 层与 memory 层之间的窄接口
// (步骤 4d 所有权注入)。communication 不再直调 MemoryManager 单例:
// 块载荷的租约访问、设备批量搬运、IPC slab 生命周期与外部账本全部经
// 本接口,由 runtime 在构造 MpiBlockExchange / LoopbackNetwork 时注入
// 实现(src/runtime/memory_payload_port,唯一 MemoryManager 适配器)。
// 本头不包含任何 memory 头文件:搬运项与 IPC 句柄共享 core/buffer_handle.hpp
// 的 POD 定义,通信/内存/设备层直接使用同一类型。
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "compression/block_format.hpp"
#include "core/buffer_handle.hpp"

namespace compqsim {
namespace communication {

class PayloadTransferPort {
 public:
  virtual ~PayloadTransferPort() = default;

  // ---- 载荷访问(租约校验语义与 MemoryManager 同名接口一致)----
  virtual const std::byte* block_payload_read(
      const compression::CompressedBlock& block) const = 0;
  virtual const std::byte* host_read(const BufferHandle& handle, std::uint64_t len) const = 0;
  virtual std::byte* host_write(const BufferHandle& handle, std::uint64_t len) = 0;
  virtual const void* device_read(const BufferHandle& handle) const = 0;
  virtual void* device_write(const BufferHandle& handle, std::uint64_t len) = 0;
  virtual int device_id_of(const BufferHandle& handle) const = 0;

  // ---- 只读载荷租约(计数型;计划 C2;handles 已按 (slot,generation) 去重)----
  virtual void acquire_read_leases(const BufferHandle* handles, std::size_t count) = 0;
  virtual void release_read_leases(const BufferHandle* handles, std::size_t count) = 0;
  virtual std::uint64_t active_read_leases() const = 0;

  // ---- 分配 ----
  virtual BufferHandle allocate_host_payload(std::uint64_t bytes) = 0;
  // 归还一次性租约句柄(交换准备期失败清理用;块所有权句柄不得经此归还)。
  virtual void release_payload_handle(const BufferHandle& handle) = 0;
  // Host 账本当前占用(in-use+idle+external+metadata;staging 预算口径)。
  virtual std::uint64_t host_occupied_bytes() const = 0;
  // 无路径(预算/容量)时返回空句柄(调用方降级 Host),语义同
  // MemoryManager::try_allocate_device(remaining=1)。
  virtual BufferHandle try_allocate_device_payload(std::uint64_t bytes, int device_id,
                                                   std::uint64_t budget_mb) = 0;

  // ---- 设备存在性与批量搬运 ----
  virtual bool device_attached(int device_id) const = 0;
  virtual bool device_supports_ipc(int device_id) const = 0;
  virtual std::uint32_t device_physical_id_hash(int device_id) const = 0;
  virtual bool device_can_access_peer_pci(int device_id, std::uint32_t peer_pci) const = 0;
  virtual void sync_copy_stream(int device_id) = 0;
  virtual void gather_d2h_batch(int device_id, void* host_dst,
                                const GatherItem* items, std::size_t count,
                                const ScratchBudget& budget) = 0;
  virtual void scatter_h2d_batch(int device_id, const void* host_src,
                                 const ScatterItem* items, std::size_t count,
                                 const ScratchBudget& budget) = 0;
  virtual void scatter_d2d(int device_id, const void* src_slab,
                           const ScatterItem* items, std::size_t count,
                           bool remote_slab, const ScratchBudget& budget) = 0;
  // 发送侧 gather:仅预算/OOM 类拒绝返回 false(调用方回滚并回落 wire
  // 路径);其余失败按异常上抛。不向通信层泄漏 memory 异常类型。
  virtual bool try_gather_d2d(int device_id, void* dst_slab,
                              const GatherItem* items, std::size_t count,
                              const ScratchBudget& budget) = 0;

  // ---- IPC slab(登记/释放统一经 MemoryManager 台账,适配器转发)----
  virtual void* try_allocate_ipc_slab(int device_id, const ScratchBudget& budget,
                                      const std::string& key, std::uint64_t needed,
                                      std::uint64_t desired, std::size_t meta_bytes,
                                      std::uint64_t& cap_out, IpcMemHandle& handle_out) = 0;
  virtual void release_ipc_slab(int device_id, const std::string& key, std::uint64_t cap,
                                void* ptr) = 0;
  virtual bool admit_ipc_scratch(int device_id, const ScratchBudget& budget,
                                 std::size_t meta_bytes) const = 0;
  virtual void* open_ipc_buffer(int device_id, const IpcMemHandle& handle) = 0;
  virtual void close_ipc_buffer(int device_id, void* ptr) = 0;

  // ---- 外部账本 ----
  virtual void note_external_host_usage(const std::string& key, std::uint64_t bytes) = 0;
};

// RAII 只读租约集(计划 C2):构造时按 (slot, generation) 去重并取得,
// 析构/显式 release 按对释放。禁止跨 acquire 保存 CompressedBlock*:
// 本集只持有 BufferHandle 值拷贝。
class ReadLeaseSet {
 public:
  ReadLeaseSet() = default;
  ReadLeaseSet(PayloadTransferPort* port, std::vector<BufferHandle> handles)
      : port_(port), handles_(std::move(handles)) {
    std::sort(handles_.begin(), handles_.end(),
              [](const BufferHandle& a, const BufferHandle& b) {
                return a.slot != b.slot ? a.slot < b.slot
                                        : a.generation < b.generation;
              });
    handles_.erase(std::remove_if(handles_.begin(), handles_.end(),
                                  [](const BufferHandle& h) { return h.null(); }),
                   handles_.end());
    handles_.erase(std::unique(handles_.begin(), handles_.end(),
                               [](const BufferHandle& a, const BufferHandle& b) {
                                 return a.slot == b.slot &&
                                        a.generation == b.generation;
                               }),
                   handles_.end());
    if (port_ != nullptr && !handles_.empty()) {
      port_->acquire_read_leases(handles_.data(), handles_.size());
    }
  }
  ReadLeaseSet(const ReadLeaseSet&) = delete;
  ReadLeaseSet& operator=(const ReadLeaseSet&) = delete;
  ReadLeaseSet(ReadLeaseSet&& other) noexcept
      : port_(other.port_), handles_(std::move(other.handles_)) {
    other.port_ = nullptr;
    other.handles_.clear();
  }
  ReadLeaseSet& operator=(ReadLeaseSet&& other) noexcept {
    if (this != &other) {
      release();
      port_ = other.port_;
      handles_ = std::move(other.handles_);
      other.port_ = nullptr;
      other.handles_.clear();
    }
    return *this;
  }
  ~ReadLeaseSet() { release(); }

  void release() noexcept {
    if (port_ != nullptr && !handles_.empty()) {
      port_->release_read_leases(handles_.data(), handles_.size());
    }
    port_ = nullptr;
    handles_.clear();
  }
  bool armed() const noexcept { return port_ != nullptr && !handles_.empty(); }
  std::size_t size() const noexcept { return handles_.size(); }

 private:
  PayloadTransferPort* port_ = nullptr;
  std::vector<BufferHandle> handles_;
};

}  // namespace communication
}  // namespace compqsim
