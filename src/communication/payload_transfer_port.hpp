// PayloadTransferPort: communication 层与 memory 层之间的窄接口
// (步骤 4d 所有权注入)。communication 不再直调 MemoryManager 单例:
// 块载荷的租约访问与设备批量搬运经本接口,由 runtime 在
// 构造 RcclBlockExchange / LoopbackNetwork 时注入实现
// (src/runtime/memory_payload_port,唯一 MemoryManager 适配器)。
// 本头不包含任何 memory 头文件:搬运项共享 core/buffer_handle.hpp
// 的 POD 定义,通信/内存/设备层直接使用同一类型。
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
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
  // 回收 Host 闲置池以腾出预算空间(不触及在用块与 staging);返回回收字节数。
  virtual std::uint64_t reclaim_host_idle() { return 0; }
  // Capacity class used to group receive allocations.
  virtual std::uint64_t device_payload_capacity(std::uint64_t bytes) const { return bytes; }
  // 同一容量档的剩余落点数(含本次)只是合页提示;仍逐块准入、逐块归还,
  // 设备无可行路径时返回空句柄,由调用方降级 Host。
  virtual BufferHandle try_allocate_device_payload(std::uint64_t bytes, int device_id,
                                                   std::uint64_t budget_mb,
                                                   std::size_t remaining = 1) = 0;

  // ---- 设备存在性与批量搬运 ----
  virtual bool device_attached(int device_id) const = 0;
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

};

// 仅存活于本轮落点准备阶段。两次遍历保持目录顺序,不跨轮保存容量或句柄。
class DeviceLandingBatch {
 public:
  DeviceLandingBatch(PayloadTransferPort& port, int device_id, std::uint64_t budget_mb)
      : port_(port), device_id_(device_id), budget_mb_(budget_mb) {}

  void count(std::uint64_t bytes) {
    if (bytes && !budget_mb_) ++remaining_[port_.device_payload_capacity(bytes)];
  }

  BufferHandle allocate(std::uint64_t bytes, bool self) {
    const auto left = self || budget_mb_ ? 1 : remaining_.at(port_.device_payload_capacity(bytes))--;
    return port_.try_allocate_device_payload(bytes, device_id_, budget_mb_, left);
  }

 private:
  PayloadTransferPort& port_;
  int device_id_;
  std::uint64_t budget_mb_;
  std::map<std::uint64_t, std::size_t> remaining_;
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
