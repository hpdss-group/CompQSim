// DeviceAllocator:MemoryManager 的设备能力接口(HIP-free 声明;
// 实现唯一存在于 backend/hip —— 链接期强符号,同 execution_context 工厂
// 模式)。MemoryManager 通过该隔离接口使用设备分配/查询能力,自身不含
// 任何设备头。真实实现在 backend/hip/session/device_allocator.hip,
// 经 MemoryManager::attach_device_allocator 挂载。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

#include "core/buffer_handle.hpp"

namespace compqsim {
namespace memory {

// 设备内存耗尽(容量类失败):hipMalloc 返回 OOM 类错误码时抛出。
// 继承 std::runtime_error —— 既有按基类捕获的调用方语义不变;池的
// OOM 恢复路径只捕获本类型,普通错误(runtime_error 直抛)不进入恢复。
class DeviceOOMError : public std::runtime_error {
 public:
  explicit DeviceOOMError(const std::string& what) : std::runtime_error(what) {}
};

// Scratch growth rejected by the caller's explicit budget (not a physical OOM).
class ScratchBudgetError : public std::runtime_error {
 public:
  explicit ScratchBudgetError(const std::string& what) : std::runtime_error(what) {}
};

// Host pinned-memory allocation OOM (host resource failure, never device recovery).
class HostOOMError : public std::runtime_error {
 public:
  explicit HostOOMError(const std::string& what) : std::runtime_error(what) {}
};

// 分配器自有工作区(meta 环/staging 缓冲)扩容的峰值增量:扩容时新缓冲
// 先分配、旧缓冲后释放,峰值 = 当前容量(已入账)+ 本增量。device 为设备
// 字节,host_pinned 为宿主 pinned 镜像字节。
struct ScratchPeak {
  std::uint64_t device = 0;
  std::uint64_t host_pinned = 0;
};

class DeviceAllocator {
 public:
  virtual ~DeviceAllocator() = default;

  // 分配设备内存(设备容量耗尽抛 DeviceOOMError;其余失败抛 std::runtime_error)。
  virtual void* allocate(std::uint64_t bytes) = 0;
  // 归还设备内存(调用前须保证无在途 stream 操作引用该缓冲)。
  virtual void deallocate(void* p) = 0;
  // 设备当前空闲/总容量字节(预算公式:可用空闲容量 = max(0, 空闲 − 安全余量))。
  virtual std::uint64_t free_bytes() const = 0;
  virtual std::uint64_t total_bytes() const = 0;
  // 分配器自有会话级设备工作区(meta/staging 缓冲等)的当前容量:计入
  // 设备占用,使池准入不能把这部分物理容量重复卖出。默认 0;报告的是
  // 当前稳态容量,扩容瞬间的新旧共存不计(增长本身仍可能在底层分配处
  // 抛 OOM)。
  virtual std::uint64_t scratch_bytes() const { return 0; }
  // 工作区宿主 pinned 镜像的当前容量(meta/staging 的 pinned 侧):与
  // scratch_bytes 对偶,计入 Host 占用同一账本。默认 0。
  virtual std::uint64_t pinned_host_bytes() const { return 0; }
  // 服务指定规模的 gather/scatter/staging 需新分配的工作区峰值增量
  // (当前容量足够时为 0)。准入在分配前调用方登记/预检,扩容点复核同式。
  virtual ScratchPeak meta_scratch_peak(std::size_t /*meta_bytes*/) const { return {}; }
  // 扩容准入钩子安装(MemoryManager 挂载时调用):在新工作区缓冲分配前按
  // 峰值增量与当前操作显式预算复核,返回 false 时扩容点抛 ScratchBudgetError。
  // 未安装(无管理器所有权)时恒通过。钩子字段为 protected,外部经
  // install_scratch_hooks 安装,不得直接改写。
  void install_scratch_hooks(
      std::function<bool(std::uint64_t device_growth, std::uint64_t host_growth,
                         const ScratchBudget&)> reserve,
      std::function<void()> grown) {
    scratch_reserve = std::move(reserve);
    on_scratch_grown = std::move(grown);
  }

 protected:
  std::function<bool(std::uint64_t device_growth, std::uint64_t host_growth,
                     const ScratchBudget&)>
      scratch_reserve;
  // 宿主 pinned 工作区完成扩容后的记账通知(刷新 host_transient_peak)。
  std::function<void()> on_scratch_grown;

 public:
  // 安全点同步拷贝(②:窗口边界后使用;④随异步化演进)。
  virtual void copy_d2h(const void* device, void* host, std::uint64_t bytes) = 0;
  virtual void copy_h2d(const void* host, void* device, std::uint64_t bytes) = 0;

  virtual bool supports_ipc() const { return false; }
  virtual std::uint32_t physical_id_hash() const { return 0; }
  virtual bool can_access_peer(int /*peer_device_id*/) const { return false; }
  // 按物理 PCI 身份解析本进程可见设备并启用/校验对端 P2P 读访问(不假设
  // 各进程局部 device_id 编号一致)。
  virtual bool can_access_peer_pci(std::uint32_t /*peer_pci_hash*/) const { return false; }
  virtual void* allocate_ipc_buffer(std::uint64_t /*bytes*/, IpcMemHandle& /*handle_out*/) {
    throw std::runtime_error("compqsim: device IPC unsupported");
  }
  virtual void free_ipc_buffer(void* p) { deallocate(p); }
  virtual void* open_ipc_buffer(const IpcMemHandle& /*handle*/) {
    throw std::runtime_error("compqsim: device IPC unsupported");
  }
  virtual void close_ipc_buffer(void* /*p*/) {}
  virtual void gather_d2d(void* /*dst_slab*/, const GatherItem* /*items*/,
                          std::size_t /*count*/, const ScratchBudget& = {}) {
    throw std::runtime_error("compqsim: gather_d2d unsupported");
  }
  virtual void scatter_d2d(const void* /*src_slab*/,
                           const ScatterItem* /*items*/, std::size_t /*count*/,
                           bool /*remote_slab*/ = false,
                           const ScratchBudget& = {}) {
    throw std::runtime_error("compqsim: scatter_d2d unsupported");
  }
  virtual void gather_d2h_batch(void* host_dst, const GatherItem* items, std::size_t count,
                                const ScratchBudget& = {}) {
    auto* dst_bytes = static_cast<std::byte*>(host_dst);
    for (std::size_t i = 0; i < count; ++i) {
      if (items[i].bytes == 0) continue;
      copy_d2h(items[i].src, dst_bytes + items[i].dst_offset, items[i].bytes);
    }
  }
  virtual void scatter_h2d_batch(const void* host_src, const ScatterItem* items,
                                 std::size_t count, const ScratchBudget& = {}) {
    const auto* src_bytes = static_cast<const std::byte*>(host_src);
    for (std::size_t i = 0; i < count; ++i) {
      if (items[i].bytes == 0) continue;
      copy_h2d(src_bytes + items[i].src_offset, items[i].dst, items[i].bytes);
    }
  }
  virtual void sync_copy_stream() {}
};

// 链接期工厂:HIP=OFF 时 stub 报错;ON 时强符号唯一存在于 compqsim_hip。
// device_id 隔离:不同设备各自持有分配器实例。
std::unique_ptr<DeviceAllocator> create_device_allocator(int device_id);

}  // namespace memory
}  // namespace compqsim
