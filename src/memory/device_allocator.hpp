// DeviceAllocator:MemoryManager 的设备能力接口(HIP-free 声明;
// 实现唯一存在于 backend/hip —— 链接期强符号,同 execution_context 工厂
// 模式)。MemoryManager 通过该隔离接口使用设备分配/查询能力,自身不含
// 任何设备头。真实实现在 backend/hip/session/device_allocator.hip,
// 经 MemoryManager::attach_device_allocator 挂载。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace compqsim {
namespace memory {

// 设备内存耗尽(容量类失败):hipMalloc 返回 OOM 类错误码时抛出。
// 继承 std::runtime_error —— 既有按基类捕获的调用方语义不变;池的
// OOM 恢复路径只捕获本类型,普通错误(runtime_error 直抛)不进入恢复。
class DeviceOOMError : public std::runtime_error {
 public:
  explicit DeviceOOMError(const std::string& what) : std::runtime_error(what) {}
};

// Opaque 64-byte handle wrapping hipIpcMemHandle_t (HIP-free).
struct IpcMemHandle {
  std::array<std::byte, 64> bytes{};
};

struct GatherItem {
  const void* src = nullptr;
  std::uint64_t dst_offset = 0;
  std::uint64_t bytes = 0;
};

struct ScatterItem {
  void* dst = nullptr;
  std::uint64_t src_offset = 0;
  std::uint64_t bytes = 0;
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
  // 安全点同步拷贝(②:窗口边界后使用;④随异步化演进)。
  virtual void copy_d2h(const void* device, void* host, std::uint64_t bytes) = 0;
  virtual void copy_h2d(const void* host, void* device, std::uint64_t bytes) = 0;

  virtual bool supports_ipc() const { return false; }
  virtual std::uint32_t physical_id_hash() const { return 0; }
  virtual bool can_access_peer(int /*peer_device_id*/) const { return false; }
  virtual void* allocate_ipc_buffer(std::uint64_t /*bytes*/, IpcMemHandle& /*handle_out*/) {
    throw std::runtime_error("compqsim: device IPC unsupported");
  }
  virtual void free_ipc_buffer(void* p) { deallocate(p); }
  virtual void* open_ipc_buffer(const IpcMemHandle& /*handle*/) {
    throw std::runtime_error("compqsim: device IPC unsupported");
  }
  virtual void close_ipc_buffer(void* /*p*/) {}
  virtual void copy_d2d_async(const void* /*src_device*/, void* /*dst_device*/,
                              std::uint64_t /*bytes*/) {
    throw std::runtime_error("compqsim: copy_d2d_async unsupported");
  }
  virtual void gather_d2d(void* /*dst_slab*/, const GatherItem* /*items*/,
                          std::size_t /*count*/) {
    throw std::runtime_error("compqsim: gather_d2d unsupported");
  }
  virtual void scatter_d2d(const void* /*src_slab*/, std::uint64_t /*total_slab_bytes*/,
                           const ScatterItem* /*items*/, std::size_t /*count*/,
                           bool /*remote_slab*/ = false) {
    throw std::runtime_error("compqsim: scatter_d2d unsupported");
  }
  virtual void gather_d2h_batch(void* host_dst, const GatherItem* items, std::size_t count) {
    auto* dst_bytes = static_cast<std::byte*>(host_dst);
    for (std::size_t i = 0; i < count; ++i) {
      if (items[i].bytes == 0) continue;
      copy_d2h(items[i].src, dst_bytes + items[i].dst_offset, items[i].bytes);
    }
  }
  virtual void scatter_h2d_batch(const void* host_src, const ScatterItem* items,
                                 std::size_t count) {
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
