// DeviceAllocator:MemoryManager 的设备能力接口(HIP-free 声明;
// 实现唯一存在于 backend/hip —— 链接期强符号,同 execution_context 工厂
// 模式)。MemoryManager 通过该隔离接口使用设备分配/查询能力,自身不含
// 任何设备头。①仅声明与挂载占位,②接入真实实现与设备池。
#pragma once

#include <cstdint>
#include <memory>

namespace compqsim {
namespace memory {

class DeviceAllocator {
 public:
  virtual ~DeviceAllocator() = default;

  // 分配设备内存(失败抛 std::runtime_error)。
  virtual void* allocate(std::uint64_t bytes) = 0;
  // 归还设备内存(调用前须保证无在途 stream 操作引用该缓冲)。
  virtual void deallocate(void* p) = 0;
  // 设备当前空闲/总容量字节(预算公式:可用空闲容量 = max(0, 空闲 − 安全余量))。
  virtual std::uint64_t free_bytes() const = 0;
  virtual std::uint64_t total_bytes() const = 0;
  // 安全点同步拷贝(②:窗口边界后使用;④随异步化演进)。
  virtual void copy_d2h(const void* device, void* host, std::uint64_t bytes) = 0;
  virtual void copy_d2d(void* dst, const void* src, std::uint64_t bytes) = 0;
  virtual void copy_h2d(const void* host, void* device, std::uint64_t bytes) = 0;
};

// 链接期工厂:HIP=OFF 时 stub 报错;ON 时强符号唯一存在于 compqsim_hip。
// device_id 隔离:不同设备各自持有分配器实例。
std::unique_ptr<DeviceAllocator> create_device_allocator(int device_id);

}  // namespace memory
}  // namespace compqsim
