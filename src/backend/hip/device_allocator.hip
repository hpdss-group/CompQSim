// DeviceAllocator 的 HIP 实现(MemoryManager 设备能力的唯一提供者;
// 链接期强符号 create_device_allocator 与执行上下文工厂同模式)。
// 分配/释放/容量查询按 device_id 隔离;拷贝原语为 ② 的安全点同步版
//(④随异步化演进)。调用方保证:释放/拷贝时无在途 stream 操作引用
// 该缓冲(窗口边界同步点之后)。
#include <hip/hip_runtime.h>

#include <memory>
#include <stdexcept>
#include <string>

#include "memory/device_allocator.hpp"

namespace compqsim {
namespace memory {
namespace {

void hip_check(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    throw std::runtime_error(std::string("compqsim: HIP ") + what +
                             " failed: " + hipGetErrorString(err));
  }
}

class HipDeviceAllocator final : public DeviceAllocator {
 public:
  explicit HipDeviceAllocator(int device_id) : device_id_(device_id) {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(allocator)");
  }

  void* allocate(std::uint64_t bytes) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(alloc)");
    void* p = nullptr;
    const hipError_t err = hipMalloc(&p, bytes);
    if (err == hipErrorOutOfMemory || err == hipErrorMemoryAllocation) {
      // 容量类失败单独分类:池的 OOM 恢复只认本类型,普通错误照旧上抛。
      throw DeviceOOMError(std::string("compqsim: HIP hipMalloc(pool) OOM: ") +
                           hipGetErrorString(err));
    }
    hip_check(err, "hipMalloc(pool)");
    return p;
  }

  void deallocate(void* p) override {
    if (p == nullptr) {
      return;
    }
    hip_check(hipSetDevice(device_id_), "hipSetDevice(free)");
    static_cast<void>(hipFree(p));  // 释放失败不可恢复:不抛出双杀
  }

  std::uint64_t free_bytes() const override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(info)");
    std::size_t free_b = 0;
    std::size_t total_b = 0;
    hip_check(hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo");
    return static_cast<std::uint64_t>(free_b);
  }

  std::uint64_t total_bytes() const override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(props)");
    hipDeviceProp_t props{};
    hip_check(hipGetDeviceProperties(&props, device_id_), "hipGetDeviceProperties");
    return static_cast<std::uint64_t>(props.totalGlobalMem);
  }

  void copy_d2h(const void* device, void* host, std::uint64_t bytes) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(d2h)");
    hip_check(hipMemcpy(host, device, bytes, hipMemcpyDeviceToHost), "hipMemcpy(D2H)");
  }

  void copy_d2d(void* dst, const void* src, std::uint64_t bytes) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(d2d)");
    hip_check(hipMemcpy(dst, src, bytes, hipMemcpyDeviceToDevice), "hipMemcpy(D2D)");
  }

  void copy_h2d(const void* host, void* device, std::uint64_t bytes) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(h2d)");
    hip_check(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice), "hipMemcpy(H2D)");
  }

 private:
  int device_id_;
};

}  // namespace

std::unique_ptr<DeviceAllocator> create_device_allocator(int device_id) {
  return std::make_unique<HipDeviceAllocator>(device_id);
}

}  // namespace memory
}  // namespace compqsim
