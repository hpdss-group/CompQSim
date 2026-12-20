// BufferHandle:编码载荷缓冲的本地分配身份(HIP-free;不拥有资源)。
//
// 核心约定:句柄是"分配身份"而非资源——MemoryManager 拥有全部物理缓冲;
// 持久块表项与操作(交换/组计算)持有租约。槽位每次租出/归还都会推进
// generation,陈旧句柄(旧 generation)经 MemoryManager 访问被拒,防止
// 误读复用后的缓冲(这是缓冲安全,不是每块数据版本)。
// Host/Device 访问接口分离:只有 Host 槽能取得可解引用指针,Device 数据
// 只经设备侧接口(上传/persist/拷贝)移动,不暴露统一裸地址。
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace compqsim {

namespace detail {

// 代次推进的唯一规则:递增一,回绕到 0(空句柄值)视为耗尽返回 nullopt。
// 租出、归还两个递增入口与回收重建发行共用此规则;耗尽的槽索引永久
// 退役(不再复用),不会与任何已发行或未来句柄同名。
inline std::optional<std::uint64_t> next_generation(std::uint64_t current) noexcept {
  if (current == std::numeric_limits<std::uint64_t>::max()) return std::nullopt;
  return current + 1;
}

}  // namespace detail

enum class MemoryTier : std::uint8_t {
  kHost = 0,
  kDevice = 1,
};

struct BufferHandle {
  std::uint32_t slot = 0;         // MemoryManager 槽位索引(0 合法;索引稳定性由管理器保证)
  std::uint64_t generation = 0;   // 分配身份:0 = 空句柄;非 0 为租约凭证
  std::uint64_t capacity = 0;     // 实际保留容量(字节,有界取整后)
  MemoryTier tier = MemoryTier::kHost;

  bool null() const noexcept { return generation == 0; }
};

inline constexpr BufferHandle kNullBuffer{};

// Opaque 64-byte IPC memory handle (HIP-free; device allocator fills raw bytes).
struct IpcMemHandle {
  std::array<std::byte, 64> bytes{};
};

// Batched device<->host copy descriptors shared by memory, communication and
// the device allocator. One definition avoids mirrored types and aliasing casts.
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

// 当前操作所属的显式预算(device/host,MiB;0 = 自动/不限):由每次
// 工作区操作(交换/编解码)的调用方逐次传递,不再依赖任何全局最近
// 绑定状态,多个交换器/上下文共存时互不污染。
struct ScratchBudget {
  std::uint64_t device_mb = 0;
  std::uint64_t host_mb = 0;
};

}  // namespace compqsim
