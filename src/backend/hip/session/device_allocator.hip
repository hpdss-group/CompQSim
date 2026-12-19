// DeviceAllocator 的 HIP 实现(MemoryManager 设备能力的唯一提供者;
// 链接期强符号 create_device_allocator 与执行上下文工厂同模式)。
// 分配/释放/容量查询按 device_id 隔离;拷贝原语为 ② 的安全点同步版
// (④随异步化演进)。调用方保证:释放/拷贝时无在途 stream 操作引用
// 该缓冲(窗口边界同步点之后)。
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/hip/hip_error.hpp"
#include "memory/device_allocator.hpp"

namespace compqsim {
namespace memory {
namespace {

static_assert(sizeof(hipIpcMemHandle_t) == 64, "hipIpcMemHandle_t must be 64 bytes");

constexpr std::uint64_t kStagingCapBytes = std::uint64_t{16} << 20;   // 16 MiB
constexpr std::uint64_t kRxChunkBytes = std::uint64_t{32} << 20;      // 32 MiB
constexpr std::size_t kMaxMetaCapBytes = std::size_t{16} << 20;       // 16 MiB
constexpr std::size_t kDirectMemcpyThreshold = 8;

inline std::uint64_t align16(std::uint64_t n) { return (n + 15ull) & ~15ull; }

// FNV-1a 32-bit over the PCI identity triple; 0 is reserved as "no hash".
inline std::uint32_t pci_hash32(const hipDeviceProp_t& props) {
  std::uint32_t h = 2166136261u;
  const auto mix = [&h](std::uint32_t v) {
    for (int i = 0; i < 4; ++i) {
      h ^= (v >> (8 * i)) & 0xFFu;
      h *= 16777619u;
    }
  };
  mix(static_cast<std::uint32_t>(props.pciDomainID));
  mix(static_cast<std::uint32_t>(props.pciBusID));
  mix(static_cast<std::uint32_t>(props.pciDeviceID));
  return h == 0 ? 1u : h;
}

__global__ void gather_blocks_kernel(unsigned char* __restrict__ dst_slab,
                                     const GatherItem* __restrict__ items,
                                     std::size_t count) {
  for (std::size_t i = blockIdx.x; i < count; i += gridDim.x) {
    const GatherItem& item = items[i];
    if (item.bytes == 0) continue;
    const auto* src = static_cast<const unsigned char*>(item.src);
    auto* dst = dst_slab + item.dst_offset;
    if (((uintptr_t(src) | uintptr_t(dst)) & 15u) == 0) {
      const std::size_t nvec = static_cast<std::size_t>(item.bytes) >> 4;
      const auto* src4 = reinterpret_cast<const uint4*>(src);
      auto* dst4 = reinterpret_cast<uint4*>(dst);
      for (std::size_t idx = threadIdx.x; idx < nvec; idx += blockDim.x) {
        dst4[idx] = src4[idx];
      }
      const std::size_t rem = static_cast<std::size_t>(item.bytes) & 15u;
      const std::size_t base = nvec << 4;
      for (std::size_t idx = threadIdx.x; idx < rem; idx += blockDim.x) {
        dst[base + idx] = src[base + idx];
      }
    } else {
      for (std::size_t idx = threadIdx.x; idx < item.bytes; idx += blockDim.x) {
        dst[idx] = src[idx];
      }
    }
  }
}

__global__ void scatter_blocks_kernel(const unsigned char* __restrict__ src_slab,
                                      const ScatterItem* __restrict__ items,
                                      std::size_t count) {
  for (std::size_t i = blockIdx.x; i < count; i += gridDim.x) {
    const ScatterItem& item = items[i];
    if (item.bytes == 0) continue;
    const auto* src = src_slab + item.src_offset;
    auto* dst = static_cast<unsigned char*>(item.dst);
    if (((uintptr_t(src) | uintptr_t(dst)) & 15u) == 0) {
      const std::size_t nvec = static_cast<std::size_t>(item.bytes) >> 4;
      const auto* src4 = reinterpret_cast<const uint4*>(src);
      auto* dst4 = reinterpret_cast<uint4*>(dst);
      for (std::size_t idx = threadIdx.x; idx < nvec; idx += blockDim.x) {
        dst4[idx] = src4[idx];
      }
      const std::size_t rem = static_cast<std::size_t>(item.bytes) & 15u;
      const std::size_t base = nvec << 4;
      for (std::size_t idx = threadIdx.x; idx < rem; idx += blockDim.x) {
        dst[base + idx] = src[base + idx];
      }
    } else {
      for (std::size_t idx = threadIdx.x; idx < item.bytes; idx += blockDim.x) {
        dst[idx] = src[idx];
      }
    }
  }
}

class HipDeviceAllocator final : public DeviceAllocator {
 public:
  explicit HipDeviceAllocator(int device_id) : device_id_(device_id) {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(allocator)");
    hip_check(hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking),
              "hipStreamCreateWithFlags(copy)");
    hipDeviceProp_t props{};
    hip_check(hipGetDeviceProperties(&props, device_id_), "hipGetDeviceProperties(ipc)");
    pci_hash32_ = pci_hash32(props);
  }

  ~HipDeviceAllocator() override {
    // Never throw: a failed hipSetDevice leaves nothing safe to free.
    if (hipSetDevice(device_id_) != hipSuccess) return;
    if (d_rx_slab_ != nullptr) static_cast<void>(hipFree(d_rx_slab_));
    if (d_staging_buf_ != nullptr) static_cast<void>(hipFree(d_staging_buf_));
    if (d_meta_buf_ != nullptr) static_cast<void>(hipFree(d_meta_buf_));
    if (h_staging_pinned_ != nullptr) static_cast<void>(hipHostFree(h_staging_pinned_));
    if (h_meta_pinned_ != nullptr) static_cast<void>(hipHostFree(h_meta_pinned_));
    if (copy_stream_ != nullptr) static_cast<void>(hipStreamDestroy(copy_stream_));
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

  void copy_h2d(const void* host, void* device, std::uint64_t bytes) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(h2d)");
    hip_check(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice), "hipMemcpy(H2D)");
  }

  bool supports_ipc() const override { return true; }

  std::uint32_t physical_id_hash() const override { return pci_hash32_; }

  bool can_access_peer(int peer_device_id) const override {
    if (peer_device_id < 0 || peer_device_id == device_id_) return false;
    int can = 0;
    if (hipDeviceCanAccessPeer(&can, device_id_, peer_device_id) != hipSuccess) {
      static_cast<void>(hipGetLastError());
      return false;
    }
    return can != 0;
  }

  void* allocate_ipc_buffer(std::uint64_t bytes, IpcMemHandle& handle_out) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(alloc_ipc)");
    void* p = nullptr;
    const hipError_t err = hipMalloc(&p, bytes);
    if (err == hipErrorOutOfMemory || err == hipErrorMemoryAllocation) {
      throw DeviceOOMError(std::string("compqsim: HIP hipMalloc(ipc) OOM: ") +
                           hipGetErrorString(err));
    }
    hip_check(err, "hipMalloc(ipc)");
    hipIpcMemHandle_t raw{};
    const hipError_t handle_err = hipIpcGetMemHandle(&raw, p);
    if (handle_err != hipSuccess) {
      static_cast<void>(hipFree(p));
      hip_check(handle_err, "hipIpcGetMemHandle");
    }
    std::memcpy(handle_out.bytes.data(), &raw, 64);
    return p;
  }

  void free_ipc_buffer(void* p) override { deallocate(p); }

  void* open_ipc_buffer(const IpcMemHandle& handle) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(open_ipc)");
    hipIpcMemHandle_t raw{};
    std::memcpy(&raw, handle.bytes.data(), 64);
    void* p = nullptr;
    hip_check(hipIpcOpenMemHandle(&p, raw, hipIpcMemLazyEnablePeerAccess),
              "hipIpcOpenMemHandle");
    return p;
  }

  void close_ipc_buffer(void* p) override {
    if (p == nullptr) return;
    if (hipSetDevice(device_id_) == hipSuccess) {
      static_cast<void>(hipIpcCloseMemHandle(p));
    }
  }

  void copy_d2d_async(const void* src, void* dst, std::uint64_t bytes) override {
    if (bytes == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(d2d)");
    hip_check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, copy_stream_),
              "hipMemcpyAsync(D2D)");
  }

  void gather_d2d(void* dst_slab, const GatherItem* items, std::size_t count) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(gather)");
    if (count <= kDirectMemcpyThreshold) {
      for (std::size_t i = 0; i < count; ++i) {
        if (items[i].bytes == 0) continue;
        hip_check(hipMemcpyAsync(static_cast<unsigned char*>(dst_slab) + items[i].dst_offset,
                                 items[i].src, items[i].bytes, hipMemcpyDeviceToDevice,
                                 copy_stream_),
                  "hipMemcpyAsync(gather item)");
      }
      return;
    }
    const std::size_t meta_bytes = count * sizeof(GatherItem);
    const std::size_t meta_off = allocate_meta_offset(meta_bytes);
    auto* h_meta = static_cast<unsigned char*>(h_meta_pinned_) + meta_off;
    auto* d_meta = static_cast<unsigned char*>(d_meta_buf_) + meta_off;
    std::memcpy(h_meta, items, meta_bytes);
    hip_check(hipMemcpyAsync(d_meta, h_meta, meta_bytes, hipMemcpyHostToDevice,
                             copy_stream_),
              "hipMemcpyAsync(gather meta)");
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(count, 4096));
    hipLaunchKernelGGL(gather_blocks_kernel, dim3(grid), dim3(256), 0, copy_stream_,
                       static_cast<unsigned char*>(dst_slab),
                       reinterpret_cast<const GatherItem*>(d_meta), count);
    hip_check(hipGetLastError(), "gather_blocks_kernel");
  }

  void scatter_d2d(const void* src_slab, std::uint64_t total_slab_bytes,
                   const ScatterItem* items, std::size_t count, bool remote_slab) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(scatter)");
    if (count <= kDirectMemcpyThreshold) {
      for (std::size_t i = 0; i < count; ++i) {
        if (items[i].bytes == 0) continue;
        hip_check(hipMemcpyAsync(items[i].dst,
                                 static_cast<const unsigned char*>(src_slab) + items[i].src_offset,
                                 items[i].bytes, hipMemcpyDeviceToDevice, copy_stream_),
                  "hipMemcpyAsync(scatter item)");
      }
      return;
    }
    if (remote_slab && total_slab_bytes > 0 && ensure_rx_chunk_slab(total_slab_bytes)) {
      const std::uint64_t chunk_cap = d_rx_slab_cap_;
      const auto* src_bytes = static_cast<const unsigned char*>(src_slab);
      struct RxChunk {
        std::uint64_t win_start = 0;
        std::uint64_t win_span = 0;
        std::size_t meta_begin = 0;
        std::size_t meta_count = 0;
      };
      std::vector<ScatterItem> rebased;
      rebased.reserve(count);
      std::vector<RxChunk> chunks;
      std::vector<ScatterItem> direct_large;

      bool have_chunk = false;
      std::uint64_t win_start = 0;
      std::uint64_t win_end = 0;
      std::size_t chunk_begin = 0;
      const auto flush_chunk = [&]() {
        if (!have_chunk) return;
        for (std::size_t k = chunk_begin; k < rebased.size(); ++k) {
          rebased[k].src_offset -= win_start;
        }
        chunks.push_back(RxChunk{win_start, win_end - win_start, chunk_begin,
                                 rebased.size() - chunk_begin});
        have_chunk = false;
      };
      for (std::size_t i = 0; i < count; ++i) {
        if (items[i].bytes == 0) continue;
        if (items[i].bytes > chunk_cap) {
          direct_large.push_back(items[i]);
          continue;
        }
        const std::uint64_t lo = items[i].src_offset;
        const std::uint64_t hi = lo + items[i].bytes;
        if (have_chunk) {
          const std::uint64_t new_lo = std::min(win_start, lo);
          const std::uint64_t new_hi = std::max(win_end, hi);
          if (new_hi - new_lo > chunk_cap) {
            flush_chunk();
          } else {
            win_start = new_lo;
            win_end = new_hi;
          }
        }
        if (!have_chunk) {
          win_start = lo;
          win_end = hi;
          chunk_begin = rebased.size();
          have_chunk = true;
        }
        rebased.push_back(items[i]);
      }
      flush_chunk();

      for (const ScatterItem& item : direct_large) {
        hip_check(hipMemcpyAsync(item.dst, src_bytes + item.src_offset, item.bytes,
                                 hipMemcpyDeviceToDevice, copy_stream_),
                  "hipMemcpyAsync(IPC rx large)");
      }
      if (!rebased.empty()) {
        const std::size_t meta_bytes = rebased.size() * sizeof(ScatterItem);
        const std::size_t meta_off = allocate_meta_offset(meta_bytes);
        auto* h_meta = static_cast<unsigned char*>(h_meta_pinned_) + meta_off;
        auto* d_meta = static_cast<unsigned char*>(d_meta_buf_) + meta_off;
        std::memcpy(h_meta, rebased.data(), meta_bytes);
        hip_check(hipMemcpyAsync(d_meta, h_meta, meta_bytes, hipMemcpyHostToDevice,
                                 copy_stream_),
                  "hipMemcpyAsync(scatter meta)");
        const auto* d_meta_base = reinterpret_cast<const ScatterItem*>(d_meta);
        for (const RxChunk& ch : chunks) {
          hip_check(hipMemcpyAsync(d_rx_slab_, src_bytes + ch.win_start, ch.win_span,
                                   hipMemcpyDeviceToDevice, copy_stream_),
                    "hipMemcpyAsync(IPC rx chunk)");
          const unsigned grid =
              static_cast<unsigned>(std::min<std::size_t>(ch.meta_count, 4096));
          hipLaunchKernelGGL(scatter_blocks_kernel, dim3(grid), dim3(256), 0, copy_stream_,
                             static_cast<const unsigned char*>(d_rx_slab_),
                             d_meta_base + ch.meta_begin, ch.meta_count);
        }
        hip_check(hipGetLastError(), "scatter_blocks_kernel(chunked)");
      }
      return;
    }
    const std::size_t meta_bytes = count * sizeof(ScatterItem);
    const std::size_t meta_off = allocate_meta_offset(meta_bytes);
    auto* h_meta = static_cast<unsigned char*>(h_meta_pinned_) + meta_off;
    auto* d_meta = static_cast<unsigned char*>(d_meta_buf_) + meta_off;
    std::memcpy(h_meta, items, meta_bytes);
    hip_check(hipMemcpyAsync(d_meta, h_meta, meta_bytes, hipMemcpyHostToDevice,
                             copy_stream_),
              "hipMemcpyAsync(scatter meta)");
    const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(count, 4096));
    hipLaunchKernelGGL(scatter_blocks_kernel, dim3(grid), dim3(256), 0, copy_stream_,
                       static_cast<const unsigned char*>(src_slab),
                       reinterpret_cast<const ScatterItem*>(d_meta), count);
    hip_check(hipGetLastError(), "scatter_blocks_kernel");
  }

  void gather_d2h_batch(void* host_dst, const GatherItem* items, std::size_t count) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(gather_d2h)");
    auto* dst_host = static_cast<std::byte*>(host_dst);
    std::vector<GatherItem> chunk_dev;
    std::vector<std::uint64_t> chunk_host_offsets;
    std::uint64_t chunk_aligned = 0;
    const auto flush = [&]() {
      if (chunk_dev.empty()) return;
      ensure_staging_buffers(chunk_aligned);
      gather_d2d(d_staging_buf_, chunk_dev.data(), chunk_dev.size());
      hip_check(hipMemcpyAsync(h_staging_pinned_, d_staging_buf_, chunk_aligned,
                               hipMemcpyDeviceToHost, copy_stream_),
                "hipMemcpyAsync(gather_d2h)");
      sync_copy_stream();
      for (std::size_t k = 0; k < chunk_dev.size(); ++k) {
        std::memcpy(dst_host + chunk_host_offsets[k],
                    static_cast<const std::byte*>(h_staging_pinned_) + chunk_dev[k].dst_offset,
                    static_cast<std::size_t>(chunk_dev[k].bytes));
      }
      chunk_dev.clear();
      chunk_host_offsets.clear();
      chunk_aligned = 0;
    };
    for (std::size_t i = 0; i < count; ++i) {
      if (items[i].bytes == 0) continue;
      const std::uint64_t aligned = align16(items[i].bytes);
      if (aligned > kStagingCapBytes) {
        flush();
        hip_check(hipMemcpyAsync(dst_host + items[i].dst_offset, items[i].src, items[i].bytes,
                                 hipMemcpyDeviceToHost, copy_stream_),
                  "hipMemcpyAsync(d2h large)");
        sync_copy_stream();
        continue;
      }
      if (chunk_aligned + aligned > kStagingCapBytes) flush();
      chunk_dev.push_back(GatherItem{items[i].src, chunk_aligned, items[i].bytes});
      chunk_host_offsets.push_back(items[i].dst_offset);
      chunk_aligned += aligned;
    }
    flush();
  }

  void scatter_h2d_batch(const void* host_src, const ScatterItem* items,
                         std::size_t count) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(scatter_h2d)");
    const auto* src_host = static_cast<const std::byte*>(host_src);
    std::vector<ScatterItem> chunk_dev;
    std::vector<std::uint64_t> chunk_host_offsets;
    std::uint64_t chunk_aligned = 0;
    const auto flush = [&]() {
      if (chunk_dev.empty()) return;
      ensure_staging_buffers(chunk_aligned);
      for (std::size_t k = 0; k < chunk_dev.size(); ++k) {
        std::memcpy(static_cast<std::byte*>(h_staging_pinned_) + chunk_dev[k].src_offset,
                    src_host + chunk_host_offsets[k],
                    static_cast<std::size_t>(chunk_dev[k].bytes));
      }
      hip_check(hipMemcpyAsync(d_staging_buf_, h_staging_pinned_, chunk_aligned,
                               hipMemcpyHostToDevice, copy_stream_),
                "hipMemcpyAsync(scatter_h2d)");
      scatter_d2d(d_staging_buf_, chunk_aligned, chunk_dev.data(), chunk_dev.size(), false);
      sync_copy_stream();
      chunk_dev.clear();
      chunk_host_offsets.clear();
      chunk_aligned = 0;
    };
    for (std::size_t i = 0; i < count; ++i) {
      if (items[i].bytes == 0) continue;
      const std::uint64_t aligned = align16(items[i].bytes);
      if (aligned > kStagingCapBytes) {
        flush();
        hip_check(hipMemcpyAsync(items[i].dst, src_host + items[i].src_offset, items[i].bytes,
                                 hipMemcpyHostToDevice, copy_stream_),
                  "hipMemcpyAsync(h2d large)");
        sync_copy_stream();
        continue;
      }
      if (chunk_aligned + aligned > kStagingCapBytes) flush();
      chunk_dev.push_back(ScatterItem{items[i].dst, chunk_aligned, items[i].bytes});
      chunk_host_offsets.push_back(items[i].src_offset);
      chunk_aligned += aligned;
    }
    flush();
  }

  void sync_copy_stream() override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(sync_copy)");
    hip_check(hipStreamSynchronize(copy_stream_), "hipStreamSynchronize(copy)");
    meta_used_bytes_ = 0;
  }

 private:
  std::size_t allocate_meta_offset(std::size_t bytes) {
    const std::size_t aligned = static_cast<std::size_t>(align16(bytes));
    if (meta_used_bytes_ + aligned > meta_cap_bytes_) {
      const std::size_t desired = std::min(
          kMaxMetaCapBytes,
          std::max({meta_used_bytes_ + aligned, meta_cap_bytes_ * 2, std::size_t{16384}}));
      if (meta_used_bytes_ > 0) {
        // Wait for in-flight copy_stream_ kernels reading earlier metadata slices.
        sync_copy_stream();  // resets meta_used_bytes_ = 0
      }
      if (desired > meta_cap_bytes_ || aligned > meta_cap_bytes_) {
        ensure_meta_buffers(std::max(desired, aligned));
      }
    }
    const std::size_t off = meta_used_bytes_;
    meta_used_bytes_ += aligned;
    return off;
  }

  // Monotonic scratch growth: allocate the new buffers first, free the old only after.
  void ensure_meta_buffers(std::size_t bytes) {
    if (bytes <= meta_cap_bytes_) return;
    const std::size_t new_cap = std::max({bytes, meta_cap_bytes_ * 2, std::size_t{4096}});
    void* new_host = nullptr;
    hip_check(hipHostMalloc(&new_host, new_cap, hipHostMallocDefault), "hipHostMalloc(meta)");
    void* new_dev = nullptr;
    const hipError_t err = hipMalloc(&new_dev, new_cap);
    if (err != hipSuccess) {
      static_cast<void>(hipHostFree(new_host));
      hip_check(err, "hipMalloc(meta)");
    }
    if (h_meta_pinned_ != nullptr) static_cast<void>(hipHostFree(h_meta_pinned_));
    if (d_meta_buf_ != nullptr) static_cast<void>(hipFree(d_meta_buf_));
    h_meta_pinned_ = new_host;
    d_meta_buf_ = new_dev;
    meta_cap_bytes_ = new_cap;
  }

  void ensure_staging_buffers(std::uint64_t bytes) {
    if (d_staging_cap_ < bytes) {
      const std::uint64_t new_cap =
          std::min(kStagingCapBytes, std::max(bytes, d_staging_cap_ * 2));
      void* p = nullptr;
      hip_check(hipMalloc(&p, new_cap), "hipMalloc(staging)");
      if (d_staging_buf_ != nullptr) static_cast<void>(hipFree(d_staging_buf_));
      d_staging_buf_ = p;
      d_staging_cap_ = new_cap;
    }
    if (h_staging_cap_ < bytes) {
      const std::uint64_t new_cap =
          std::min(kStagingCapBytes, std::max(bytes, h_staging_cap_ * 2));
      void* p = nullptr;
      hip_check(hipHostMalloc(&p, new_cap, hipHostMallocDefault), "hipHostMalloc(staging)");
      if (h_staging_pinned_ != nullptr) static_cast<void>(hipHostFree(h_staging_pinned_));
      h_staging_pinned_ = p;
      h_staging_cap_ = new_cap;
    }
  }

  bool ensure_rx_chunk_slab(std::uint64_t want_bytes) {
    const std::uint64_t target = std::min(want_bytes, kRxChunkBytes);
    if (d_rx_slab_cap_ >= target && d_rx_slab_ != nullptr) return true;
    const std::uint64_t candidates[] = {target, std::uint64_t{8} << 20, std::uint64_t{2} << 20};
    for (const std::uint64_t cand : candidates) {
      if (cand == 0 || cand > target) continue;
      if (d_rx_slab_cap_ >= cand && d_rx_slab_ != nullptr) return true;
      void* p = nullptr;
      if (hipMalloc(&p, cand) == hipSuccess) {
        if (d_rx_slab_ != nullptr) {
          // Ensure in-flight chunked scatters on copy_stream_ finish reading the old slab.
          sync_copy_stream();
          static_cast<void>(hipFree(d_rx_slab_));
        }
        d_rx_slab_ = p;
        d_rx_slab_cap_ = cand;
        return true;
      }
      static_cast<void>(hipGetLastError());
    }
    return d_rx_slab_ != nullptr && d_rx_slab_cap_ > 0;
  }

  int device_id_;
  hipStream_t copy_stream_ = nullptr;
  std::uint32_t pci_hash32_ = 0;
  void* h_meta_pinned_ = nullptr;
  void* d_meta_buf_ = nullptr;
  std::size_t meta_cap_bytes_ = 0;
  std::size_t meta_used_bytes_ = 0;
  void* d_staging_buf_ = nullptr;
  std::uint64_t d_staging_cap_ = 0;
  void* h_staging_pinned_ = nullptr;
  std::uint64_t h_staging_cap_ = 0;
  void* d_rx_slab_ = nullptr;
  std::uint64_t d_rx_slab_cap_ = 0;
};

}  // namespace

std::unique_ptr<DeviceAllocator> create_device_allocator(int device_id) {
  return std::make_unique<HipDeviceAllocator>(device_id);
}

}  // namespace memory
}  // namespace compqsim
