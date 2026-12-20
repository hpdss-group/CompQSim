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
#include "memory/scratch_peak_math.hpp"

namespace compqsim {
namespace memory {
namespace {

static_assert(sizeof(hipIpcMemHandle_t) == 64, "hipIpcMemHandle_t must be 64 bytes");

constexpr std::uint64_t kStagingCapBytes = std::uint64_t{16} << 20;   // 16 MiB
constexpr std::size_t kDirectMemcpyThreshold = 8;

inline std::uint64_t align16(std::uint64_t n) { return (n + 15ull) & ~15ull; }

// 设备显存分配的统一错误分类:OOM 类单独抛 DeviceOOMError(池恢复与
// 发送侧 gather 回落只认本类型),普通错误照旧上抛。宿主 pinned 分配
// 不得走此路(宿主 OOM 是普通 runtime_error,见 ensure_* )。
inline void hip_check_oom(hipError_t err, const char* what) {
  if (err == hipErrorOutOfMemory || err == hipErrorMemoryAllocation) {
    throw DeviceOOMError(std::string("compqsim: HIP ") + what + " OOM: " +
                         hipGetErrorString(err));
  }
  hip_check(err, what);
}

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
    try {
      hipDeviceProp_t props{};
      hip_check(hipGetDeviceProperties(&props, device_id_), "hipGetDeviceProperties(ipc)");
      pci_hash32_ = pci_hash32(props);
    } catch (...) {
      // Stream created above must not leak when the property query fails.
      static_cast<void>(hipStreamDestroy(copy_stream_));
      copy_stream_ = nullptr;
      throw;
    }
  }

  ~HipDeviceAllocator() override {
    // Never throw: a failed hipSetDevice leaves nothing safe to free.
    if (hipSetDevice(device_id_) != hipSuccess) return;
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
    hip_check_oom(err, "hipMalloc(pool)");
    return p;
  }

  void deallocate(void* p) override {
    if (p == nullptr) {
      return;
    }
    // Deallocation runs on teardown/reclaim paths where throwing would
    // terminate the process or skip ledger cleanup; mirror close_ipc_buffer.
    // A failed hipSetDevice leaves nothing safe to free, so skip the free
    // (and clear the pending error) instead of propagating an exception.
    if (hipSetDevice(device_id_) == hipSuccess) {
      static_cast<void>(hipFree(p));  // 释放失败不可恢复:不抛出双杀
    } else {
      static_cast<void>(hipGetLastError());
    }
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

  // 设备侧 meta 环 + staging 缓冲的当前容量(计入设备占用账本)。
  std::uint64_t scratch_bytes() const override {
    return static_cast<std::uint64_t>(meta_cap_bytes_ + d_staging_cap_);
  }

  // 宿主 pinned 镜像当前容量(meta 与 staging 各自独立增长,单调不减):
  // 计入 Host 占用账本,与设备侧容量同源同式。
  std::uint64_t pinned_host_bytes() const override {
    return static_cast<std::uint64_t>(meta_cap_bytes_ + h_staging_cap_);
  }

  ScratchPeak meta_scratch_peak(std::size_t meta_bytes) const override {
    return meta_growth_peak(meta_bytes);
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
    if (can == 0) return false;
    if (hipSetDevice(device_id_) != hipSuccess) {
      static_cast<void>(hipGetLastError());
      return false;
    }
    const hipError_t ep = hipDeviceEnablePeerAccess(peer_device_id, 0);
    if (ep != hipSuccess && ep != hipErrorPeerAccessAlreadyEnabled) {
      static_cast<void>(hipGetLastError());
      return false;
    }
    return true;
  }

  bool can_access_peer_pci(std::uint32_t peer_pci_hash) const override {
    if (peer_pci_hash == 0 || peer_pci_hash == pci_hash32_) return false;
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess) {
      static_cast<void>(hipGetLastError());
      return false;
    }
    for (int d = 0; d < dev_count; ++d) {
      if (d == device_id_) continue;
      hipDeviceProp_t props{};
      if (hipGetDeviceProperties(&props, d) != hipSuccess) {
        static_cast<void>(hipGetLastError());
        continue;
      }
      if (pci_hash32(props) == peer_pci_hash) {
        return can_access_peer(d);
      }
    }
    return false;
  }

  void* allocate_ipc_buffer(std::uint64_t bytes, IpcMemHandle& handle_out) override {
    hip_check(hipSetDevice(device_id_), "hipSetDevice(alloc_ipc)");
    void* p = nullptr;
    const hipError_t err = hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached);
    hip_check_oom(err, "hipExtMallocWithFlags(ipc)");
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

  void gather_d2d(void* dst_slab, const GatherItem* items, std::size_t count,
                  const ScratchBudget& budget) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(gather)");
    const std::size_t meta_bytes = count * sizeof(GatherItem);
    const std::size_t meta_off = allocate_meta_offset(meta_bytes, budget);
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

  void scatter_d2d(const void* src_slab,
                   const ScatterItem* items, std::size_t count, bool remote_slab,
                   const ScratchBudget& budget) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(scatter)");
    const auto copy_direct = [&] {
      for (std::size_t i = 0; i < count; ++i) {
        if (items[i].bytes == 0) continue;
        hip_check(hipMemcpyAsync(items[i].dst,
                                 static_cast<const unsigned char*>(src_slab) + items[i].src_offset,
                                 items[i].bytes, hipMemcpyDeviceToDevice, copy_stream_),
                  "hipMemcpyAsync(scatter item)");
      }
    };
    if (!remote_slab && count <= kDirectMemcpyThreshold) {
      copy_direct();
      return;
    }
    const auto launch_scatter_slice = [&](const ScatterItem* slice, std::size_t slice_count) {
      const std::size_t meta_bytes = slice_count * sizeof(ScatterItem);
      const std::size_t meta_off = allocate_meta_offset(meta_bytes, budget);
      auto* h_meta = static_cast<unsigned char*>(h_meta_pinned_) + meta_off;
      auto* d_meta = static_cast<unsigned char*>(d_meta_buf_) + meta_off;
      std::memcpy(h_meta, slice, meta_bytes);
      hip_check(hipMemcpyAsync(d_meta, h_meta, meta_bytes, hipMemcpyHostToDevice,
                               copy_stream_),
                "hipMemcpyAsync(scatter meta)");
      const unsigned grid = static_cast<unsigned>(std::min<std::size_t>(slice_count, 4096));
      hipLaunchKernelGGL(scatter_blocks_kernel, dim3(grid), dim3(256), 0, copy_stream_,
                         static_cast<const unsigned char*>(src_slab),
                         reinterpret_cast<const ScatterItem*>(d_meta), slice_count);
      hip_check(hipGetLastError(), "scatter_blocks_kernel");
    };
    // meta 扩容峰值不被预算接纳时:远端 uncached IPC 指针优先复用既有 meta 环
    // 分片走直连 kernel(避免 SDMA 回退),仅当尚无 meta 缓冲或本地小批量时直拷。
    const ScratchPeak meta_peak = meta_growth_peak(count * sizeof(ScatterItem));
    const bool kernel_ok = !scratch_reserve ||
                           scratch_reserve(meta_peak.device, meta_peak.host_pinned, budget);
    if (remote_slab && !kernel_ok && meta_cap_bytes_ >= sizeof(ScatterItem)) {
      const std::size_t max_slice = meta_cap_bytes_ / sizeof(ScatterItem);
      for (std::size_t off = 0; off < count; off += max_slice) {
        launch_scatter_slice(items + off, std::min(max_slice, count - off));
      }
      return;
    }
    if (!kernel_ok) {
      copy_direct();
      return;
    }
    launch_scatter_slice(items, count);
  }

  void gather_d2h_batch(void* host_dst, const GatherItem* items, std::size_t count,
                        const ScratchBudget& budget) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(gather_d2h)");
    auto* dst_host = static_cast<std::byte*>(host_dst);
    std::vector<GatherItem> chunk_dev;
    std::vector<std::uint64_t> chunk_host_offsets;
    std::uint64_t chunk_aligned = 0;
    const auto flush = [&]() {
      if (chunk_dev.empty()) return;
      // staging/meta 扩容峰值不被预算接纳时逐项直拷(zero scratch,与上方
      // 超大项直拷同一机制),紧预算下批量拷贝仍可完成而不突破配额。
      const ScratchPeak staging_peak = staging_growth_peak(chunk_aligned);
      const ScratchPeak meta_peak = meta_growth_peak(chunk_dev.size() * sizeof(GatherItem));
      const bool scratch_ok =
          !scratch_reserve ||
          scratch_reserve(staging_peak.device + meta_peak.device,
                          staging_peak.host_pinned + meta_peak.host_pinned, budget);
      if (!scratch_ok) {
        for (std::size_t k = 0; k < chunk_dev.size(); ++k) {
          hip_check(hipMemcpyAsync(dst_host + chunk_host_offsets[k], chunk_dev[k].src,
                                   chunk_dev[k].bytes, hipMemcpyDeviceToHost, copy_stream_),
                    "hipMemcpyAsync(gather_d2h direct)");
        }
        sync_copy_stream();
      } else {
        ensure_staging_buffers(chunk_aligned, budget);
        gather_d2d(d_staging_buf_, chunk_dev.data(), chunk_dev.size(), budget);
        hip_check(hipMemcpyAsync(h_staging_pinned_, d_staging_buf_, chunk_aligned,
                                 hipMemcpyDeviceToHost, copy_stream_),
                  "hipMemcpyAsync(gather_d2h)");
        sync_copy_stream();
        for (std::size_t k = 0; k < chunk_dev.size(); ++k) {
          std::memcpy(dst_host + chunk_host_offsets[k],
                      static_cast<const std::byte*>(h_staging_pinned_) + chunk_dev[k].dst_offset,
                      static_cast<std::size_t>(chunk_dev[k].bytes));
        }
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
                         std::size_t count, const ScratchBudget& budget) override {
    if (count == 0) return;
    hip_check(hipSetDevice(device_id_), "hipSetDevice(scatter_h2d)");
    const auto* src_host = static_cast<const std::byte*>(host_src);
    std::vector<ScatterItem> chunk_dev;
    std::vector<std::uint64_t> chunk_host_offsets;
    std::uint64_t chunk_aligned = 0;
    const auto flush = [&]() {
      if (chunk_dev.empty()) return;
      // 同 gather_d2h:扩容峰值不被接纳时逐项直拷 H2D,零工作区完成。
      const ScratchPeak staging_peak = staging_growth_peak(chunk_aligned);
      const ScratchPeak meta_peak = meta_growth_peak(chunk_dev.size() * sizeof(ScatterItem));
      const bool scratch_ok =
          !scratch_reserve ||
          scratch_reserve(staging_peak.device + meta_peak.device,
                          staging_peak.host_pinned + meta_peak.host_pinned, budget);
      if (!scratch_ok) {
        for (std::size_t k = 0; k < chunk_dev.size(); ++k) {
          hip_check(hipMemcpyAsync(chunk_dev[k].dst, src_host + chunk_host_offsets[k],
                                   chunk_dev[k].bytes, hipMemcpyHostToDevice, copy_stream_),
                    "hipMemcpyAsync(scatter_h2d direct)");
        }
      } else {
        ensure_staging_buffers(chunk_aligned, budget);
        for (std::size_t k = 0; k < chunk_dev.size(); ++k) {
          std::memcpy(static_cast<std::byte*>(h_staging_pinned_) + chunk_dev[k].src_offset,
                      src_host + chunk_host_offsets[k],
                      static_cast<std::size_t>(chunk_dev[k].bytes));
        }
        hip_check(hipMemcpyAsync(d_staging_buf_, h_staging_pinned_, chunk_aligned,
                                 hipMemcpyHostToDevice, copy_stream_),
                  "hipMemcpyAsync(scatter_h2d)");
        scatter_d2d(d_staging_buf_, chunk_dev.data(), chunk_dev.size(), false, budget);
      }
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
  // 扩容与峰值查询的唯一计算公式:返回 0 表示无需新分配(含回绕到环首复用)。
  // Rewind-aware: allocate_meta_offset syncs and rewinds the ring whenever
  // the slice does not fit the tail, so any slice that fits an empty ring
  // needs no growth — the quote must use the same rule or it overstates
  // growth (and, under a rejecting budget, diverges from allocation).
  std::size_t next_meta_capacity(std::size_t meta_bytes) const {
    return next_meta_capacity_for(meta_cap_bytes_, meta_bytes);
  }

  std::size_t allocate_meta_offset(std::size_t bytes, const ScratchBudget& budget) {
    const std::size_t aligned = static_cast<std::size_t>(align16(bytes));
    if (meta_used_bytes_ + aligned > meta_cap_bytes_) {
      if (meta_used_bytes_ > 0) {
        // Wait for in-flight copy_stream_ kernels reading earlier metadata
        // slices and rewind the ring first: a slice that fits an empty ring
        // needs no growth. Computing the growth target from the pre-rewind
        // occupancy would double a sub-16MiB ring and spuriously trip the
        // scratch budget on the sliced remote-scatter fallback path.
        sync_copy_stream();  // resets meta_used_bytes_ = 0
      }
      if (aligned > meta_cap_bytes_) {
        ensure_meta_buffers(next_meta_capacity(bytes), budget);
      }
    }
    const std::size_t off = meta_used_bytes_;
    meta_used_bytes_ += aligned;
    return off;
  }

  ScratchPeak meta_growth_peak(std::size_t meta_bytes) const {
    const std::size_t next_cap = next_meta_capacity(meta_bytes);
    return next_cap > 0 ? ScratchPeak{next_cap, next_cap} : ScratchPeak{};
  }

  ScratchPeak staging_growth_peak(std::uint64_t bytes) const {
    return staging_growth_peak_for(bytes, d_staging_cap_, h_staging_cap_, kStagingCapBytes);
  }

  // Monotonic scratch growth: allocate the new buffers first, free the old only after.
  // 分配前由管理器钩子按峰值复核预算(scratch_reserve),拒绝即抛
  // DeviceOOMError —— 扩容绝不静默突破配额。
  void ensure_meta_buffers(std::size_t new_cap, const ScratchBudget& budget) {
    if (new_cap <= meta_cap_bytes_) return;
    if (scratch_reserve && !scratch_reserve(new_cap, new_cap, budget)) {
      throw ScratchBudgetError("compqsim: HIP meta scratch growth exceeds memory budget");
    }
    void* new_host = nullptr;
    const hipError_t herr = hipHostMalloc(&new_host, new_cap, hipHostMallocDefault);
    if (herr == hipErrorOutOfMemory || herr == hipErrorMemoryAllocation) {
      // 宿主 pinned OOM 是宿主资源失败(普通错误类),不得冒充设备 OOM
      // 触发池恢复/发送回落等设备侧语义。
      throw HostOOMError(std::string("compqsim: HIP hipHostMalloc(meta) OOM: ") +
                         hipGetErrorString(herr));
    }
    hip_check(herr, "hipHostMalloc(meta)");
    void* new_dev = nullptr;
    const hipError_t err = hipMalloc(&new_dev, new_cap);
    if (err != hipSuccess) {
      static_cast<void>(hipHostFree(new_host));
      hip_check_oom(err, "hipMalloc(meta)");  // throws
    }
    if (h_meta_pinned_ != nullptr) static_cast<void>(hipHostFree(h_meta_pinned_));
    if (d_meta_buf_ != nullptr) static_cast<void>(hipFree(d_meta_buf_));
    h_meta_pinned_ = new_host;
    d_meta_buf_ = new_dev;
    meta_cap_bytes_ = new_cap;
    if (on_scratch_grown) on_scratch_grown();
  }

  void ensure_staging_buffers(std::uint64_t bytes, const ScratchBudget& budget) {
    const ScratchPeak peak = staging_growth_peak(bytes);
    if ((peak.device || peak.host_pinned) && scratch_reserve &&
        !scratch_reserve(peak.device, peak.host_pinned, budget)) {
      throw ScratchBudgetError("compqsim: HIP staging scratch growth exceeds memory budget");
    }
    // Allocate both replacements before committing either: failing the host
    // allocation after swapping the device buffer would leave the device and
    // pinned capacities (and the external ledger) describing different
    // generations. On any failure the old buffers stay untouched.
    void* new_dev = nullptr;
    if (peak.device) {
      const hipError_t err = hipMalloc(&new_dev, peak.device);
      hip_check_oom(err, "hipMalloc(staging)");
    }
    void* new_host = nullptr;
    if (peak.host_pinned) {
      const hipError_t herr = hipHostMalloc(&new_host, peak.host_pinned, hipHostMallocDefault);
      if (herr != hipSuccess) {
        if (new_dev != nullptr) static_cast<void>(hipFree(new_dev));
        if (herr == hipErrorOutOfMemory || herr == hipErrorMemoryAllocation) {
          throw HostOOMError(std::string("compqsim: HIP hipHostMalloc(staging) OOM: ") +
                             hipGetErrorString(herr));
        }
        hip_check(herr, "hipHostMalloc(staging)");  // throws
      }
    }
    if (peak.device) {
      if (d_staging_buf_ != nullptr) static_cast<void>(hipFree(d_staging_buf_));
      d_staging_buf_ = new_dev;
      d_staging_cap_ = peak.device;
    }
    if (peak.host_pinned) {
      if (h_staging_pinned_ != nullptr) static_cast<void>(hipHostFree(h_staging_pinned_));
      h_staging_pinned_ = new_host;
      h_staging_cap_ = peak.host_pinned;
    }
    if ((peak.device || peak.host_pinned) && on_scratch_grown) on_scratch_grown();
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
};

}  // namespace

std::unique_ptr<DeviceAllocator> create_device_allocator(int device_id) {
  return std::make_unique<HipDeviceAllocator>(device_id);
}

}  // namespace memory
}  // namespace compqsim
