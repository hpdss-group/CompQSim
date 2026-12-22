#include "runtime/memory_payload_port.hpp"

#include <cstddef>
#include <cstring>
#include <type_traits>
#include <utility>

#include "communication/mpi_session.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"

namespace compqsim {
namespace runtime {
namespace {

memory::DeviceAllocator* require_allocator(int device_id) {
  auto* alloc = memory::MemoryManager::instance().device_allocator(device_id);
  if (alloc == nullptr) {
    throw std::runtime_error("compqsim: payload port: no device allocator attached for device " +
                             std::to_string(device_id));
  }
  return alloc;
}

}  // namespace

MemoryPayloadPort::MemoryPayloadPort() = default;

const std::byte* MemoryPayloadPort::block_payload_read(
    const compression::CompressedBlock& block) const {
  return memory::block_payload_read(block);
}
const std::byte* MemoryPayloadPort::host_read(const BufferHandle& handle,
                                              std::uint64_t len) const {
  return memory::MemoryManager::instance().host_read(handle, len);
}
std::byte* MemoryPayloadPort::host_write(const BufferHandle& handle, std::uint64_t len) {
  return memory::MemoryManager::instance().host_write(handle, len);
}
const void* MemoryPayloadPort::device_read(const BufferHandle& handle) const {
  return memory::MemoryManager::instance().device_read(handle);
}
void* MemoryPayloadPort::device_write(const BufferHandle& handle, std::uint64_t len) {
  return memory::MemoryManager::instance().device_write(handle, len);
}
int MemoryPayloadPort::device_id_of(const BufferHandle& handle) const {
  return memory::MemoryManager::instance().device_id_of(handle);
}

BufferHandle MemoryPayloadPort::allocate_host_payload(std::uint64_t bytes) {
  return memory::MemoryManager::instance().allocate_payload(bytes);
}
std::uint64_t MemoryPayloadPort::device_payload_capacity(std::uint64_t bytes) const {
  return memory::MemoryManager::round_capacity(bytes);
}
BufferHandle MemoryPayloadPort::try_allocate_device_payload(std::uint64_t bytes, int device_id,
                                                            std::uint64_t budget_mb,
                                                            std::size_t remaining) {
  return memory::MemoryManager::instance().try_allocate_device(bytes, device_id, budget_mb,
                                                               remaining);
}

bool MemoryPayloadPort::device_attached(int device_id) const {
  return memory::MemoryManager::instance().device_allocator(device_id) != nullptr;
}
void MemoryPayloadPort::sync_copy_stream(int device_id) {
  require_allocator(device_id)->sync_copy_stream();
}
void MemoryPayloadPort::gather_d2h_batch(int device_id, void* host_dst,
                                         const GatherItem* items,
                                         std::size_t count, const ScratchBudget& budget) {
  require_allocator(device_id)->gather_d2h_batch(host_dst, items, count, budget);
}
void MemoryPayloadPort::scatter_h2d_batch(int device_id, const void* host_src,
                                          const ScatterItem* items,
                                          std::size_t count, const ScratchBudget& budget) {
  require_allocator(device_id)->scatter_h2d_batch(host_src, items, count, budget);
}
void MemoryPayloadPort::scatter_d2d(int device_id, const void* src_slab,
                                    const ScatterItem* items,
                                    std::size_t count, bool remote_slab,
                                    const ScratchBudget& budget) {
  require_allocator(device_id)->scatter_d2d(src_slab, items, count, remote_slab, budget);
}


void MemoryPayloadPort::release_payload_handle(const BufferHandle& handle) {
  if (!handle.null()) memory::MemoryManager::instance().release_payload(handle);
}
std::uint64_t MemoryPayloadPort::host_occupied_bytes() const {
  return memory::MemoryManager::instance().host_usage().occupied_bytes();
}

std::uint64_t MemoryPayloadPort::reclaim_host_idle() {
  return memory::MemoryManager::instance().reclaim_idle(false);
}

void MemoryPayloadPort::acquire_read_leases(const BufferHandle* handles, std::size_t count) {
  auto& manager = memory::MemoryManager::instance();
  std::size_t acquired = 0;
  try {
    for (; acquired < count; ++acquired) manager.acquire_read_lease(handles[acquired]);
  } catch (...) {
    // 强异常安全:回滚已取得的 [0, acquired) 租约后重抛。
    for (std::size_t i = 0; i < acquired; ++i) manager.release_read_lease(handles[i]);
    throw;
  }
}
void MemoryPayloadPort::release_read_leases(const BufferHandle* handles, std::size_t count) {
  auto& manager = memory::MemoryManager::instance();
  for (std::size_t i = 0; i < count; ++i) manager.release_read_lease(handles[i]);
}
std::uint64_t MemoryPayloadPort::active_read_leases() const {
  return memory::MemoryManager::instance().active_read_leases();
}

}  // namespace runtime

namespace communication::detail {
// Fixed finalize storage-set guard implementation owned by the runtime
// adapter TU; communication headers stay memory-free.
bool memory_sets_empty() {
  return memory::MemoryManager::instance().sets_empty();
}
std::uint64_t memory_active_read_leases() {
  return memory::MemoryManager::instance().active_read_leases();
}
}  // namespace communication::detail
}  // namespace compqsim
