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
BufferHandle MemoryPayloadPort::try_allocate_device_payload(std::uint64_t bytes, int device_id,
                                                            std::uint64_t budget_mb) {
  return memory::MemoryManager::instance().try_allocate_device(bytes, device_id, budget_mb, 1);
}

bool MemoryPayloadPort::device_attached(int device_id) const {
  return memory::MemoryManager::instance().device_allocator(device_id) != nullptr;
}
bool MemoryPayloadPort::device_supports_ipc(int device_id) const {
  auto* alloc = memory::MemoryManager::instance().device_allocator(device_id);
  return alloc != nullptr && alloc->supports_ipc();
}
std::uint32_t MemoryPayloadPort::device_physical_id_hash(int device_id) const {
  return require_allocator(device_id)->physical_id_hash();
}
bool MemoryPayloadPort::device_can_access_peer_pci(int device_id, std::uint32_t peer_pci) const {
  return require_allocator(device_id)->can_access_peer_pci(peer_pci);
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
bool MemoryPayloadPort::try_gather_d2d(int device_id, void* dst_slab,
                                       const GatherItem* items,
                                       std::size_t count, const ScratchBudget& budget) {
  try {
    require_allocator(device_id)->gather_d2d(dst_slab, items, count, budget);
    return true;
  } catch (const memory::ScratchBudgetError&) {
    return false;  // 预算类拒绝:调用方回滚新 slab 并回落 wire
  } catch (const memory::DeviceOOMError&) {
    return false;  // 设备物理 OOM:同样回滚并回落 wire
  }
}

void* MemoryPayloadPort::try_allocate_ipc_slab(int device_id, const ScratchBudget& budget,
                                               const std::string& key, std::uint64_t needed,
                                               std::uint64_t desired, std::size_t meta_bytes,
                                               std::uint64_t& cap_out,
                                               IpcMemHandle& handle_out) {
  return memory::MemoryManager::instance().try_allocate_ipc_slab(
      device_id, budget, key, needed, desired, meta_bytes, cap_out, handle_out);
}
void MemoryPayloadPort::release_ipc_slab(int device_id, const std::string& key, std::uint64_t cap,
                                         void* ptr) {
  memory::MemoryManager::instance().release_ipc_slab(device_id, key, cap, ptr);
}
bool MemoryPayloadPort::admit_ipc_scratch(int device_id, const ScratchBudget& budget,
                                          std::size_t meta_bytes) const {
  return memory::MemoryManager::instance().admit_ipc_scratch(device_id, budget, meta_bytes);
}
void* MemoryPayloadPort::open_ipc_buffer(int device_id,
                                         const IpcMemHandle& handle) {
  return require_allocator(device_id)->open_ipc_buffer(handle);
}
void MemoryPayloadPort::close_ipc_buffer(int device_id, void* ptr) {
  require_allocator(device_id)->close_ipc_buffer(ptr);
}

void MemoryPayloadPort::release_payload_handle(const BufferHandle& handle) {
  if (!handle.null()) memory::MemoryManager::instance().release_payload(handle);
}
std::uint64_t MemoryPayloadPort::host_occupied_bytes() const {
  return memory::MemoryManager::instance().host_usage().occupied_bytes();
}

void MemoryPayloadPort::acquire_read_leases(const BufferHandle* handles, std::size_t count) {
  auto& manager = memory::MemoryManager::instance();
  for (std::size_t i = 0; i < count; ++i) manager.acquire_read_lease(handles[i]);
}
void MemoryPayloadPort::release_read_leases(const BufferHandle* handles, std::size_t count) {
  auto& manager = memory::MemoryManager::instance();
  for (std::size_t i = 0; i < count; ++i) manager.release_read_lease(handles[i]);
}
std::uint64_t MemoryPayloadPort::active_read_leases() const {
  return memory::MemoryManager::instance().active_read_leases();
}

void MemoryPayloadPort::note_external_host_usage(const std::string& key, std::uint64_t bytes) {
  memory::MemoryManager::instance().note_external_host_usage(key, bytes);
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
