// MemoryPayloadPort:PayloadTransferPort 的唯一生产实现
// (步骤 4d 所有权注入的 runtime 侧适配器)。把 communication 窄
// 接口转发到 MemoryManager 单例与已挂载的 DeviceAllocator;
// communication 自此不再包含 memory 头文件。本 TU 固定实现
// communication::detail::memory_sets_empty(),使 mpi_session 无需直引
// memory 即可在契约构建下维持存储集合生命周期断言。
#pragma once

#include "communication/payload_transfer_port.hpp"

namespace compqsim {
namespace runtime {

class MemoryPayloadPort final : public communication::PayloadTransferPort {
 public:
  MemoryPayloadPort();

  const std::byte* block_payload_read(const compression::CompressedBlock& block) const override;
  const std::byte* host_read(const BufferHandle& handle, std::uint64_t len) const override;
  std::byte* host_write(const BufferHandle& handle, std::uint64_t len) override;
  const void* device_read(const BufferHandle& handle) const override;
  void* device_write(const BufferHandle& handle, std::uint64_t len) override;
  int device_id_of(const BufferHandle& handle) const override;

  void acquire_read_leases(const BufferHandle* handles, std::size_t count) override;
  void release_read_leases(const BufferHandle* handles, std::size_t count) override;
  std::uint64_t active_read_leases() const override;

  BufferHandle allocate_host_payload(std::uint64_t bytes) override;
  void release_payload_handle(const BufferHandle& handle) override;
  std::uint64_t host_occupied_bytes() const override;
  BufferHandle try_allocate_device_payload(std::uint64_t bytes, int device_id,
                                           std::uint64_t budget_mb) override;

  bool device_attached(int device_id) const override;
  bool device_supports_ipc(int device_id) const override;
  std::uint32_t device_physical_id_hash(int device_id) const override;
  bool device_can_access_peer_pci(int device_id, std::uint32_t peer_pci) const override;
  void sync_copy_stream(int device_id) override;
  void gather_d2h_batch(int device_id, void* host_dst, const GatherItem* items,
                        std::size_t count, const ScratchBudget& budget) override;
  void scatter_h2d_batch(int device_id, const void* host_src,
                         const ScatterItem* items, std::size_t count,
                         const ScratchBudget& budget) override;
  void scatter_d2d(int device_id, const void* src_slab,
                   const ScatterItem* items, std::size_t count,
                   bool remote_slab, const ScratchBudget& budget) override;
  bool try_gather_d2d(int device_id, void* dst_slab,
                      const GatherItem* items, std::size_t count,
                      const ScratchBudget& budget) override;

  void* try_allocate_ipc_slab(int device_id, const ScratchBudget& budget, const std::string& key,
                              std::uint64_t needed, std::uint64_t desired, std::size_t meta_bytes,
                              std::uint64_t& cap_out,
                              IpcMemHandle& handle_out) override;
  void release_ipc_slab(int device_id, const std::string& key, std::uint64_t cap,
                        void* ptr) override;
  bool admit_ipc_scratch(int device_id, const ScratchBudget& budget,
                         std::size_t meta_bytes) const override;
  void* open_ipc_buffer(int device_id, const IpcMemHandle& handle) override;
  void close_ipc_buffer(int device_id, void* ptr) override;

  void note_external_host_usage(const std::string& key, std::uint64_t bytes) override;
};

}  // namespace runtime
}  // namespace compqsim
