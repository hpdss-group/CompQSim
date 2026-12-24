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
  std::uint64_t reclaim_host_idle() override;
  std::uint64_t device_payload_capacity(std::uint64_t bytes) const override;
  BufferHandle try_allocate_device_payload(std::uint64_t bytes, int device_id,
                                           std::uint64_t budget_mb,
                                           std::size_t remaining = 1) override;

  bool device_attached(int device_id) const override;
  void sync_copy_stream(int device_id) override;
  void gather_d2h_batch(int device_id, void* host_dst, const GatherItem* items,
                        std::size_t count, const ScratchBudget& budget) override;
  void scatter_h2d_batch(int device_id, const void* host_src,
                         const ScatterItem* items, std::size_t count,
                         const ScratchBudget& budget) override;
  void scatter_d2d(int device_id, const void* src_slab,
                   const ScatterItem* items, std::size_t count,
                   bool remote_slab, const ScratchBudget& budget) override;
};

}  // namespace runtime
}  // namespace compqsim
