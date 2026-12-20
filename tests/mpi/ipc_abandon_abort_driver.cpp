// IPC receive abandonment / unpack failure regressions (np=2, CPU-only fake
// device):
// - default: rank 0 sends a device-resident block over IPC1; rank 1 polls the
//   receive requests to completion and then destroys the operation without
//   complete(). Release builds must detect the incoming IPC1 packet in the
//   completed receive buffers and abort instead of releasing buffers while
//   rank 0 waits for the acknowledgement. Contract builds abort before
//   readiness too.
// - unpack-error: rank 1 fails during scatter while rank 0 waits for its ack.
// - bidirectional-unpack-error: both ranks send device + inline-host blocks
//   over IPC; rank 1 fails after an asynchronous scatter has already been
//   submitted while it also has an outgoing IPC ack obligation in flight.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <compqsim/execution_session.hpp>
#include "communication/mpi_exchange.hpp"
#include "compression/block_format.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/memory_payload_port.hpp"

namespace {

class FakeIpcAllocator final : public compqsim::memory::DeviceAllocator {
 public:
  FakeIpcAllocator(int rank, bool fail_scatter, bool fail_scatter_h2d)
      : rank_(rank), fail_scatter_(fail_scatter), fail_scatter_h2d_(fail_scatter_h2d) {}
  void* allocate(std::uint64_t bytes) override {
    void* p = std::malloc(static_cast<std::size_t>(bytes ? bytes : 1));
    if (!p) throw compqsim::memory::DeviceOOMError("fake: allocate OOM");
    return p;
  }
  void deallocate(void* p) override { std::free(p); }
  std::uint64_t free_bytes() const override { return std::uint64_t{1} << 40; }
  std::uint64_t total_bytes() const override { return std::uint64_t{1} << 40; }
  void copy_d2h(const void* device, void* host, std::uint64_t bytes) override {
    std::memcpy(host, device, static_cast<std::size_t>(bytes));
  }
  void copy_h2d(const void* host, void* device, std::uint64_t bytes) override {
    std::memcpy(device, host, static_cast<std::size_t>(bytes));
  }
  bool supports_ipc() const override { return true; }
  std::uint32_t physical_id_hash() const override { return std::uint32_t(rank_ + 1); }
  bool can_access_peer_pci(std::uint32_t peer) const override {
    return peer != physical_id_hash();
  }
  void* allocate_ipc_buffer(std::uint64_t bytes,
                            compqsim::IpcMemHandle& handle_out) override {
    void* p = allocate(bytes);
    std::memset(handle_out.bytes.data(), rank_ + 1, handle_out.bytes.size());
    return p;
  }
  void free_ipc_buffer(void* p) override { deallocate(p); }
  void* open_ipc_buffer(const compqsim::IpcMemHandle&) override {
    return allocate(16);
  }
  void close_ipc_buffer(void* p) override { deallocate(p); }
  void gather_d2d(void*, const compqsim::GatherItem*, std::size_t,
                  const compqsim::ScratchBudget&) override {}
  void gather_d2h_batch(void*, const compqsim::GatherItem*, std::size_t,
                        const compqsim::ScratchBudget&) override {}
  void scatter_h2d_batch(const void*, const compqsim::ScatterItem*, std::size_t,
                         const compqsim::ScratchBudget&) override {
    if (fail_scatter_h2d_) throw std::runtime_error("injected h2d scatter failure");
  }
  void scatter_d2d(const void*, const compqsim::ScatterItem*, std::size_t, bool,
                   const compqsim::ScratchBudget&) override {
    if (fail_scatter_) throw std::runtime_error("injected scatter failure");
  }

 private:
  int rank_;
  bool fail_scatter_;
  bool fail_scatter_h2d_;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 1 || argv == nullptr) return 2;
  const std::string mode = argc > 1 ? argv[1] : "";
  const bool unpack_error = mode == "unpack-error";
  const bool bidirectional = mode == "bidirectional-unpack-error";
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const compqsim::ExecutionSessionInfo info =
      compqsim::initialize_execution_session(argc_ref, argv_ref);
  if (info.size != 2) {
    std::fprintf(stderr, "ipc abandon abort driver requires np=2\n");
    return 2;
  }
  auto& manager = compqsim::memory::MemoryManager::instance();
  manager.attach_device_allocator(
      0, std::make_unique<FakeIpcAllocator>(info.rank, unpack_error && info.rank == 1,
                                             bidirectional && info.rank == 1));

  compqsim::compression::CompressedBlock block;
  block.id = 42;
  block.meta.representation = compqsim::compression::Representation::kRaw;
  block.meta.amplitude_count = 8;
  block.meta.payload_len = 64;
  block.meta.params = compqsim::compression::RawParams{};
  block.payload = manager.allocate_payload(64, compqsim::MemoryTier::kDevice, 0);
  std::memset(manager.device_write(block.payload, 64), 0x5A, 64);

  compqsim::compression::CompressedBlock host_block;
  host_block.id = 43;
  host_block.meta.representation = compqsim::compression::Representation::kRaw;
  host_block.meta.amplitude_count = 8;
  host_block.meta.payload_len = 64;
  host_block.meta.params = compqsim::compression::RawParams{};
  host_block.payload = manager.allocate_payload(64);
  std::memset(manager.host_write(host_block.payload, 64), 0xA5, 64);

  compqsim::communication::ExchangeConfig cfg;
  cfg.device_id = 0;
  cfg.enable_device_ipc = true;
  compqsim::runtime::MemoryPayloadPort payload_port;
  compqsim::communication::MpiBlockExchange exchange(cfg, payload_port);

  if (bidirectional) {
    std::vector<compqsim::communication::OutboundBlocks> outbound;
    compqsim::communication::OutboundBlocks out;
    out.dst = 1 - info.rank;
    out.blocks.push_back(&block);
    out.blocks.push_back(&host_block);
    outbound.push_back(std::move(out));
    auto op = exchange.begin(std::move(outbound));
    if (info.rank == 0) {
      (void)op.complete();
      std::fprintf(stderr, "[rank 0] bidirectional sender did not abort\n");
      return 1;
    }
    try {
      (void)op.complete();
    } catch (const std::exception& e) {
      std::fprintf(stderr,
                   "[rank 1] did not abort: complete threw ordinary exception: %s\n",
                   e.what());
      return 1;
    }
    std::fprintf(stderr, "[rank 1] did not abort: complete unexpectedly returned\n");
    return 1;
  }

  if (info.rank == 0) {
    std::vector<compqsim::communication::OutboundBlocks> outbound;
    compqsim::communication::OutboundBlocks out;
    out.dst = 1;
    out.blocks.push_back(&block);
    outbound.push_back(std::move(out));
    auto op = exchange.begin(std::move(outbound));
    (void)op.complete();  // blocks waiting for the receiver acknowledgement
    std::fprintf(stderr, "[rank 0] sender did not abort\n");
    return 1;
  }
  if (unpack_error) {
    auto op = exchange.begin({});
    try {
      (void)op.complete();
    } catch (const std::exception& e) {
      std::fprintf(stderr,
                   "[rank 1] did not abort: complete threw ordinary exception: %s\n",
                   e.what());
      return 1;
    }
    std::fprintf(stderr, "[rank 1] did not abort: complete unexpectedly returned\n");
    return 1;
  }
  {
    auto op = exchange.begin({});
    while (!op.poll()) std::this_thread::yield();
    if (!op.complete_may_block()) {
      std::fprintf(stderr, "[rank 1] did not abort: complete_may_block missed incoming IPC\n");
      return 1;
    }
    // Leaving scope without complete() abandons the operation after the
    // IPC1 packet has arrived in the completed receive buffer.
  }
  std::fprintf(stderr, "[rank 1] receiver did not abort\n");
  return 1;
}
