// RCCL 大块驱动(extended 腿,np=2):b=28 单块 2 GiB 双向同时交换
// (rank0 设备源 → rank1,rank1 主机源 → rank0),分块全长校验和逐字节核对。
// 2 GiB 载荷对 payload_len u32 与波次游标是溢出边界(计划 Step 2 extended 项)。
#include <cstdio>
#include <cstdint>
#include <deque>
#include <vector>

#include <compqsim/execution_session.hpp>
#include "backend/execution_context.hpp"
#include "communication/exchange.hpp"
#include "communication/mpi_session.hpp"
#include "communication/rccl_exchange.hpp"
#include "memory/device_allocator.hpp"
#include "memory/memory_manager.hpp"
#include "runtime/device_binding.hpp"
#include "runtime/memory_payload_port.hpp"
#include "runtime/transport_setup.hpp"
#include "support/block_fixture.hpp"

namespace comm = compqsim::communication;
namespace cf = compqsim::compression;
namespace mem = compqsim::memory;
using Block = cf::CompressedBlock;

namespace {

std::byte pattern_at(std::uint64_t seed, std::uint64_t i) {
  return static_cast<std::byte>(
      static_cast<unsigned char>((seed * 2654435761ull >> 32) ^ (i >> 3) ^ (i & 0xFFu)));
}

constexpr std::uint64_t kChunk = std::uint64_t{1} << 20;

std::uint64_t fnv_block(const Block& block, mem::DeviceAllocator* alloc) {
  auto& mgr = mem::MemoryManager::instance();
  const std::uint64_t len = block.meta.payload_len;
  std::uint64_t h = 1469598103934665603ull;
  std::vector<std::byte> buf(static_cast<std::size_t>(kChunk));
  const auto mix = [&h](const std::byte* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
      h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(p[i]));
      h *= 1099511628211ull;
    }
  };
  if (block.payload.tier == compqsim::MemoryTier::kDevice) {
    const auto* src = static_cast<const std::byte*>(mgr.device_read(block.payload));
    for (std::uint64_t off = 0; off < len; off += kChunk) {
      alloc->copy_d2h(src + off, buf.data(), static_cast<std::size_t>(kChunk));
      mix(buf.data(), static_cast<std::size_t>(kChunk));
    }
  } else {
    const std::byte* src = mgr.host_read(block.payload, len);
    for (std::uint64_t off = 0; off < len; off += kChunk) {
      mix(src + off, static_cast<std::size_t>(kChunk));
    }
  }
  return h;
}

std::uint64_t fnv_expected(std::uint64_t seed, std::uint64_t len) {
  std::uint64_t h = 1469598103934665603ull;
  std::vector<std::byte> buf(static_cast<std::size_t>(kChunk));
  for (std::uint64_t off = 0; off < len; off += kChunk) {
    for (std::size_t i = 0; i < buf.size(); ++i) {
      buf[i] = pattern_at(seed, off + i);
    }
    for (const std::byte b : buf) {
      h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(b));
      h *= 1099511628211ull;
    }
  }
  return h;
}

}  // namespace

int main(int argc, char** argv) {
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const auto info = compqsim::initialize_execution_session(argc_ref, argv_ref);
  const int rank = info.rank;
  const int size = info.size;
  if (size != 2) {
    std::fprintf(stderr, "rccl_large_driver requires np=2 (got %d)\n", size);
    compqsim::finalize_execution_session();
    return 2;
  }
  const int visible = compqsim::available_device_count();
  if (visible < 1) {
    std::printf("[rank %d] SKIP: no visible device\n", rank);
    compqsim::finalize_execution_session();
    return 77;
  }
  const int dev = compqsim::resolve_device_id(-1, visible, info.local_rank);
  {
    compqsim::runtime::SessionTransportRequest request;
    request.device_id = dev;
    compqsim::runtime::ensure_session_transport(request);
  }
  auto* transport = comm::detail::session_bulk_slot().transport.get();
  auto& mgr = mem::MemoryManager::instance();
  if (mgr.device_allocator(dev) == nullptr) {
    mgr.attach_device_allocator(dev, mem::create_device_allocator(dev));
  }
  auto* alloc = mgr.device_allocator(dev);
  compqsim::runtime::MemoryPayloadPort port;
  comm::RcclExchangeConfig cfg;
  cfg.device_id = dev;
  comm::RcclBlockExchange exchange(transport, &port, cfg);

  const std::uint32_t len = std::uint32_t{2} << 30;  // 2 GiB (b=28)
  const std::uint64_t id = 424242 + static_cast<std::uint64_t>(rank);
  Block block;
  block.id = id;
  block.meta = compqsim::test::raw_meta(len / 8, len);
  std::vector<std::byte> chunk(static_cast<std::size_t>(kChunk));
  if (rank == 0) {
    auto handle = mgr.try_allocate_device(len, dev, 0, 1);
    if (handle.null()) {
      std::fprintf(stderr, "[rank %d] SKIP: cannot allocate 2GiB device block\n", rank);
      compqsim::finalize_execution_session();
      return 77;
    }
    block.payload = handle;
    std::byte* dst = static_cast<std::byte*>(mgr.device_write(handle, len));
    for (std::uint64_t off = 0; off < len; off += kChunk) {
      for (std::size_t i = 0; i < chunk.size(); ++i) chunk[i] = pattern_at(id, off + i);
      alloc->copy_h2d(chunk.data(), dst + off, chunk.size());
    }
  } else {
    block = mem::make_block(id, block.meta, std::byte{0}, len);
    std::byte* dst = mgr.host_write(block.payload, len);
    for (std::uint64_t off = 0; off < len; off += kChunk) {
      for (std::size_t i = 0; i < chunk.size(); ++i) chunk[i] = pattern_at(id, off + i);
      std::copy(chunk.begin(), chunk.end(), dst + off);
    }
  }
  std::deque<Block> storage;
  storage.push_back(std::move(block));
  comm::OutboundBlocks out;
  out.dst = 1 - rank;
  out.blocks.push_back(&storage.back());
  auto received = exchange.begin({std::move(out)}).complete();
  int rc = 0;
  if (received.size() != 1) {
    std::fprintf(stderr, "[rank %d] large exchange: received %zu blocks\n", rank,
                 received.size());
    rc = 1;
  } else {
    const std::uint64_t peer_id = 424242 + static_cast<std::uint64_t>(1 - rank);
    const std::uint64_t got = fnv_block(received[0], alloc);
    const std::uint64_t want = fnv_expected(peer_id, len);
    if (got != want) {
      std::fprintf(stderr, "[rank %d] 2GiB checksum mismatch: got %llu want %llu\n", rank,
                   (unsigned long long)got, (unsigned long long)want);
      rc = 1;
    }
  }
  std::printf("[rank %d] rccl large 2GiB %s\n", rank, rc == 0 ? "OK" : "FAILED");
  compqsim::finalize_execution_session();
  return rc;
}
