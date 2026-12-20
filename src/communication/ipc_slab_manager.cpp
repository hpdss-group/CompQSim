#include "communication/ipc_slab_manager.hpp"

#include <algorithm>
#include <utility>

#include "communication/mpi_session.hpp"

namespace compqsim {
namespace communication {
namespace {

constexpr std::uint64_t kMinIpcSlabBytes = std::uint64_t{4} << 20;   // 4 MiB
constexpr std::uint64_t kMaxDoublingSlabBytes = std::uint64_t{64} << 20;  // 64 MiB

}  // namespace

IpcSlabManager::IpcSlabManager(PayloadTransferPort& port, int device_id)
    : port_(port),
      device_id_(device_id),
      ledger_key_("exchange:ipc_slabs:" +
                   std::to_string(reinterpret_cast<std::uintptr_t>(this))) {}

void IpcSlabManager::discover_peers(int rank, bool enabled) {
  // Round 1: physical PCI hashes; Round 2: each receiver's verified P2P
  // read mask (receiver -> sender), eliminating both process-local
  // device_id assumptions and asymmetric-link direction mismatches.
  if (!enabled) return;
  const bool has_ipc = device_id_ >= 0 && port_.device_supports_ipc(device_id_);
  const std::uint32_t my_pci = has_ipc ? port_.device_physical_id_hash(device_id_) : 0u;
  const std::uint64_t my_info = (has_ipc ? (std::uint64_t{1} << 63) : std::uint64_t{0}) |
                                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(rank)) << 32) |
                                static_cast<std::uint64_t>(my_pci);
  const std::vector<std::uint64_t> node_info = local_allgather_u64(my_info);
  std::size_t my_local_slot = node_info.size();
  std::uint64_t my_can_read_mask = 0;
  for (std::size_t i = 0; i < node_info.size(); ++i) {
    const bool peer_has_ipc = (node_info[i] >> 63) != 0;
    const int peer_rank = static_cast<int>((node_info[i] >> 32) & 0x7FFFFFFFull);
    const std::uint32_t peer_pci = static_cast<std::uint32_t>(node_info[i]);
    if (peer_rank == rank) {
      my_local_slot = i;
      continue;
    }
    if (has_ipc && peer_has_ipc && i < 64 && peer_pci != my_pci &&
        port_.device_can_access_peer_pci(device_id_, peer_pci)) {
      my_can_read_mask |= (std::uint64_t{1} << i);
    }
  }
  const std::vector<std::uint64_t> node_can_read = local_allgather_u64(my_can_read_mask);
  if (has_ipc && my_local_slot < 64) {
    const std::uint64_t my_bit = std::uint64_t{1} << my_local_slot;
    for (std::size_t i = 0; i < node_info.size() && i < node_can_read.size(); ++i) {
      const bool peer_has_ipc = (node_info[i] >> 63) != 0;
      const int peer_rank = static_cast<int>((node_info[i] >> 32) & 0x7FFFFFFFull);
      if (peer_has_ipc && peer_rank != rank && (node_can_read[i] & my_bit) != 0) {
        peers_.insert(peer_rank);
      }
    }
  }
}

void IpcSlabManager::restore_slab(const GrownSlab& g) noexcept {
  auto it = send_slabs_.find(g.dst);
  if (it != send_slabs_.end()) {
    it->second.ptr = g.old_ptr;
    it->second.capacity = g.old_cap;
    it->second.generation = g.old_gen;
    it->second.handle = g.old_handle;
    it->second.retired_ptr = nullptr;
    it->second.retired_cap = 0;
  }
}

void IpcSlabManager::rollback_round() noexcept {
  if (txn_.empty() || device_id_ < 0) {
    txn_.clear();
    return;
  }
  try {
    port_.sync_copy_stream(device_id_);
  } catch (...) {
  }
  for (const auto& g : txn_) {
    try {
      if (g.new_ptr != nullptr) {
        port_.release_ipc_slab(device_id_, ledger_key_, g.new_cap, g.new_ptr);
      }
    } catch (...) {
    }
    restore_slab(g);
  }
  txn_.clear();
}

void IpcSlabManager::rollback_growth_for(int dst) noexcept {
  for (auto it = txn_.end(); it != txn_.begin();) {
    --it;
    if (it->dst != dst) continue;
    try {
      if (it->new_ptr != nullptr) {
        port_.release_ipc_slab(device_id_, ledger_key_, it->new_cap, it->new_ptr);
      }
    } catch (...) {
    }
    restore_slab(*it);
    txn_.erase(it);
    return;
  }
}

bool IpcSlabManager::prepare_slab(int dst, std::uint64_t needed, std::size_t meta_bytes,
                                  const ScratchBudget& budget, SlabView& out, bool& grew) {
  grew = false;
  auto& slab = send_slabs_[dst];
  if (slab.retired_ptr != nullptr) {
    // A previous round failed clean before its ack freed the retired slab;
    // stay on the wire path rather than overwriting it.
    return false;
  }
  if (slab.capacity >= needed && !port_.admit_ipc_scratch(device_id_, budget, meta_bytes)) {
    // slab 复用不等于工作区够用:大条目数轮的 gather meta 可能需
    // 扩容。提交 gather 前预检本轮峰值,不足即回落 wire —— gather
    // 中途不得因 meta 扩容抛错留下半开交换轮。
    return false;
  }
  if (slab.capacity < needed) {
    const std::uint64_t desired_cap =
        needed > kMaxDoublingSlabBytes
            ? needed
            : std::max({needed, slab.capacity * 2, kMinIpcSlabBytes});
    // Reserve the rollback record before physical allocation: push_back after
    // a successful allocation could otherwise throw and leak the new slab.
    if (txn_.size() == txn_.capacity()) {
      txn_.reserve(std::max<std::size_t>(1, txn_.capacity() * 2));
    }
    // slab 预算检查、峰值共存与登记统一在 MemoryManager:当前占用
    // 已含旧 slab(扩容后转 retired 至 ACK 返回)与其他 peer 台账,
    // 并预留本轮发送侧 gather meta 扩容峰值。拒绝返回空指针 ——
    // 本轮该目标回落普通 wire 路径,禁止先分配再事后登记超预算。
    std::uint64_t cap_out = 0;
    IpcMemHandle new_handle{};
    void* new_ptr = port_.try_allocate_ipc_slab(device_id_, budget, ledger_key_, needed,
                                                desired_cap, meta_bytes, cap_out, new_handle);
    if (new_ptr == nullptr) return false;
    txn_.push_back(GrownSlab{dst, slab.ptr, slab.capacity, slab.generation, slab.handle, new_ptr,
                             cap_out});
    grew = true;
    if (slab.ptr != nullptr) {
      slab.retired_ptr = slab.ptr;
      slab.retired_cap = slab.capacity;
    }
    slab.ptr = new_ptr;
    slab.capacity = cap_out;
    ++slab.generation;
    slab.handle = new_handle;
  }
  out = SlabView{slab.ptr, slab.capacity, slab.generation, slab.handle};
  return true;
}

void IpcSlabManager::release_retired(const std::vector<int>& peers) {
  for (int dst : peers) {
    auto it = send_slabs_.find(dst);
    if (it != send_slabs_.end() && it->second.retired_ptr != nullptr) {
      port_.release_ipc_slab(device_id_, ledger_key_, it->second.retired_cap,
                             it->second.retired_ptr);
      it->second.retired_ptr = nullptr;
      it->second.retired_cap = 0;
    }
  }
}

void* IpcSlabManager::open_remote(int src, const IpcMemHandle& handle,
                                  std::uint64_t generation) {
  auto& rmap = remote_maps_[src];
  if (rmap.ptr == nullptr || rmap.generation != generation) {
    if (rmap.ptr != nullptr) {
      port_.close_ipc_buffer(device_id_, rmap.ptr);
      rmap.ptr = nullptr;
    }
    rmap.ptr = port_.open_ipc_buffer(device_id_, handle);
    rmap.generation = generation;
  }
  return rmap.ptr;
}

void IpcSlabManager::teardown() noexcept {
  if (device_id_ >= 0) {
    try {
      if (port_.device_attached(device_id_)) {
        try {
          port_.sync_copy_stream(device_id_);
        } catch (...) {
        }
        for (auto& [peer, rmap] : remote_maps_) {
          (void)peer;
          if (rmap.ptr == nullptr) continue;
          void* ptr = rmap.ptr;
          rmap.ptr = nullptr;
          try {
            port_.close_ipc_buffer(device_id_, ptr);
          } catch (...) {
          }
        }
        const auto release = [&](void* ptr, std::uint64_t cap) noexcept {
          if (ptr == nullptr) return;
          try {
            port_.release_ipc_slab(device_id_, ledger_key_, cap, ptr);
          } catch (...) {
          }
        };
        for (auto& [peer, slab] : send_slabs_) {
          (void)peer;
          release(slab.ptr, slab.capacity);
          slab.ptr = nullptr;
          release(slab.retired_ptr, slab.retired_cap);
          slab.retired_ptr = nullptr;
        }
      }
    } catch (...) {
    }
  }
  remote_maps_.clear();
  send_slabs_.clear();
  txn_.clear();
}

}  // namespace communication
}  // namespace compqsim
