// IpcSlabManager:节点内 IPC1 发送 slab 池与远端映射的唯一所有者
// (从 mpi_exchange.cpp 的 State 拆出)。职责:P2P 发布者发现(两轮
// SHARED allgather)、发送 slab 的分配/计价/扩容与事务回滚、退休
// slab 的 ACK 后释放、远端 slab 映射缓存。物理分配与台账仍统一经
// PayloadTransferPort 转 MemoryManager,本类只保留指针/容量/代次。
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>

#include "communication/payload_transfer_port.hpp"
#include "core/buffer_handle.hpp"

namespace compqsim {
namespace communication {

class IpcSlabManager {
 public:
  struct SlabView {
    void* ptr = nullptr;
    std::uint64_t capacity = 0;
    std::uint64_t generation = 0;
    IpcHandleBytes handle{};
  };

  IpcSlabManager(PayloadTransferPort& port, int device_id);

  // 节点内 IPC 对端发现(两轮 local allgather;调用方保证全体同一
  // 节点 rank 以相同开关参与)。
  void discover_peers(int rank, bool enabled);
  bool is_peer(int rank) const { return peers_.count(rank) > 0; }
  std::size_t peer_count() const { return peers_.size(); }
  void note_packets_sent(std::uint64_t n) { packets_sent_ += n; }
  std::uint64_t packets_sent() const { return packets_sent_; }

  // 轮次事务:每轮 begin 前 begin_round(),成功解包后 commit_round()
  // (保留扩容),失败/放弃时 rollback_round()(释放新 slab 还原旧)。
  void begin_round() { txn_.clear(); }
  void commit_round() { txn_.clear(); }
  void rollback_round() noexcept;

  // 为 dst 备齐 needed 字节的发送 slab(复用预检与扩容计价内含):
  // 已退休未释放、复用工作区不被预算接纳、或扩容被台账拒绝时返回
  // false(调用方本轮对该目标回落 wire)。成功时 grew 报告本轮是否
  // 新扩(供 gather OOM 时精确回滚该目标)。
  bool prepare_slab(int dst, std::uint64_t needed, std::size_t meta_bytes,
                    const ScratchBudget& budget, SlabView& out, bool& grew);
  // gather 被预算拒绝时回滚 dst 本轮的扩容记录(无记录为 no-op)。
  void rollback_growth_for(int dst) noexcept;

  // 全部对端 ACK 后释放已退休 slab(物理释放与台账同一出口)。
  void release_retired(const std::vector<int>& peers);

  // 远端 slab 映射(代次变化时关闭旧映射重开);返回可直读指针。
  void* open_remote(int src, const IpcHandleBytes& handle, std::uint64_t generation);

  // 拆除:同步拷贝流、关闭全部远端映射、释放发送 slab 与退休 slab。
  // 不抛异常(析构/展开路径共用)。
  void teardown() noexcept;

  const std::string& ledger_key() const { return ledger_key_; }

 private:
  struct PeerSendSlab {
    void* ptr = nullptr;
    std::uint64_t capacity = 0;
    std::uint64_t generation = 0;
    IpcHandleBytes handle{};
    void* retired_ptr = nullptr;
    std::uint64_t retired_cap = 0;
  };
  struct RemoteMap {
    void* ptr = nullptr;
    std::uint64_t generation = 0;
  };
  struct GrownSlab {
    int dst = -1;
    void* old_ptr = nullptr;
    std::uint64_t old_cap = 0;
    std::uint64_t old_gen = 0;
    IpcHandleBytes old_handle{};
    void* new_ptr = nullptr;
    std::uint64_t new_cap = 0;
  };

  void restore_slab(const GrownSlab& g) noexcept;

  PayloadTransferPort& port_;
  int device_id_;
  std::string ledger_key_;
  std::unordered_set<int> peers_;
  std::uint64_t packets_sent_ = 0;
  std::map<int, PeerSendSlab> send_slabs_;
  std::map<int, RemoteMap> remote_maps_;
  std::vector<GrownSlab> txn_;
};

}  // namespace communication
}  // namespace compqsim
