// LoopbackExchange:进程内多端点回环传输(测试专用,计划 Step 1 迁移)。
// 与生产路径同一新契约:RCL1 目录 + 全局波数 W + 双 arena 波次搬运;
// 差异仅在传输介质为进程内内存拷贝(无 MPI/RCCL)。begin 快照边缘字节流
// (调用方存储释放后仍有效);poll()/complete() 在全体 begin 后驱动
// 波次(const 同步锁步),未齐即 complete 抛死锁检测错误。
#include "communication/loopback_exchange.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"
#include "communication/bulk_wave_plan.hpp"
#include "communication/rccl_directory.hpp"

namespace compqsim {
namespace communication {
namespace {

[[noreturn]] void throw_loopback(const std::string& what) {
  throw std::runtime_error("compqsim: loopback: " + what);
}

constexpr std::uint64_t kLoopbackArenaBytes = std::uint64_t{4} << 20;

}  // namespace

struct LoopbackNetwork::Impl {
  PayloadTransferPort* port = nullptr;  // 非拥有;测试注入并存活至析构
  struct Edge {
    int dst = -1;
    std::vector<std::byte> stream;     // 仅载荷的边缘字节流(快照;信封在 directory)
    std::vector<std::byte> directory;  // RCL1 目录帧
  };
  struct EndpointState {
    int rank = 0;
    bool submitted = false;
    bool delivered = false;
    bool errored = false;
    bool poisoned = false;
    std::vector<Edge> outbound;  // 按 dst 升序
    std::vector<std::byte> send_arena;
    std::vector<std::byte> recv_arena;
    std::vector<compression::CompressedBlock> received;
    std::string error;
  };

  ExchangeConfig cfg;
  std::uint64_t arena_capacity = kLoopbackArenaBytes;
  std::uint64_t round_seq = 0;
  std::uint64_t submitted_waves = 0;  // 累计已搬运波次(与 RCCL counters 同语义:不含自边)
  std::vector<EndpointState> endpoints;
  std::vector<std::unique_ptr<BlockExchange>> exchanges;
  std::function<void()> abort_hook;  // 测试注入的作业级失败入口
  bool fail_after_post = false;      // 测试注入:"贴出"后失败

  bool all_submitted() const {
    for (const auto& ep : endpoints) {
      if (!ep.submitted) return false;
    }
    return true;
  }
};

// 回环操作实现:锁步模型的波次驱动(全体 begin 后 complete()/poll() 推进)。
struct LoopbackOp : ExchangeOperation::Impl {
  LoopbackNetwork::Impl* net = nullptr;
  LoopbackNetwork::Impl::EndpointState* st = nullptr;

  [[noreturn]] void fail_job(const char* what) {
    std::fprintf(stderr,
                 "compqsim: loopback exchange protected region failure: %s\n", what);
    std::fflush(stderr);
    if (net->abort_hook) {
      net->abort_hook();  // 测试注入入口(可抛出);不得正常返回
    }
    std::abort();  // 生产兜底
  }

  bool poll() override {
    if (st->delivered) return true;
    if (!net->all_submitted()) return false;
    transfer_once();
    return true;
  }

  void transfer_once() {
    if (st->delivered) return;
    const std::size_t count = net->endpoints.size();
    // 1) 目录解码(严格校验;发送侧内存自洽,失败属内部错误)。
    struct InEdge {
      int src = -1;
      bool self = false;
      const LoopbackNetwork::Impl::Edge* edge = nullptr;
      BlockDirectory directory;
      std::vector<std::byte> landed;  // 接收端落点字节流
    };
    std::vector<std::vector<InEdge>> inbound(count);
    for (std::size_t s = 0; s < count; ++s) {
      for (const auto& edge : net->endpoints[s].outbound) {
        InEdge in;
        in.src = static_cast<int>(s);
        in.self = edge.dst == static_cast<int>(s);
        in.edge = &edge;
        in.directory = decode_directory(edge.directory.data(), edge.directory.size(),
                                        static_cast<int>(s), edge.dst, net->round_seq);
        // 自边直达(与生产一致:不经 arena/波次),其余先清零待波次填充。
        in.landed = in.self ? edge.stream
                            : std::vector<std::byte>(edge.stream.size(), std::byte{0});
        inbound[static_cast<std::size_t>(edge.dst)].push_back(std::move(in));
      }
    }
    // 2) 全局 W(每端点最小波数 + max;与生产同一纯函数契约;自边不计入)。
    std::uint64_t waves = 0;
    for (std::size_t r = 0; r < count; ++r) {
      std::vector<std::uint64_t> out_lens, in_lens;
      for (const auto& edge : net->endpoints[r].outbound) {
        if (edge.dst != static_cast<int>(r)) out_lens.push_back(edge.stream.size());
      }
      for (const auto& in : inbound[r]) {
        if (!in.self) in_lens.push_back(in.edge->stream.size());
      }
      const auto local = minimum_waves(out_lens.data(), out_lens.size(), in_lens.data(),
                                       in_lens.size(), net->arena_capacity);
      if (!local) throw_loopback("no feasible wave count within capacity");
      waves = std::max(waves, *local);
    }
    net->submitted_waves += waves;
    // 3) 波次搬运:发送 arena 打包 -> 对端 recv arena -> 落点。
    if (waves > 0) {
      struct Cursor {
        WaveSlicer slicer;
        const std::byte* base = nullptr;
      };
      std::vector<std::vector<Cursor>> out_cursors(count);
      std::vector<std::vector<Cursor>> in_cursors(count);
      for (std::size_t s = 0; s < count; ++s) {
        for (const auto& edge : net->endpoints[s].outbound) {
          out_cursors[s].push_back(Cursor{make_wave_slicer(edge.stream.size(), waves),
                                          edge.stream.data()});
        }
      }
      for (std::size_t d = 0; d < count; ++d) {
        for (const auto& in : inbound[d]) {
          in_cursors[d].push_back(Cursor{make_wave_slicer(in.edge->stream.size(), waves),
                                         in.landed.data()});
        }
      }
      for (std::uint64_t w = 0; w < waves; ++w) {
        std::uint64_t any = 0;
        // 发送侧 gather(槽位按本端点累计,保证 ≤ C)。
        struct Seg { int dst; std::uint64_t arena_off; std::uint64_t bytes; std::uint64_t stream_off; };
        std::vector<std::vector<Seg>> segs(count);
        for (std::size_t s = 0; s < count; ++s) {
          std::uint64_t slot = 0;
          const auto& edges = net->endpoints[s].outbound;
          for (std::size_t e = 0; e < edges.size(); ++e) {
            if (edges[e].dst == static_cast<int>(s)) continue;  // 自边不经 arena
            auto& cur = out_cursors[s][e];
            const std::uint64_t before = cur.slicer.cursor;
            const std::uint64_t chunk = cur.slicer.take();
            if (chunk == 0) continue;
            if (chunk > net->arena_capacity || slot > net->arena_capacity - chunk) {
              throw_loopback("send arena overflow");
            }
            any += chunk;
            std::memcpy(net->endpoints[s].send_arena.data() + slot, cur.base + before, chunk);
            segs[s].push_back(Seg{edges[e].dst, slot, chunk, before});
            slot += chunk;
          }
        }
        if (any == 0) break;
        // 投递到对端 recv arena(接收槽位按源 rank 升序累计)。
        std::vector<std::uint64_t> dst_slots(count, 0);
        for (std::size_t s = 0; s < count; ++s) {
          for (const auto& seg : segs[s]) {
            auto& dst_ep = net->endpoints[static_cast<std::size_t>(seg.dst)];
            if (seg.bytes > net->arena_capacity ||
                dst_slots[seg.dst] > net->arena_capacity - seg.bytes) {
              throw_loopback("recv arena overflow");
            }
            std::memcpy(dst_ep.recv_arena.data() + dst_slots[seg.dst],
                        net->endpoints[s].send_arena.data() + seg.arena_off, seg.bytes);
            dst_slots[seg.dst] += seg.bytes;
          }
        }
        // arena -> landed 流(按接收端游标推进,与发送侧逐波一致)。
        for (std::size_t d = 0; d < count; ++d) {
          std::uint64_t slot = 0;
          std::size_t edge_idx = 0;
          for (const auto& in : inbound[d]) {
            auto& cur = in_cursors[d][edge_idx++];
            if (in.self) continue;  // landed 已直达
            const std::uint64_t before = cur.slicer.cursor;
            const std::uint64_t chunk = cur.slicer.take();
            if (chunk == 0) continue;
            std::memcpy(const_cast<std::byte*>(cur.base) + before,
                        net->endpoints[d].recv_arena.data() + slot, chunk);
            slot += chunk;
          }
        }
      }
    }
    // 4) 按目录落块(源升序、目录序;Host 落点经 port 租约)。
    for (std::size_t d = 0; d < count; ++d) {
      auto& ep = net->endpoints[d];
      ep.received.clear();
      for (const auto& in : inbound[d]) {
        std::uint64_t offset = 0;
        for (const auto& entry : in.directory.entries) {
          compression::CompressedBlock block;
          block.id = entry.id;
          block.meta = entry.meta;
          block.payload = entry.meta.payload_len == 0
                              ? kNullBuffer
                              : net->port->allocate_host_payload(entry.meta.payload_len);
          if (entry.meta.payload_len > 0) {
            std::memcpy(net->port->host_write(block.payload, entry.meta.payload_len),
                        in.landed.data() + offset, entry.meta.payload_len);
          }
          compression::validate_host_block_payload(
              entry.meta,
              entry.meta.payload_len == 0 ? nullptr : in.landed.data() + offset,
              entry.meta.payload_len);
          ep.received.push_back(std::move(block));
          offset += entry.meta.payload_len;
        }
      }
      ep.delivered = true;
    }
    ++net->round_seq;
  }

  std::vector<compression::CompressedBlock> complete() override {
    if (finished) {
      throw std::invalid_argument("compqsim: loopback: rank " + std::to_string(st->rank) +
                                  " complete() called twice on the same exchange operation");
    }
    if (!st->delivered) {
      for (const auto& ep : net->endpoints) {
        if (!ep.submitted) {
          throw_loopback("cannot advance: rank " + std::to_string(ep.rank) +
                         " has not begun (would deadlock)");
        }
      }
      transfer_once();
      if (net->fail_after_post) {
        fail_job("injected post-transfer failure");
      }
    }
    if constexpr (kContractChecks) {
      for (const auto& ep : net->endpoints) {
        if (ep.errored) {
          const std::string reason =
              "peer rank " + std::to_string(ep.rank) + " failed: " + ep.error;
          consume();
          throw_loopback(reason);
        }
      }
    }
    return consume_and_take();
  }

  void abandon() override {
    st->poisoned = true;
    consume();
    if constexpr (kContractChecks) {
      std::fprintf(stderr,
                   "compqsim: loopback: rank %d's exchange operation abandoned without"
                   " complete() (a job-level failure path must follow)\n",
                   st->rank);
      std::fflush(stderr);
    }
  }

 private:
  void consume() {
    st->submitted = false;
    st->delivered = false;
    finished = true;
  }

  std::vector<compression::CompressedBlock> consume_and_take() {
    consume();
    return std::move(st->received);
  }
};

class LoopbackExchange final : public BlockExchange {
 public:
  LoopbackExchange(LoopbackNetwork::Impl& net, LoopbackNetwork::Impl::EndpointState& st)
      : net_(net), st_(st) {}

  int rank() const override { return st_.rank; }
  int size() const override { return static_cast<int>(net_.endpoints.size()); }
  std::uint64_t waves_submitted() const override { return net_.submitted_waves; }

  ExchangeOperation begin(std::vector<OutboundBlocks> outbound) override {
    if (net_.port == nullptr) {
      throw_loopback("no payload transfer port injected (test must construct an adapter)");
    }
    if (st_.submitted && !st_.delivered) {
      throw_loopback("rank " + std::to_string(st_.rank) +
                     " began a second exchange while an operation is pending");
    }
    if (st_.delivered) {
      throw_loopback("rank " + std::to_string(st_.rank) +
                     " begins a new round before consuming the previous complete()");
    }
    if (st_.poisoned) {
      throw_loopback("rank " + std::to_string(st_.rank) +
                     "'s exchange was poisoned by an abandoned operation"
                     " (a job-level failure path must follow)");
    }
    for (const auto& ep : net_.endpoints) {
      if (&ep != &st_ && ep.submitted && ep.delivered) {
        throw_loopback("rank " + std::to_string(ep.rank) +
                       " finished transfer but has not consumed complete()");
      }
    }
    bool errored = false;
    std::string error;
    std::map<int, std::vector<const compression::CompressedBlock*>> per_dst_blocks;
    for (OutboundBlocks& out : outbound) {
      if (out.dst < 0 || out.dst >= size()) {
        if constexpr (kContractChecks) {
          errored = true;
          error = "outbound dst " + std::to_string(out.dst) + " out of range";
          continue;
        } else {
          throw_loopback("outbound dst " + std::to_string(out.dst) + " out of range");
        }
      }
      auto& dst_blocks = per_dst_blocks[out.dst];
      dst_blocks.insert(dst_blocks.end(), out.blocks.begin(), out.blocks.end());
    }
    std::vector<LoopbackNetwork::Impl::Edge> edges;
    const ScratchBudget budget{net_.cfg.device_memory_budget_mb,
                                net_.cfg.host_memory_budget_mb};
    for (auto& [dst, blocks] : per_dst_blocks) {
      bool has_null = false;
      for (const auto* block : blocks) has_null = has_null || block == nullptr;
      if (has_null) {
        const std::string what = "null block for dst " + std::to_string(dst);
        if constexpr (kContractChecks) {
          errored = true;
          error = what;
          blocks.clear();
        } else {
          throw_loopback(what);
        }
      }
      if (blocks.empty()) continue;
      // 目录合同:每 dst 一条严格递增目录(按 id 排序;重复即拒)。
      std::sort(blocks.begin(), blocks.end(),
                [](const compression::CompressedBlock* a,
                   const compression::CompressedBlock* b) { return a->id < b->id; });
      for (std::size_t i = 1; i < blocks.size(); ++i) {
        if (blocks[i - 1]->id == blocks[i]->id) {
          const std::string what =
              "duplicate block id " + std::to_string(blocks[i]->id) + " for dst " +
              std::to_string(dst);
          if constexpr (kContractChecks) {
            errored = true;
            error = what;
            blocks.clear();
            break;
          } else {
            throw_loopback(what);
          }
        }
      }
      if (blocks.empty()) continue;
      LoopbackNetwork::Impl::Edge edge;
      edge.dst = dst;
      try {
        edge.directory = encode_directory(st_.rank, dst, net_.round_seq, blocks);
      } catch (const std::exception& e) {
        if constexpr (kContractChecks) {
          errored = true;
          error = e.what();
          continue;
        } else {
          throw;
        }
      }
      // 快照边缘字节流(仅载荷;信封唯一存在于目录帧)。
      for (const auto* block : blocks) {
        if (block->meta.payload_len == 0) continue;
        std::vector<std::byte> payload(block->meta.payload_len);
        if (block->payload.tier == MemoryTier::kDevice && !block->payload.null()) {
          const GatherItem item{net_.port->device_read(block->payload), 0,
                                block->meta.payload_len};
          net_.port->gather_d2h_batch(net_.port->device_id_of(block->payload),
                                      payload.data(), &item, 1, budget);
        } else {
          const std::byte* src = net_.port->block_payload_read(*block);
          std::memcpy(payload.data(), src, block->meta.payload_len);
        }
        edge.stream.insert(edge.stream.end(), payload.begin(), payload.end());
      }
      edges.push_back(std::move(edge));
    }
    st_.submitted = true;
    st_.errored = errored;
    st_.error = std::move(error);
    st_.outbound = std::move(edges);
    st_.received.clear();

    auto op = std::make_unique<LoopbackOp>();
    op->net = &net_;
    op->st = &st_;
    return ExchangeOperation::make(std::move(op));
  }

 private:
  LoopbackNetwork::Impl& net_;
  LoopbackNetwork::Impl::EndpointState& st_;
};

LoopbackNetwork::LoopbackNetwork(int endpoints, ExchangeConfig cfg,
                                 PayloadTransferPort* port)
    : impl_(std::make_shared<Impl>()) {
  if (endpoints < 1) {
    throw_loopback("network needs at least 1 endpoint");
  }
  impl_->port = port;
  impl_->cfg = std::move(cfg);
  if (impl_->cfg.arena_capacity != 0) impl_->arena_capacity = impl_->cfg.arena_capacity;
  impl_->endpoints.resize(static_cast<std::size_t>(endpoints));
  impl_->exchanges.resize(static_cast<std::size_t>(endpoints));
  for (int r = 0; r < endpoints; ++r) {
    auto& ep = impl_->endpoints[static_cast<std::size_t>(r)];
    ep.rank = r;
    ep.send_arena.assign(static_cast<std::size_t>(impl_->arena_capacity), std::byte{0});
    ep.recv_arena.assign(static_cast<std::size_t>(impl_->arena_capacity), std::byte{0});
    impl_->exchanges[static_cast<std::size_t>(r)] =
        std::make_unique<LoopbackExchange>(*impl_, ep);
  }
}

int LoopbackNetwork::size() const { return static_cast<int>(impl_->endpoints.size()); }

BlockExchange& LoopbackNetwork::endpoint(int rank) {
  if (rank < 0 || rank >= size()) {
    throw_loopback("endpoint rank out of range");
  }
  return *impl_->exchanges[static_cast<std::size_t>(rank)];
}

int LoopbackNetwork::unsubmitted() const {
  int n = 0;
  for (const auto& ep : impl_->endpoints) {
    if (!ep.submitted) n++;
  }
  return n;
}

void LoopbackNetwork::set_abort_hook(std::function<void()> hook) {
  impl_->abort_hook = std::move(hook);
}

void LoopbackNetwork::set_fail_after_post(bool enabled) {
  impl_->fail_after_post = enabled;
}

}  // namespace communication
}  // namespace compqsim
