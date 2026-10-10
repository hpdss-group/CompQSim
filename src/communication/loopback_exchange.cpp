#include "communication/loopback_exchange.hpp"

#include <stdexcept>
#include <string>
#include <utility>

#include "build_config.hpp"

namespace compqsim {
namespace communication {
namespace {

[[noreturn]] void throw_loopback(const std::string& what) {
  throw std::runtime_error("compqsim: loopback: " + what);
}

}  // namespace

struct LoopbackNetwork::Impl {
  struct EndpointState {
    int rank = 0;
    bool submitted = false;   // 本轮已 submit 且未取回
    bool delivered = false;   // 本轮传输已完成(未取回)
    bool errored = false;     // submit 校验失败(仍参与本轮确认)
    std::vector<std::pair<int, std::vector<std::vector<std::byte>>>> outbound;
    std::vector<compression::CompressedBlock> received;
    std::string error;
  };

  ExchangeConfig cfg;
  std::vector<EndpointState> endpoints;
  std::vector<std::unique_ptr<BlockExchange>> exchanges;

  bool round_busy() const {
    for (const auto& ep : endpoints) {
      if (ep.submitted) return true;
    }
    return false;
  }
};

// 命名空间作用域(非匿名):LoopbackNetwork 的 friend 声明指向此类型。
class LoopbackExchange final : public BlockExchange {
 public:
  LoopbackExchange(LoopbackNetwork::Impl& net, LoopbackNetwork::Impl::EndpointState& st)
      : net_(net), st_(st) {}

  int rank() const override { return st_.rank; }
  int size() const override { return static_cast<int>(net_.endpoints.size()); }

  void submit(std::vector<OutboundBlocks> outbound) override {
    if (st_.submitted && !st_.delivered) {
      throw_loopback("rank " + std::to_string(st_.rank) +
                     " submitted twice without wait()");
    }
    if (st_.delivered) {
      throw_loopback("rank " + std::to_string(st_.rank) +
                     " submits a new round before consuming the previous wait()");
    }
    // 对应 MPI 集体顺序约束:前一轮未全部取回时不得开启新一轮。
    for (const auto& ep : net_.endpoints) {
      if (&ep != &st_ && ep.submitted && ep.delivered) {
        throw_loopback("rank " + std::to_string(ep.rank) +
                       " finished transfer but has not consumed wait()");
      }
    }
    st_.submitted = true;
    st_.errored = false;
    st_.error.clear();
    st_.outbound.clear();
    st_.received.clear();
    for (OutboundBlocks& out : outbound) {
      if (out.dst < 0 || out.dst >= size()) {
        if constexpr (kContractChecks) {
          // 与 MpiBlockExchange 一致:本地校验失败延迟到就绪确认协同抛出。
          st_.errored = true;
          st_.error = "outbound dst " + std::to_string(out.dst) + " out of range";
          continue;
        } else {
          throw_loopback("outbound dst " + std::to_string(out.dst) + " out of range");
        }
      }
      std::vector<std::vector<std::byte>> packets = pack_blocks(out.blocks, net_.cfg.packing);
      if constexpr (kContractChecks) {
        if (net_.cfg.message_bound != 0) {
          for (const auto& packet : packets) {
            if (packet.size() > net_.cfg.message_bound) {
              st_.errored = true;
              st_.error = "packet of " + std::to_string(packet.size()) +
                          " bytes exceeds message bound " +
                          std::to_string(net_.cfg.message_bound);
            }
          }
        }
      }
      st_.outbound.emplace_back(out.dst, std::move(packets));
    }
  }

  std::vector<compression::CompressedBlock> wait() override {
    if (!st_.submitted) {
      throw_loopback("rank " + std::to_string(st_.rank) + " wait() without pending submit()");
    }
    if (!st_.delivered) {
      // 本轮尚未传输:全体 submit(或已带错)是推进的前提;否则属于会
      // 死锁的调用序。已传输过的端点走消费分支,不再要求其 submitted。
      for (const auto& ep : net_.endpoints) {
        if (!ep.submitted) {
          throw_loopback("cannot advance: rank " + std::to_string(ep.rank) +
                         " has not submitted (would deadlock)");
        }
      }
      transfer_once();
    }
    if constexpr (kContractChecks) {
      // 就绪确认:任一端点校验失败 → 全体协同失败(不悬挂)。契约检查
      // 专用(ADR 0009);正式构建无延迟失败机制。
      for (const auto& ep : net_.endpoints) {
        if (ep.errored) {
          throw_loopback("peer rank " + std::to_string(ep.rank) + " failed: " + ep.error);
        }
      }
    }
    st_.submitted = false;
    st_.delivered = false;
    return std::move(st_.received);
  }

 private:
  void transfer_once() {
    if (st_.delivered) {
      return;  // 已由其他端点的 wait() 推进
    }
    for (auto& ep : net_.endpoints) {
      ep.received.clear();
      ep.delivered = true;
    }
    for (const auto& ep : net_.endpoints) {
      for (const auto& [dst, packets] : ep.outbound) {
        for (const auto& packet : packets) {
          // 回环传输:逐包走完整线格式解析与校验(与 MPI 接收路径同源)。
          std::vector<compression::CompressedBlock> blocks =
              decode_message(packet.data(), packet.size());
          auto& dst_state = net_.endpoints[static_cast<std::size_t>(dst)];
          dst_state.received.insert(dst_state.received.end(),
                                    std::make_move_iterator(blocks.begin()),
                                    std::make_move_iterator(blocks.end()));
        }
      }
    }
  }

  LoopbackNetwork::Impl& net_;
  LoopbackNetwork::Impl::EndpointState& st_;
};

LoopbackNetwork::LoopbackNetwork(int endpoints, ExchangeConfig cfg)
    : impl_(std::make_shared<Impl>()) {
  if (endpoints < 1) {
    throw_loopback("network needs at least 1 endpoint");
  }
  impl_->cfg = std::move(cfg);
  impl_->endpoints.resize(static_cast<std::size_t>(endpoints));
  impl_->exchanges.resize(static_cast<std::size_t>(endpoints));
  for (int r = 0; r < endpoints; ++r) {
    impl_->endpoints[static_cast<std::size_t>(r)].rank = r;
    impl_->exchanges[static_cast<std::size_t>(r)] =
        std::make_unique<LoopbackExchange>(*impl_,
                                           impl_->endpoints[static_cast<std::size_t>(r)]);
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
    if (!ep.submitted && !ep.errored) n++;
  }
  return n;
}

}  // namespace communication
}  // namespace compqsim
