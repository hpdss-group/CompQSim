#include "communication/loopback_exchange.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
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
  PayloadTransferPort* port = nullptr;  // 非拥有;测试注入并存活至析构
  struct EndpointState {
    int rank = 0;
    bool submitted = false;   // 本轮已 begin 且未消费(= 操作在途)
    bool delivered = false;   // 本轮传输已完成(未消费)
    bool errored = false;     // begin 校验失败(仍参与本轮确认)
    bool poisoned = false;    // 曾有操作被放弃 → 拒绝后续 begin
    std::vector<std::pair<int, std::vector<std::vector<std::byte>>>> outbound;
    std::vector<compression::CompressedBlock> received;
    std::string error;
  };

  ExchangeConfig cfg;
  std::vector<EndpointState> endpoints;
  std::vector<std::unique_ptr<BlockExchange>> exchanges;
  std::function<void()> abort_hook;  // 测试注入的作业级失败入口
  bool fail_after_post = false;      // 测试注入:"贴出"后失败
};

// 回环操作实现:与 MpiBlockExchange::Op 同一状态机;锁步模型的"贴出"
// 等价时刻 = transfer_once()(全网一次性投递)。命名空间作用域
//(非匿名):LoopbackNetwork 的 friend 声明指向此类型。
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

  void transfer_once() {
    if (st->delivered) {
      return;  // 已由其他端点的 complete() 推进
    }
    for (auto& ep : net->endpoints) {
      ep.received.clear();
      ep.delivered = true;
    }
    for (const auto& ep : net->endpoints) {
      for (const auto& [dst, packets] : ep.outbound) {
        for (const auto& packet : packets) {
          // 回环传输:逐包走完整线格式解析与校验(与 MPI 接收路径同源)。
          std::vector<compression::CompressedBlock> blocks =
              decode_message(packet.data(), packet.size(), *net->port);
          auto& dst_state = net->endpoints[static_cast<std::size_t>(dst)];
          dst_state.received.insert(dst_state.received.end(),
                                    std::make_move_iterator(blocks.begin()),
                                    std::make_move_iterator(blocks.end()));
        }
      }
    }
  }

  std::vector<compression::CompressedBlock> complete() override {
    if (finished) {
      throw std::invalid_argument("compqsim: loopback: rank " + std::to_string(st->rank) +
                                  " complete() called twice on the same exchange operation");
    }
    if (!st->delivered) {
      // 本轮尚未传输:全体 begin(或已带错)是推进的前提;否则属于会
      // 死锁的调用序。已传输过的端点走消费分支,不再要求其 submitted。
      for (const auto& ep : net->endpoints) {
        if (!ep.submitted) {
          throw_loopback("cannot advance: rank " + std::to_string(ep.rank) +
                         " has not begun (would deadlock)");
        }
      }
      transfer_once();
      // 保护区等价:"贴出"后注入的失败走作业级失败入口(不普通返回)。
      if (net->fail_after_post) {
        fail_job("injected post-transfer failure");
      }
    }
    if constexpr (kContractChecks) {
      // 就绪确认:任一端点校验失败 → 全体协同失败(不悬挂)。契约检查
      // 专用;正式构建无延迟失败机制。协同失败 = 可清理
      // 失败(请求未"贴出"数据未消费语义对齐 MPI):消费本轮后抛出,
      // 交换器可复用。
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
    // 仅异常展开路径(正常控制流不得丢弃 pending 操作):本地清理 +
    // 毒化 + 契约构建诊断(回环无会话,不参与交换轮计数)。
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
    // errored/error intentionally survive consume(): the readiness
    // confirmation must stay visible to endpoints that complete later in
    // this round. The next begin() overwrites both unconditionally.
    finished = true;
  }

  std::vector<compression::CompressedBlock> consume_and_take() {
    consume();
    return std::move(st->received);
  }
};

// 命名空间作用域(非匿名):LoopbackNetwork 的 friend 声明指向此类型。
class LoopbackExchange final : public BlockExchange {
 public:
  LoopbackExchange(LoopbackNetwork::Impl& net, LoopbackNetwork::Impl::EndpointState& st)
      : net_(net), st_(st) {}

  int rank() const override { return st_.rank; }
  int size() const override { return static_cast<int>(net_.endpoints.size()); }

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
    // 对应 MPI 集体顺序约束:前一轮未全部取回时不得开启新一轮。
    for (const auto& ep : net_.endpoints) {
      if (&ep != &st_ && ep.submitted && ep.delivered) {
        throw_loopback("rank " + std::to_string(ep.rank) +
                       " finished transfer but has not consumed complete()");
      }
    }
    // 打包先行,成功后才落实端点状态(失败路径不留半开槽位)。
    // 与 MpiBlockExchange 对齐:重复 dst 条目按出现序合并后再打包
    // (append 保序),使回环与生产路径的分包边界一致。
    bool errored = false;
    std::string error;
    std::vector<std::pair<int, std::vector<std::vector<std::byte>>>> packed;
    std::map<int, std::vector<const compression::CompressedBlock*>> per_dst_blocks;
    for (OutboundBlocks& out : outbound) {
      if (out.dst < 0 || out.dst >= size()) {
        if constexpr (kContractChecks) {
          // 与 MpiBlockExchange 一致:本地校验失败延迟到就绪确认协同抛出。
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
    for (auto& [dst, blocks] : per_dst_blocks) {
      std::vector<std::vector<std::byte>> packets =
          pack_blocks(blocks, net_.cfg.packing,
                      {net_.cfg.device_memory_budget_mb, net_.cfg.host_memory_budget_mb},
                      *net_.port);
      if constexpr (kContractChecks) {
        if (net_.cfg.message_bound != 0) {
          for (const auto& packet : packets) {
            if (packet.size() > net_.cfg.message_bound) {
              errored = true;
              error = "packet of " + std::to_string(packet.size()) +
                      " bytes exceeds message bound " + std::to_string(net_.cfg.message_bound);
            }
          }
        }
      }
      packed.emplace_back(dst, std::move(packets));
    }
    st_.submitted = true;
    st_.errored = errored;
    st_.error = std::move(error);
    st_.outbound = std::move(packed);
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
    // "Not yet begun this round" is defined by submitted alone. The stale
    // errored flag of a consumed failed round must not hide the endpoint:
    // it has not begun the next round either way.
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
