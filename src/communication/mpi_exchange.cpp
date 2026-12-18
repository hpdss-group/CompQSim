#include "communication/mpi_exchange.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

#include "build_config.hpp"
#include "memory/memory_manager.hpp"
#include "communication/mpi_internal.hpp"
#include "compqsim/execution_session.hpp"
#include "communication/mpi_session.hpp"
#include "spin_backoff.hpp"

namespace compqsim {
namespace communication {
namespace {

[[noreturn]] void throw_exchange(const std::string& what) {
  throw std::runtime_error("compqsim: exchange: " + what);
}

// 数据交换消息 tag:线格式用轮转区间 [7, 10]、描述用 [11, 14],与
// exchange_bytes_sparse 的 [20, 27] 完全不相交;四相轮转避免相邻轮
// 消息串扰,首轮线格式仍用 7(与既有契约一致)。库专用通信域(会话
// dup)进一步与调用者上下文隔离。

// MPI counts are int-sized: packets larger than this are posted as a
// sequence of same-tag segments (MPI non-overtaking matching keeps the
// per-peer segment order), so a single logical block can exceed the
// int32 message limit without a second wire format.
constexpr std::uint64_t kSegmentBytes = std::uint64_t{1} << 28;

}  // namespace

struct MpiBlockExchange::State {
  ExchangeConfig cfg;
  int rank = 0;
  int size = 1;
  MPI_Comm comm = MPI_COMM_NULL;  // 会话专用通信域(构造时快照;NULL=未建立)
  bool op_open = false;           // 单槽:存在未完成操作
  bool poisoned = false;          // 曾有操作被放弃 → 拒绝后续 begin
  std::uint64_t round_seq = 0;    // 交换轮序号:四相轮转 wire/desc tag
};

// 单次交换持有发送/接收缓冲及 begin() 贴出的请求。提前取回接收块
// 不结束发送或释放交换槽；全部请求完成后才能 complete() 并复用。
struct MpiBlockExchange::Op : ExchangeOperation::Impl {
  struct Incoming {
    int src = 0;
    std::uint64_t length = 0;
    std::vector<std::byte> buffer;
    bool local = false;  // 自发包本地直达:无 MPI 状态,完成核对时跳过
  };

  MpiBlockExchange::State* ex = nullptr;  // 非拥有;交换器须存活至本操作完成或析构
  // submit 期本地校验失败原因(空 = 通过)。仅契约构建使用:正式构建的
  // 本地失败直接抛出,由 simulate() 执行区统一 Abort(不假设各 rank
  // 同点失败,不做就绪协调)。
  std::string error;
  // submit 产物:按目标端点分组的完整线格式消息(发送缓冲,请求完成
  // 前不得复用/释放 —— 生命周期规则)。
  std::vector<std::pair<int, std::vector<std::byte>>> outbound_packets;
  // 协商得到的期望接收包(源端点,长度)与接收缓冲。
  std::vector<Incoming> incoming;
  // ④:贴出的请求(Irecv/Isend);posted_ 且 !requests_done_ 时在途。
  std::vector<MPI_Request> requests;
  std::vector<MPI_Status> statuses_;  // 仅契约构建填充
  // Posted MPI segments in request order (receives first, then sends);
  // each segment is one MPI call against a slice of a packet buffer.
  struct Segment {
    bool incoming = true;
    std::size_t index = 0;
    std::uint64_t offset = 0;
    int length = 0;
  };
  std::vector<Segment> segments_;
  bool posted_ = false;
  bool requests_done_ = false;

  std::string ledger_key = "exchange:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
  ~Op() override {
    memory::MemoryManager::instance().note_external_host_usage(ledger_key, 0);
  }
  void report_ledger() {
    std::uint64_t bytes = 0;
    for (const auto& packet : outbound_packets) bytes += packet.second.capacity();
    for (const auto& in : incoming) bytes += in.buffer.capacity();
    bytes += requests.capacity() * sizeof(MPI_Request) + statuses_.capacity() * sizeof(MPI_Status) +
             segments_.capacity() * sizeof(Segment);
    memory::MemoryManager::instance().note_external_host_usage(ledger_key, bytes);
  }

  // 保护区失败 → 作业级失败(先诊断后中止;绝不带在途请求展开)。
  [[noreturn]] void fail_job(const char* what) {
    std::fprintf(stderr, "[rank %d] compqsim: exchange protected region failure: %s\n",
                 ex->rank, what);
    std::fflush(stderr);
    session_abort(42);
  }

  std::vector<compression::CompressedBlock> complete() override {
    if (finished) {
      throw std::invalid_argument("compqsim: exchange: rank " + std::to_string(ex->rank) +
                                  " complete() called twice on the same exchange operation");
    }
    if constexpr (kContractChecks) {
      // ③ 集体确认全体就绪:任一端点失败 → 全体协同抛出(本端带因,
      // 无因报 peer),不留未匹配请求。R==1 的 fast path 也必须先过就绪
      // 确认(submit 期的本地校验失败同样要在此暴露)。正式构建不执行
      // 本确认(诊断通信不进入正式路径;失败一律经执行区 Abort)。
      if (!allreduce_and(error.empty())) {
        const std::string reason =
            error.empty() ? std::string("peer rank failed exchange validation") : error;
        error.clear();
        // ④:请求已由 begin() 贴出(错误在就绪确认才全体可见)。打包失败
        // 端只贴接收、发送描述为零,仍与对端发送对称匹配;全体在同一
        // 就绪点进入本分支排干后方可释放缓冲。
        if (posted_ && !requests.empty()) {
          const int rc =
              MPI_Waitall(static_cast<int>(requests.size()), requests.data(),
                          MPI_STATUSES_IGNORE);
          if (rc != MPI_SUCCESS) {
            fail_job("MPI_Waitall failed while draining a failed-clean exchange");
          }
          requests_done_ = true;
        }
        requests.clear();
        posted_ = false;
        outbound_packets.clear();
        incoming.clear();
        report_ledger();
        finish_clean();  // 协同失败(请求已排干):槽位释放、可复用
        throw_exchange(reason);
      }
    }

    // R == 1 fast path:self 消息直接内存移动(同一实现的内部捷径,非第二
    // 路径;仍走完整线格式解析,保持与多 rank 一致的校验)。
    if (ex->size == 1) {
      std::vector<compression::CompressedBlock> received;
      for (auto& entry : outbound_packets) {
        const auto& packet = entry.second;  // entry.first 恒 0(size == 1 时 dst < size)
        std::vector<compression::CompressedBlock> blocks =
            decode_message(packet.data(), packet.size());
        received.insert(received.end(), std::make_move_iterator(blocks.begin()),
                        std::make_move_iterator(blocks.end()));
      }
      outbound_packets.clear();
      incoming.clear();
      report_ledger();
      finish_clean();
      return received;
    }

    // ---- ④:请求已由 begin() 贴出;此处轮询至完成(驱动可在计算推进
    // 循环内穿插 poll() 实现重叠;本方法语义不变)。纯等待循环 → 有界
    // 退避让出核(多 rank 同节点密度下避免与其它 rank 的主机侧工作互
    // 相争抢)。完成前的任何 MPI 错误一律经作业级失败入口中止,不返回、
    // 不释放缓冲。----
    SpinBackoff backoff;
    while (!poll()) {
      backoff.pause();
    }
    return finish_and_unpack();
  }

  // 非阻塞推进:MPI_Testall(全部完成 → true 一次;未完成 → false)。
  // MPI 错误 → 作业级失败(可能仍有 pending 请求)。
  bool poll() override {
    if (!posted_ || requests_done_ || requests.empty()) {
      return true;
    }
    int flag = 0;
    const int rc =
        MPI_Testall(static_cast<int>(requests.size()), requests.data(), &flag,
                    kContractChecks ? statuses_.data() : MPI_STATUSES_IGNORE);
    if (rc != MPI_SUCCESS) {
      fail_job("MPI_Testall failed (requests may still be pending)");
    }
    if (flag == 0) {
      return false;
    }
    requests_done_ = true;
    return true;
  }

  std::vector<compression::CompressedBlock> unpack_received() {
    std::vector<compression::CompressedBlock> received;
    if constexpr (kContractChecks) {
      // 防御:实际到达字节数必须与协商长度一致(不依赖 decode 侧的
      // 间接症状)。大包按分片到达,逐分片核对后按包汇总。
      std::vector<std::uint64_t> arrived(incoming.size(), 0);
      for (std::size_t si = 0; si < segments_.size(); ++si) {
        const auto& segment = segments_[si];
        if (!segment.incoming) continue;
        int actual = 0;
        if (MPI_Get_count(&statuses_[si], MPI_BYTE, &actual) != MPI_SUCCESS ||
            actual != segment.length) {
          throw_exchange("received segment of " + std::to_string(actual) +
                         " bytes from rank " +
                         std::to_string(incoming[segment.index].src) +
                         ", negotiated segment " + std::to_string(segment.length));
        }
        arrived[segment.index] += static_cast<std::uint64_t>(actual);
      }
      for (std::size_t i = 0; i < incoming.size(); ++i) {
        if (incoming[i].local) continue;
        if (arrived[i] != incoming[i].length) {
          throw_exchange("received " + std::to_string(arrived[i]) + " bytes from rank " +
                         std::to_string(incoming[i].src) + ", negotiated " +
                         std::to_string(incoming[i].length));
        }
      }
    }
    // 解包(按源端点升序、源内保持发送序 —— incoming 已按 (src, 序) 排列)。
    for (Incoming& in : incoming) {
      std::vector<compression::CompressedBlock> blocks =
          decode_message(in.buffer.data(), in.buffer.size());
      received.insert(received.end(), std::make_move_iterator(blocks.begin()),
                      std::make_move_iterator(blocks.end()));
    }
    return received;
  }

  // Wait/Test 全部完成后的解包(failed-clean:轮计数关闭、槽位释放)。
  std::vector<compression::CompressedBlock> finish_and_unpack() {
    std::vector<compression::CompressedBlock> received;
    try {
      received = unpack_received();
    } catch (...) {
      finish_clean();
      throw;
    }
    // 发送缓冲请求完成后方可复用/释放(生命周期规则)。
    outbound_packets.clear();
    incoming.clear();
    report_ledger();
    requests.clear();
    posted_ = false;
    finish_clean();
    return received;
  }

  // 干净退出(成功 / 协同失败 / 请求全清后的协议失败):轮计数关闭、
  // 槽位释放、标记完成(析构不再干预)。
  void finish_clean() {
    finished = true;
    ex->op_open = false;
    detail::note_exchange_round_closed();
  }

  void abandon() override {
    // 仅异常展开路径到达(正常控制流不得丢弃 pending 操作)。
    // ④状态机:请求已在 begin() 贴出且未全部完成 → 本地清理不再可能
    //(在途 MPI 请求与接收缓冲不可弃管)—— 诊断后经作业级失败入口
    // 中止,不静默、不带在途请求展开。贴出前(协商/打包阶段失败)保持
    // 原路径:毒化 + 计数兜底 + 契约诊断,允许随后进入作业级失败。
    if (posted_ && !requests_done_ && !requests.empty()) {
      std::fprintf(stderr,
                   "[rank %d] compqsim: exchange operation abandoned with posted "
                   "requests (job-level abort; local cleanup impossible)\n",
                   ex->rank);
      std::fflush(stderr);
      fail_job("abandoned exchange operation with in-flight MPI requests");
    }
    ex->poisoned = true;
    ex->op_open = false;
    detail::note_exchange_round_closed();
    if constexpr (kContractChecks) {
      std::fprintf(stderr,
                   "[rank %d] compqsim: exchange operation abandoned without complete()"
                   " (a job-level failure path must follow)\n",
                   ex->rank);
      std::fflush(stderr);
    }
    finished = true;
    outbound_packets.clear();
    incoming.clear();
    report_ledger();
    requests.clear();
    posted_ = false;
  }
};

MpiBlockExchange::MpiBlockExchange(ExchangeConfig cfg) : st_(new State) {
  st_->cfg = std::move(cfg);
  if (!execution_session_active()) {
    throw_exchange("requires an active execution session");
  }
  const ExecutionSessionInfo info = execution_session_info();
  st_->rank = info.rank;
  st_->size = info.size;
  st_->comm = detail::session_comm();
}

MpiBlockExchange::~MpiBlockExchange() = default;

int MpiBlockExchange::rank() const { return st_->rank; }
int MpiBlockExchange::size() const { return st_->size; }

ExchangeOperation MpiBlockExchange::begin(std::vector<OutboundBlocks> outbound) {
  if (st_->op_open) {
    throw_exchange("rank " + std::to_string(st_->rank) +
                   " began a second exchange while an operation is pending");
  }
  if (st_->poisoned) {
    throw_exchange("rank " + std::to_string(st_->rank) +
                   "'s exchange was poisoned by an abandoned operation"
                   " (a job-level failure path must follow)");
  }
  st_->op_open = true;
  // 交换轮自此开启(含契约构建延迟失败路径);complete/放弃关闭。
  detail::note_exchange_round_open();

  auto op = std::make_unique<Op>();
  op->ex = st_.get();

  // Empty singleton rounds still own the slot until complete() or abandon().
  if (st_->size == 1 && outbound.empty()) {
    return ExchangeOperation::make(std::move(op));
  }

  // 打包(dst 越界守卫两构建都保留,单分支轻量守卫;契约构建的本地失败
  // —— 含打包抛错与超界遍历 —— 延迟到就绪确认协同失败,正式构建直接
  // 抛出链,由执行区统一 Abort)。
  // 稀疏按目标分组(仅本轮实际目标建项;map 序即目标 rank 升序)。
  std::map<int, std::vector<std::vector<std::byte>>> per_dst;
  const auto pack_all = [&]() {
    for (OutboundBlocks& out : outbound) {
      if (out.dst < 0 || out.dst >= st_->size) {
        throw_exchange("outbound dst " + std::to_string(out.dst) + " out of range");
      }
      // 同一 dst 可出现多个发送条目:追加而非赋值覆盖(否则前条块被静默
      // 丢弃),与 LoopbackNetwork 的投递语义一致。
      auto packets = pack_blocks(out.blocks, st_->cfg.packing);
      if (packets.empty()) continue;
      auto& dst_packets = per_dst[out.dst];
      dst_packets.insert(dst_packets.end(), std::make_move_iterator(packets.begin()),
                         std::make_move_iterator(packets.end()));
    }
    if constexpr (kContractChecks) {
      if (st_->cfg.message_bound != 0) {
        for (const auto& [dst, packets] : per_dst) {
          for (const auto& packet : packets) {
            if (packet.size() > st_->cfg.message_bound) {
              throw_exchange("packet to rank " + std::to_string(dst) + " of " +
                             std::to_string(packet.size()) +
                             " bytes exceeds message bound " +
                             std::to_string(st_->cfg.message_bound));
            }
          }
        }
      }
    }
  };
  bool pack_error = false;
  if constexpr (kContractChecks) {
    try {
      pack_all();
    } catch (const std::exception& e) {
      op->error = e.what();
      pack_error = true;
    }
  } else {
    pack_all();
  }

  // R==1 fast path 的发送缓冲(单 rank 无描述协商可言,complete()
  // 直接解码 outbound_packets)。
  int wire_tag = 7;
  if (st_->size == 1) {
    if (!pack_error) {
      for (auto& [dst, packets] : per_dst) {
        for (auto& packet : packets) {
          op->outbound_packets.emplace_back(dst, std::move(packet));
        }
      }
    }
  }

  if (st_->size > 1) {
    // 描述协商(稀疏 NBX):只与本轮实际目标点对点交换每包长度,无需
    // O(R) 稠密数组与 Alltoall/Alltoallv;无关 rank 对仅经非阻塞屏障
    // 同步。契约构建下本地失败以零描述参与,保持与对端 NBX 对齐;
    // 正式构建无延迟失败概念,恒为打包产物。
    const int phase = static_cast<int>(st_->round_seq % 4);
    ++st_->round_seq;
    wire_tag = 7 + phase;
    const int desc_tag = 11 + phase;

    // 自发直达:本 rank 的包不走网络,直接进 incoming(本地标记)。
    if (!pack_error) {
      const auto self_it = per_dst.find(st_->rank);
      if (self_it != per_dst.end()) {
        for (auto& pkt : self_it->second) {
          Op::Incoming in;
          in.src = st_->rank;
          in.length = static_cast<std::uint64_t>(pkt.size());
          in.buffer = std::move(pkt);
          in.local = true;
          op->incoming.push_back(std::move(in));
        }
        per_dst.erase(self_it);
      }
    }

    // 全部描述先备齐(reserve 后统一填充)再贴出发送,保证发送缓冲
    // 指针在 MPI_Issend 期间稳定。
    struct PendingDesc {
      int dst;
      std::vector<std::uint64_t> lens;
    };
    std::vector<PendingDesc> pending_descs;
    pending_descs.reserve(per_dst.size());
    if (!pack_error) {
      constexpr std::size_t kMaxDescPackets =
          static_cast<std::size_t>(std::numeric_limits<int>::max()) /
          sizeof(std::uint64_t);
      for (const auto& [dst, packets] : per_dst) {
        if (packets.empty()) continue;
        if (packets.size() > kMaxDescPackets) {
          op->fail_job("outbound packet count exceeds MPI int limit");
        }
        PendingDesc pd;
        pd.dst = dst;
        pd.lens.reserve(packets.size());
        for (const auto& packet : packets) {
          pd.lens.push_back(static_cast<std::uint64_t>(packet.size()));
        }
        pending_descs.push_back(std::move(pd));
      }
    }
    std::vector<MPI_Request> desc_reqs;
    desc_reqs.reserve(pending_descs.size());
    for (const auto& pd : pending_descs) {
      MPI_Request req = MPI_REQUEST_NULL;
      const int desc_bytes =
          static_cast<int>(pd.lens.size() * sizeof(std::uint64_t));
      if (MPI_Issend(pd.lens.empty() ? nullptr : pd.lens.data(), desc_bytes, MPI_BYTE,
                     pd.dst, desc_tag, st_->comm, &req) != MPI_SUCCESS) {
        op->fail_job("MPI_Issend failed during descriptor negotiation");
      }
      desc_reqs.push_back(req);
    }

    // Hoefler NBX 推进:边排干入站描述边等发送/屏障完成。屏障在本
    // rank 全部描述发送完成（即对端已 MPI_Mrecv 匹配）之后才进入,
    // 故屏障完成时无人仍有未被匹配的描述在途。
    std::map<int, std::vector<std::uint64_t>> recvd_descs;
    MPI_Request barrier_req = MPI_REQUEST_NULL;
    bool sends_done = false;
    bool barrier_done = false;
    while (!(sends_done && barrier_done)) {
      for (;;) {
        int flag = 0;
        MPI_Message msg;
        MPI_Status status;
        if (MPI_Improbe(MPI_ANY_SOURCE, desc_tag, st_->comm, &flag, &msg, &status) !=
            MPI_SUCCESS) {
          op->fail_job("MPI_Improbe failed during descriptor negotiation");
        }
        if (flag == 0) break;
        int bytes = 0;
        if (MPI_Get_count(&status, MPI_BYTE, &bytes) != MPI_SUCCESS || bytes < 0 ||
            bytes % static_cast<int>(sizeof(std::uint64_t)) != 0) {
          op->fail_job("descriptor byte count is not a whole number of packet lengths");
        }
        const int src = status.MPI_SOURCE;
        std::vector<std::uint64_t> lens(static_cast<std::size_t>(bytes) /
                                        sizeof(std::uint64_t));
        if (MPI_Mrecv(lens.empty() ? nullptr : lens.data(), bytes, MPI_BYTE, &msg,
                      MPI_STATUS_IGNORE) != MPI_SUCCESS) {
          op->fail_job("MPI_Mrecv failed during descriptor negotiation");
        }
        recvd_descs[src] = std::move(lens);
      }
      if (!sends_done) {
        int all_sent = desc_reqs.empty() ? 1 : 0;
        if (all_sent == 0 &&
            MPI_Testall(static_cast<int>(desc_reqs.size()), desc_reqs.data(), &all_sent,
                        MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
          op->fail_job("MPI_Testall failed during descriptor negotiation");
        }
        if (all_sent != 0) {
          sends_done = true;
          if (MPI_Ibarrier(st_->comm, &barrier_req) != MPI_SUCCESS) {
            op->fail_job("MPI_Ibarrier failed during descriptor negotiation");
          }
        }
      } else {
        int bflag = 0;
        if (MPI_Test(&barrier_req, &bflag, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
          op->fail_job("MPI_Test failed during descriptor negotiation");
        }
        if (bflag != 0) barrier_done = true;
      }
    }

    if constexpr (kContractChecks) {
      // 契约构建:声明长度超界遍历与接收预算检查(本地判定,延迟到
      // 就绪确认协同失败)。
      if (!pack_error) {
        for (const auto& [src, lens] : recvd_descs) {
          for (const std::uint64_t len : lens) {
            if (st_->cfg.message_bound != 0 && len > st_->cfg.message_bound &&
                op->error.empty()) {
              op->error = "declared packet of " + std::to_string(len) +
                          " bytes from rank " + std::to_string(src) +
                          " exceeds message bound " +
                          std::to_string(st_->cfg.message_bound);
            }
          }
        }
      }
    }
    // 落实期望接收(功能骨架:源端点 + 协商长度;本地包已先行直达)。
    for (const auto& [src, lens] : recvd_descs) {
      for (const std::uint64_t len : lens) {
        Op::Incoming in;
        in.src = src;
        in.length = len;
        op->incoming.push_back(std::move(in));
      }
    }
    // 保持“按源端点升序、源内保持发送序”的既有到达次序契约。
    std::stable_sort(op->incoming.begin(), op->incoming.end(),
                     [](const Op::Incoming& a, const Op::Incoming& b) {
                       return a.src < b.src;
                     });
    // 落实发送缓冲:在描述协商读取 per_dst 之后 move(先转移会掏空
    // payload,协商得到零长度)。
    if (!pack_error) {
      for (auto& [dst, packets] : per_dst) {
        for (auto& packet : packets) {
          op->outbound_packets.emplace_back(dst, std::move(packet));
        }
      }
    }
  }
  // ④:贴出(本地直达包除外,已在 incoming 中就绪)—— 分配先行
  // (接收缓冲与请求数组),Irecv/Isend 立即贴出;贴出段任何失败经
  // 作业级失败入口中止,不返回。此后请求由操作对象持有,
  // poll()/complete() 推进;发送缓冲在请求完成前不得复用。
  // 打包失败(pack_error)时发送描述为零(outbound_packets 为空),但仍须
  // 按协商的入站描述贴出接收:对端已贴出发送,跳过接收会使其挂起并把
  // 消息残留到下一轮。就绪确认失败后由 complete() 的排干路径统一收尾。
  if (st_->size > 1) {
    try {
      for (Op::Incoming& in : op->incoming) {
        if (!in.local) in.buffer.resize(static_cast<std::size_t>(in.length));
      }
      // Segment every packet for posting: MPI counts are int-sized, and
      // same-tag messages from one peer match in posting order, so the
      // segment sequence reassembles each packet in place.
      op->segments_.clear();
      for (std::size_t i = 0; i < op->incoming.size(); ++i) {
        if (op->incoming[i].local) continue;
        const auto length = op->incoming[i].length;
        for (std::uint64_t off = 0; off < length; off += kSegmentBytes)
          op->segments_.push_back(
              {true, i, off, static_cast<int>(std::min(kSegmentBytes, length - off))});
      }
      for (std::size_t i = 0; i < op->outbound_packets.size(); ++i) {
        const auto length = op->outbound_packets[i].second.size();
        for (std::size_t off = 0; off < length; off += kSegmentBytes)
          op->segments_.push_back(
              {false, i, off, static_cast<int>(std::min<std::size_t>(kSegmentBytes, length - off))});
      }
      if (op->segments_.size() >
          static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw_exchange("total MPI request count exceeds int limit");
      }
      op->requests.assign(op->segments_.size(), MPI_REQUEST_NULL);
      if constexpr (kContractChecks) {
        op->statuses_.assign(op->requests.size(), MPI_Status{});
      }
      op->report_ledger();  // All potentially allocating bookkeeping precedes MPI posts.
      for (std::size_t si = 0; si < op->segments_.size(); ++si) {
        const auto& segment = op->segments_[si];
        if (segment.incoming) {
          Op::Incoming& in = op->incoming[segment.index];
          if (MPI_Irecv(in.buffer.data() + static_cast<std::size_t>(segment.offset),
                        segment.length, MPI_BYTE, in.src,
                        wire_tag, st_->comm, &op->requests[si]) != MPI_SUCCESS) {
            throw_exchange("MPI_Irecv failed while posting exchange requests");
          }
        } else {
          auto& [dst, packet] = op->outbound_packets[segment.index];
          if (MPI_Isend(const_cast<std::byte*>(packet.data() +
                                               static_cast<std::size_t>(segment.offset)),
                        segment.length, MPI_BYTE, dst, wire_tag, st_->comm,
                        &op->requests[si]) != MPI_SUCCESS) {
            throw_exchange("MPI_Isend failed while posting exchange requests");
          }
        }
      }
      op->posted_ = true;
    } catch (const std::exception& e) {
      op->fail_job(e.what());
    } catch (...) {
      op->fail_job("unknown exception in exchange post region");
    }
  }
  if (!op->posted_) op->report_ledger();
  return ExchangeOperation::make(std::move(op));
}

}  // namespace communication
}  // namespace compqsim
