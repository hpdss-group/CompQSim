#include "communication/mpi_exchange.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpi.h>

#include "build_config.hpp"
#include "memory/memory_manager.hpp"
#include "communication/mpi_internal.hpp"
#include "communication/mpi_session.hpp"
#include "spin_backoff.hpp"

namespace compqsim {
namespace communication {
namespace {

[[noreturn]] void throw_exchange(const std::string& what) {
  throw std::runtime_error("compqsim: exchange: " + what);
}

// 数据交换消息 tag。窗口协议在每次交换内串行完成 begin→complete,
// 单一 tag 已保证匹配(描述协商确定了消息集合与顺序)。库专用通信域
//(会话 dup)进一步与调用者上下文隔离。
constexpr int kWireTag = 7;

// 作业级失败入口(保护区专用,不返回;MPI 实现 = 会话 Abort)。
[[noreturn]] void mpi_job_abort() {
  session_abort(42);
}

}  // namespace

struct MpiBlockExchange::State {
  ExchangeConfig cfg;
  int rank = 0;
  int size = 1;
  MPI_Comm comm = MPI_COMM_NULL;  // 会话专用通信域(构造时快照;NULL=未建立)
  bool op_open = false;           // 单槽:存在未完成操作
  bool poisoned = false;          // 曾有操作被放弃 → 拒绝后续 begin
  std::uint64_t trace_sequence = 0;
};

// 单次交换的操作实现:持有发送缓冲与协商接收(以及契约构建的本地
// 失败原因)。MPI 请求仅存在于 complete() 保护区内部(Irecv/Isend 与
// Waitall 之间)—— 除此之外的一切状态恒无在途请求。
struct MpiBlockExchange::Op : ExchangeOperation::Impl {
  struct Incoming {
    int src = 0;
    std::uint64_t length = 0;
    std::vector<std::byte> buffer;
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
  bool posted_ = false;
  bool requests_done_ = false;
  std::size_t receive_request_count = 0;
  bool receives_done_ = false;
  bool received_taken_ = false;

  bool trace_ready = false;
  std::uint64_t trace_sequence = 0;
  std::uint64_t begin_ns = 0, posted_ns = 0, recv_ns = 0, all_ns = 0;

  static std::uint64_t trace_now_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
  }

  void observe_receives() {
    if (!trace_ready || recv_ns || !posted_) return;
    // Observe without consuming requests: Testall still owns their completion
    // and the receive statuses used by the contract length checks.
    for (std::size_t i = 0; i < receive_request_count; ++i) {
      int ready = 0;
      if (MPI_Request_get_status(requests[i], &ready, MPI_STATUS_IGNORE) != MPI_SUCCESS)
        fail_job("MPI_Request_get_status failed while tracing receive readiness");
      if (!ready) return;
    }
    recv_ns = receive_request_count == 0 ? posted_ns : trace_now_ns();
  }

  void trace_all_complete() {
    if (!trace_ready || all_ns) return;
    all_ns = trace_now_ns();
    // These are first host observations, not exact transport completion times.
    if (!recv_ns) recv_ns = receive_request_count == 0 ? posted_ns : all_ns;
    const auto receives = receive_request_count;
    const auto sends = requests.size() - receives;
    std::fprintf(stderr,
        "MPI_READY rank=%d exchange=%llu begin_ns=%llu posted_ns=%llu recv_ns=%llu all_ns=%llu nrecv=%zu nsend=%zu\n",
        ex->rank, static_cast<unsigned long long>(trace_sequence),
        static_cast<unsigned long long>(begin_ns), static_cast<unsigned long long>(posted_ns),
        static_cast<unsigned long long>(recv_ns), static_cast<unsigned long long>(all_ns),
        receives, sends);
    std::fflush(stderr);
  }

  std::string ledger_key = "exchange:" + std::to_string(reinterpret_cast<std::uintptr_t>(this));
  ~Op() override {
    memory::MemoryManager::instance().note_external_host_usage(ledger_key, 0);
  }
  void report_ledger() {
    std::uint64_t bytes = 0;
    for (const auto& packet : outbound_packets) bytes += packet.second.capacity();
    for (const auto& in : incoming) bytes += in.buffer.capacity();
    bytes += requests.capacity() * sizeof(MPI_Request) + statuses_.capacity() * sizeof(MPI_Status);
    memory::MemoryManager::instance().note_external_host_usage(ledger_key, bytes);
  }

  // 保护区失败 → 作业级失败(先诊断后中止;绝不带在途请求展开)。
  [[noreturn]] void fail_job(const char* what) {
    std::fprintf(stderr, "[rank %d] compqsim: exchange protected region failure: %s\n",
                 ex->rank, what);
    std::fflush(stderr);
    mpi_job_abort();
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
        // ④:请求可能已贴出(错误在就绪确认才全体可见)。全体 rank 对称
        // 进入本分支 → 双方请求终将匹配完成;排干后方可释放缓冲。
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
      posted_ = false;  // 回环:无在途请求
      std::vector<compression::CompressedBlock> received;
      for (auto& [dst, packet] : outbound_packets) {
        if (dst != 0) {
          throw_exchange("singleton exchange with dst " + std::to_string(dst));
        }
        std::vector<compression::CompressedBlock> blocks =
            decode_message(packet.data(), packet.size());
        received.insert(received.end(), std::make_move_iterator(blocks.begin()),
                        std::make_move_iterator(blocks.end()));
      }
      trace_all_complete();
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
      trace_all_complete();
      return true;
    }
    observe_receives();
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
    trace_all_complete();
    return true;
  }

  bool receives_ready() override {
    // Completing a receive subset would replace its final Testall statuses;
    // checked builds keep the original collective/length-validation path.
    if constexpr (kContractChecks) return false;
    if (ex->size == 1 || finished || !posted_ || received_taken_) return false;
    if (receives_done_) return true;
    int ready = requests_done_ || receive_request_count == 0;
    if (!ready && MPI_Testall(static_cast<int>(receive_request_count), requests.data(),
                             &ready, MPI_STATUSES_IGNORE) != MPI_SUCCESS)
      fail_job("MPI_Testall failed while completing exchange receives");
    if (!ready) return false;
    receives_done_ = true;
    if (trace_ready && !recv_ns)
      recv_ns = receive_request_count == 0 ? posted_ns : trace_now_ns();
    return true;
  }

  std::vector<compression::CompressedBlock> take_received() override {
    if (kContractChecks || ex->size == 1 || finished || received_taken_ || !receives_done_)
      throw std::invalid_argument("compqsim: exchange receives are not available for early consumption");
    try {
      auto received = unpack_received();
      received_taken_ = true;
      incoming.clear();
      report_ledger();
      return received;
    } catch (const std::exception& error) {
      // Sends may still read owned packet buffers: never unwind their owner.
      fail_job(error.what());
    } catch (...) {
      fail_job("unknown exception while unpacking early exchange receives");
    }
  }

  std::vector<compression::CompressedBlock> unpack_received() {
    std::vector<compression::CompressedBlock> received;
    if constexpr (kContractChecks) {
      // 防御:实际到达字节数必须与协商长度一致(不依赖 decode 侧的
      // 间接症状)。
      for (std::size_t i = 0; i < incoming.size(); ++i) {
        int actual = 0;
        if (MPI_Get_count(&statuses_[i], MPI_BYTE, &actual) != MPI_SUCCESS ||
            static_cast<std::uint64_t>(actual) != incoming[i].length) {
          throw_exchange("received " + std::to_string(actual) + " bytes from rank " +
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
      if (!received_taken_) received = unpack_received();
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
  const char* trace = std::getenv("COMPQSIM_MPI_READY_TRACE");
  op->trace_ready = trace && std::strcmp(trace, "1") == 0;
  if (op->trace_ready) {
    op->trace_sequence = ++st_->trace_sequence;
    op->begin_ns = Op::trace_now_ns();
  }

  // 打包(dst 越界守卫两构建都保留,单分支轻量守卫;契约构建的本地失败
  // —— 含打包抛错与超界遍历 —— 延迟到就绪确认协同失败,正式构建直接
  // 抛出链,由执行区统一 Abort)。
  std::vector<std::vector<std::vector<std::byte>>> per_dst(
      static_cast<std::size_t>(st_->size));
  const auto pack_all = [&]() {
    for (OutboundBlocks& out : outbound) {
      if (out.dst < 0 || out.dst >= st_->size) {
        throw_exchange("outbound dst " + std::to_string(out.dst) + " out of range");
      }
      per_dst[static_cast<std::size_t>(out.dst)] = pack_blocks(out.blocks, st_->cfg.packing);
    }
    if constexpr (kContractChecks) {
      if (st_->cfg.message_bound != 0) {
        for (std::size_t dst = 0; dst < per_dst.size(); ++dst) {
          for (const auto& packet : per_dst[dst]) {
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

  // 描述协商(对称集体,无阻塞 Probe):① Alltoall 每目标包数;
  // ② Alltoallv 展平的每包长度。契约构建下本地失败以零描述参与,保持
  // 对齐;正式构建无延迟失败概念,恒为打包产物。
  const int R = st_->size;
  std::vector<int> send_counts(static_cast<std::size_t>(R), 0);
  std::vector<int> send_lengths;
  if (!pack_error) {
    for (int dst = 0; dst < R; ++dst) {
      send_counts[static_cast<std::size_t>(dst)] =
          static_cast<int>(per_dst[static_cast<std::size_t>(dst)].size());
      for (const auto& packet : per_dst[static_cast<std::size_t>(dst)]) {
        if (packet.size() > 0x7FFFFFFFull) {
          // 集体协商已开始,失败不对称 → 撤销槽位后抛出(执行区 Abort)。
          st_->op_open = false;
          detail::note_exchange_round_closed();
          throw_exchange("packet exceeds MPI count limit");
        }
        send_lengths.push_back(static_cast<int>(packet.size()));
      }
    }
  }
  std::vector<int> recv_counts(static_cast<std::size_t>(R), 0);
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, st_->comm);
  // 位移 = 各源/目标的起始位置(先写 [r] 再累计;写 [r+1] 会整体错位,
  // raw 块尺寸均一时重叠写入同值而侥幸掩盖,有损变长载荷即暴露)。
  std::vector<int> recv_displacements(static_cast<std::size_t>(R), 0);
  int total_in = 0;
  for (int r = 0; r < R; ++r) {
    recv_displacements[static_cast<std::size_t>(r)] = total_in;
    total_in += recv_counts[static_cast<std::size_t>(r)];
  }
  std::vector<int> recv_lengths(static_cast<std::size_t>(std::max(total_in, 0)), 0);
  std::vector<int> send_displacements(static_cast<std::size_t>(R), 0);
  int total_out = 0;
  for (int r = 0; r < R; ++r) {
    send_displacements[static_cast<std::size_t>(r)] = total_out;
    total_out += send_counts[static_cast<std::size_t>(r)];
  }
  MPI_Alltoallv(send_lengths.data(), send_counts.data(), send_displacements.data(),
                MPI_INT, recv_lengths.data(), recv_counts.data(),
                recv_displacements.data(), MPI_INT, st_->comm);

  if constexpr (kContractChecks) {
    // 契约构建:声明长度超界遍历与接收预算检查(本地判定,延迟到就绪
    // 确认协同失败)。
    if (!pack_error) {
      std::uint64_t incoming_bytes = 0;
      for (int src = 0; src < R; ++src) {
        for (int i = 0; i < recv_counts[static_cast<std::size_t>(src)]; ++i) {
          const std::uint64_t len = static_cast<std::uint64_t>(
              recv_lengths[static_cast<std::size_t>(
                  recv_displacements[static_cast<std::size_t>(src)] + i)]);
          if (st_->cfg.message_bound != 0 && len > st_->cfg.message_bound) {
            if (op->error.empty()) {
              op->error = "declared packet of " + std::to_string(len) +
                          " bytes from rank " + std::to_string(src) +
                          " exceeds message bound " + std::to_string(st_->cfg.message_bound);
            }
          }
          incoming_bytes += len;
        }
      }
      if (op->error.empty() && st_->cfg.receive_budget != 0 &&
          incoming_bytes > st_->cfg.receive_budget) {
        op->error = "incoming bytes " + std::to_string(incoming_bytes) +
                    " exceed receive budget " + std::to_string(st_->cfg.receive_budget);
      }
    }
  }
  // 落实期望接收(功能骨架:源端点 + 协商长度)。
  for (int src = 0; src < R; ++src) {
    for (int i = 0; i < recv_counts[static_cast<std::size_t>(src)]; ++i) {
      Op::Incoming in;
      in.src = src;
      in.length = static_cast<std::uint64_t>(recv_lengths[static_cast<std::size_t>(
          recv_displacements[static_cast<std::size_t>(src)] + i)]);
      op->incoming.push_back(std::move(in));
    }
  }
  // 落实发送缓冲:在描述协商读取 per_dst 之后 move(先转移会掏空
  // payload,协商得到零长度 —— 原实现同为协商在前)。
  if (!pack_error) {
    for (int dst = 0; dst < st_->size; ++dst) {
      for (auto& packet : per_dst[static_cast<std::size_t>(dst)]) {
        op->outbound_packets.emplace_back(dst, std::move(packet));
      }
    }
  }
  // ④:贴出(回环除外)—— 分配先行(接收缓冲与请求数组),Irecv/Isend
  // 立即贴出;贴出段任何失败经作业级失败入口中止,不返回。此后请求由
  // 操作对象持有,poll()/complete() 推进;发送缓冲在请求完成前不得复用。
  if (!pack_error && st_->size > 1) {
    try {
      const std::size_t n_in = op->incoming.size();
      const std::size_t n_out = op->outbound_packets.size();
      for (Op::Incoming& in : op->incoming) {
        if (in.length > 0x7FFFFFFFull) {
          throw_exchange("incoming packet exceeds MPI count limit");
        }
        in.buffer.resize(static_cast<std::size_t>(in.length));
      }
      op->requests.assign(n_in + n_out, MPI_REQUEST_NULL);
      op->receive_request_count = n_in;
      if constexpr (kContractChecks) {
        op->statuses_.assign(op->requests.size(), MPI_Status{});
      }
      op->report_ledger();  // All potentially allocating bookkeeping precedes MPI posts.
      for (std::size_t i = 0; i < n_in; ++i) {
        Op::Incoming& in = op->incoming[i];
        MPI_Irecv(in.buffer.data(), static_cast<int>(in.length), MPI_BYTE, in.src,
                  kWireTag, st_->comm, &op->requests[i]);
      }
      for (std::size_t i = 0; i < n_out; ++i) {
        auto& [dst, packet] = op->outbound_packets[i];
        if (packet.size() > 0x7FFFFFFFull) {
          throw_exchange("outgoing packet exceeds MPI count limit");
        }
        MPI_Isend(const_cast<std::byte*>(packet.data()),
                  static_cast<int>(packet.size()), MPI_BYTE, dst, kWireTag, st_->comm,
                  &op->requests[n_in + i]);
      }
      op->posted_ = true;
    } catch (const std::exception& e) {
      op->fail_job(e.what());
    } catch (...) {
      op->fail_job("unknown exception in exchange post region");
    }
  }
  if (!op->posted_) op->report_ledger();
  if (op->trace_ready) {
    op->posted_ns = Op::trace_now_ns();
    if (!op->posted_ || op->incoming.empty()) op->recv_ns = op->posted_ns;
  }
  return ExchangeOperation::make(std::move(op));
}

}  // namespace communication
}  // namespace compqsim
