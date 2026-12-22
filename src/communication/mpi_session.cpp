#include "communication/mpi_session.hpp"
#include "compqsim/execution_session.hpp"
#include "core/errors.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpi.h>

#include "build_config.hpp"
#include "communication/mpi_internal.hpp"

namespace compqsim {
namespace {

// 会话状态(进程级单例;首版单会话,公共 API 内部转交本对象)。
// comm = 库专用通信域(MPI_Comm_dup(MPI_COMM_WORLD)):库内全部通信都
// 经过它,与调用者上下文天然隔离(tag/上下文不串扰)。local_comm 由 comm
// 派生(SHARED 域),承载节点内身份;node_* 为节点拓扑快照(按节点代表
// rank —— 节点内最小全局 rank —— 升序编号,不依赖主机名/IP)。
struct ExecutionSession {
  bool initialized = false;
  bool finalized = false;
  bool owned = false;
  int rank = 0;
  int size = 1;
  MPI_Comm comm = MPI_COMM_NULL;
  MPI_Comm local_comm = MPI_COMM_NULL;
  int local_rank = 0;
  int local_size = 1;
  int node_id = 0;
  int node_count = 1;
  std::shared_ptr<const ClusterTopology> topology;
  std::uint64_t next_run_id = 1;
  // 未完成交换轮计数(begin 开启、complete 关闭):finalize 前置守卫。
  std::uint64_t open_exchange_rounds = 0;
  std::uint64_t sparse_exchange_seq = 0;
  // 会话唯一持有的设备块传输(计划 C9):setup 注入,finalize reset。
  std::unique_ptr<bulk::DeviceBulkTransport> transport;
  std::function<void()> transport_on_reset;
  int transport_world_size = 0;
  int transport_device_id = -1;
  std::uint64_t transport_physical_hash = 0;
  std::uint64_t transport_tile_bytes = 0;
  // 会话 transport 的全局一致代次:每次成功(重)建递增。结果对象记录其
  // 绑定代次,查询入口据此判断是否需要全体一致地重建,避免按本地设备
  // 匹配与否分裂集体调用序列(见 runtime/distributed_result.cpp)。
  std::uint64_t transport_generation = 0;
};

ExecutionSession& session() {
  static ExecutionSession st;
  return st;
}

void require_active(const char* where) {
  const ExecutionSession& st = session();
  if (!st.initialized || st.finalized) {
    throw_invalid(std::string(where) +
                  ": execution session is not active (initialize_execution_session first)");
  }
}

// 执行/收尾期 MPI 调用失败:返回码是唯一错误信号(用户会话可能装
// MPI_ERRORS_RETURN,吞掉返回码会静默损坏)。可能单 rank 不对称 →
// 与既有 poll() fail-fast 先例一致,走作业级中止,不新增集体。
[[noreturn]] void abort_job(MPI_Comm comm, int code) {
  // 唯一作业级终止标记:全部 abort 路径汇聚于此,测试以此为统一证据
  // (根因诊断由各调用方在进入此处前输出)。固定格式,无动态分配。
  std::fprintf(stderr, "[rank %d] compqsim: MPI_Abort(%d)\n", session().rank, code);
  std::fflush(stderr);
  // C9:作业级中止先尽力中止在途 RCCL 工作(不经全局回调注册表)。
  if (session().transport) session().transport->abort_in_flight();
  MPI_Abort(comm, code);
  std::abort();  // MPI_Abort 未生效时兜底
}

[[noreturn]] void mpi_call_failed(const char* what, int rc) {
  std::fprintf(stderr, "compqsim: MPI call failed: %s (rc=%d, job abort)\n", what, rc);
  std::fflush(stderr);
  // Abort the library's own session communicator when one is active
  // (borrowed-mode isolation contract); MPI_COMM_WORLD only before the
  // session communicator exists.
  abort_job(session().comm != MPI_COMM_NULL ? session().comm : MPI_COMM_WORLD, 42);
}

void check_mpi(int rc, const char* what) {
  if (rc != MPI_SUCCESS) mpi_call_failed(what, rc);
}

// 会话建立期失败(d 类):可能单 rank 不对称,其他 rank 已进入下一次
// 集合通信 —— 不做局部恢复(MPI_Comm_free 有集体调用要求,MPI 至多
// init 一次),直接作业级失败。
[[noreturn]] void abort_setup(const char* what) {
  std::fprintf(stderr,
               "compqsim: execution session setup failed: %s "
               "(asymmetric per-rank failure, no local recovery, MPI_Abort 42)\n",
               what);
  std::fflush(stderr);
  const MPI_Comm comm = session().comm != MPI_COMM_NULL ? session().comm : MPI_COMM_WORLD;
  abort_job(comm, 42);
}

// 节点拓扑:节点代表 = 节点内(SHARED 域)最小全局 rank;全体 Allgather
// 代表后按升序唯一化编号。确定性、与部署映射(块/交错)无关。
void build_topology(ExecutionSession& st) {
  int rep = st.rank;
  if (MPI_Allreduce(MPI_IN_PLACE, &rep, 1, MPI_INT, MPI_MIN, st.local_comm) != MPI_SUCCESS) {
    abort_setup("topology: node representative Allreduce failed");
  }
  std::vector<int> reps(static_cast<std::size_t>(st.size), 0);
  if (MPI_Allgather(&rep, 1, MPI_INT, reps.data(), 1, MPI_INT, st.comm) != MPI_SUCCESS) {
    abort_setup("topology: node representative Allgather failed");
  }
  std::vector<int> nodes = reps;
  std::sort(nodes.begin(), nodes.end());
  nodes.erase(std::unique(nodes.begin(), nodes.end()), nodes.end());
  const auto node_index = [&nodes](int rep) {
    return static_cast<int>(std::lower_bound(nodes.begin(), nodes.end(), rep) -
                            nodes.begin());
  };
  st.node_count = static_cast<int>(nodes.size());
  st.node_id = node_index(rep);
  std::vector<int> rank_to_node(static_cast<std::size_t>(st.size), 0);
  for (int r = 0; r < st.size; ++r) {
    rank_to_node[static_cast<std::size_t>(r)] = node_index(reps[static_cast<std::size_t>(r)]);
  }
  st.topology = std::make_shared<const ClusterTopology>(
      ClusterTopology::from_rank_nodes(rank_to_node));
}

}  // namespace

// ---- 公共 API(compqsim 顶层,见 include/compqsim/execution_session.hpp)----

ExecutionSessionInfo initialize_execution_session(int& argc, char**& argv) {
  ExecutionSession& st = session();
  if (st.finalized) {
    // 首版单会话:finalize 后拒绝重建。拥有模式下这是
    // MPI 的硬限制;借用模式下 MPI 仍活着,是本库的单会话选择。
    throw_invalid(
        st.owned
            ? "initialize_execution_session: session was finalized; MPI cannot be "
              "re-initialized in this process"
            : "initialize_execution_session: session was finalized; the library "
              "supports a single session per process in this version");
  }
  if (st.initialized) {
    return execution_session_info();  // 幂等
  }

  int already = 0;
  if (MPI_Initialized(&already) != MPI_SUCCESS) {
    // b 类:MPI 尚未建立,普通抛出,单例保持未初始化。
    throw std::runtime_error("compqsim: MPI_Initialized failed");
  }
  int provided = MPI_THREAD_SINGLE;
  if (already) {
    // 借用:不调用 MPI_Finalize。调用者的线程级别(SINGLE 及以上)已包含
    // “单线程执行 MPI”的承诺 —— 本库为单线程 SPMD,无并发 MPI 调用,
    // 不对借用方提出额外线程级别要求。
    st.owned = false;
    if (MPI_Query_thread(&provided) != MPI_SUCCESS) {
      throw std::runtime_error("compqsim: MPI_Query_thread failed");
    }
  } else {
    st.owned = true;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_SERIALIZED, &provided) != MPI_SUCCESS) {
      // b 类:MPI 未建立,普通抛出,单例保持未初始化。
      st.owned = false;
      throw std::runtime_error("compqsim: MPI_Init_thread failed");
    }
    if (provided < MPI_THREAD_SERIALIZED) {
      // c 类:MPI 保证 provided 各 rank 一致 → 集体 MPI_Finalize 后一致
      // 抛出;单例标记 finalized(MPI 至多 init 一次,不可重启)。
      check_mpi(MPI_Finalize(), "MPI_Finalize after insufficient thread level");
      st.owned = false;
      st.finalized = true;
      throw_invalid(
          "initialize_execution_session: MPI provides less than MPI_THREAD_SERIALIZED");
    }
  }

  // d 类:此后(通信域复制/节点拓扑)失败可能单 rank 不对称 → 作业级
  // 失败,不释放、不重置单例(见 abort_setup)。
  if (MPI_Comm_dup(MPI_COMM_WORLD, &st.comm) != MPI_SUCCESS) {
    abort_setup("MPI_Comm_dup failed");
  }
  check_mpi(MPI_Comm_set_name(st.comm, "CompQSim"), "MPI_Comm_set_name");
  check_mpi(MPI_Comm_rank(st.comm, &st.rank), "MPI_Comm_rank");
  check_mpi(MPI_Comm_size(st.comm, &st.size), "MPI_Comm_size");
  if (MPI_Comm_split_type(st.comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                          &st.local_comm) != MPI_SUCCESS) {
    abort_setup("MPI_Comm_split_type(SHARED) failed");
  }
  check_mpi(MPI_Comm_rank(st.local_comm, &st.local_rank), "MPI_Comm_rank(local)");
  check_mpi(MPI_Comm_size(st.local_comm, &st.local_size), "MPI_Comm_size(local)");
  build_topology(st);
  st.initialized = true;
  return execution_session_info();
}

ExecutionSessionInfo execution_session_info() {
  const ExecutionSession& st = session();
  if (st.finalized) {
    throw_invalid("execution_session_info: session was finalized");
  }
  if (!st.initialized) {
    throw_invalid("execution_session_info: execution session is not initialized");
  }
  ExecutionSessionInfo info;
  info.rank = st.rank;
  info.size = st.size;
  info.local_rank = st.local_rank;
  info.local_size = st.local_size;
  info.node_id = st.node_id;
  info.node_count = st.node_count;
  info.mode = st.owned ? ExecutionSessionMode::kOwned : ExecutionSessionMode::kBorrowed;
  return info;
}

bool execution_session_active() noexcept {
  const ExecutionSession& st = session();
  return st.initialized && !st.finalized;
}

void finalize_execution_session() {
  ExecutionSession& st = session();
  if (!st.initialized || st.finalized) {
    return;  // no-op(未初始化)
  }
  // 关闭契约前置守卫(轻量本地守卫,两构建一致):未完成
  // 交换轮 = 调用误用,本地抛出且不动任何会话资源;调用者可完成该轮后
  // 重新 finalize。不插入 Barrier(Barrier 不能替代通信完成,也不建立
  // 资源安全条件;通信资源由"各调用同步完成"的结构性质保证)。
  if (st.open_exchange_rounds != 0) {
    throw_invalid("finalize_execution_session: " +
                  std::to_string(st.open_exchange_rounds) +
                  " exchange round(s) still open (complete them before finalizing)");
  }
  // 存储集合生命周期契约(仅契约构建):结果对象不得跨 finalize 存活
  //(公共契约既有要求);集合残留 = 调用误用,本地抛出,不动会话资源。
  if (st.transport && st.transport->exclusive_held()) {
    throw_invalid("finalize_execution_session: bulk transport still in exclusive use");
  }
  if constexpr (kContractChecks) {
    if (!communication::detail::memory_sets_empty()) {
      throw_invalid(
          "finalize_execution_session: storage set(s) still alive (results must be "
          "destroyed before finalizing the session)");
    }
    if (communication::detail::memory_active_read_leases() != 0) {
      throw_invalid(
          "finalize_execution_session: active payload read leases still alive");
    }
  }
  // C9:守卫通过后先销毁 transport(注销账本在其析构回调中),再释放 MPI。
  communication::detail::reset_session_bulk_transport();
  // 清理本库资源(借用与拥有同);仅拥有模式调用 MPI_Finalize。
  if (st.local_comm != MPI_COMM_NULL) {
    check_mpi(MPI_Comm_free(&st.local_comm), "MPI_Comm_free(local)");
    st.local_comm = MPI_COMM_NULL;
  }
  if (st.comm != MPI_COMM_NULL) {
    check_mpi(MPI_Comm_free(&st.comm), "MPI_Comm_free");
    st.comm = MPI_COMM_NULL;
  }
  st.initialized = false;
  st.finalized = true;
  st.topology.reset();
  st.sparse_exchange_seq = 0;
  if (st.owned) {
    check_mpi(MPI_Finalize(), "MPI_Finalize");
  }
  // st.owned 保留不清:finalize 后仅在“再 initialize”的诊断信息里区分
  // 拥有/借用(MPI 限制 vs 单会话选择);活跃路径不再读取它。
}

namespace communication {

namespace {

template <typename T>
T allreduce_scalar(T value, MPI_Datatype datatype, MPI_Op op, const char* what) {
  T out = value;
  check_mpi(MPI_Allreduce(&value, &out, 1, datatype, op, session().comm), what);
  return out;
}

}  // namespace

std::uint64_t allreduce_min_u64(std::uint64_t value) {
  require_active("allreduce_min_u64");
  return allreduce_scalar(value, MPI_UINT64_T, MPI_MIN, "MPI_Allreduce(min_u64)");
}

std::uint64_t allreduce_max_u64(std::uint64_t value) {
  require_active("allreduce_max_u64");
  return allreduce_scalar(value, MPI_UINT64_T, MPI_MAX, "MPI_Allreduce(max_u64)");
}

bool allreduce_and(bool value) {
  require_active("allreduce_and");
  int in = value ? 1 : 0;
  int out = 0;
  check_mpi(MPI_Allreduce(&in, &out, 1, MPI_INT, MPI_LAND, session().comm),
            "MPI_Allreduce(and)");
  return out != 0;
}

double allreduce_sum_f64(double value) {
  require_active("allreduce_sum_f64");
  return allreduce_scalar(value, MPI_DOUBLE, MPI_SUM, "MPI_Allreduce(sum_f64)");
}

namespace {

// 打包归约共用:长度一致性由调用方(统计字段布局)保证,此处只守 MPI
// 计数表示范围(执行能力)。
template <typename T>
void allreduce_span_inplace(T* values, std::size_t n, MPI_Datatype datatype, MPI_Op op,
                            const char* where, const char* what) {
  if (n == 0) return;
  check_mpi(MPI_Allreduce(MPI_IN_PLACE, values, detail::checked_mpi_count(n, where), datatype, op,
                          session().comm),
            what);
}

// 单 rank 分配失败:其余 rank 即将进入载荷广播,静默返回必挂死,走作业级
// 终止入口(与查询执行段失败同一协议)。
template <typename T>
void resize_or_abort(std::vector<T>& buffer, std::size_t n, const char* what) {
  try {
    buffer.resize(n);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "compqsim: %s resize failed: %s\n", what, e.what());
    std::fflush(stderr);
    session_abort(42);
  }
}

}  // namespace

void allreduce_sum_u64_span(std::uint64_t* values, std::size_t n) {
  require_active("allreduce_sum_u64_span");
  allreduce_span_inplace(values, n, MPI_UINT64_T, MPI_SUM, "allreduce_sum_u64_span",
                         "MPI_Allreduce(sum_u64_span)");
}

void allreduce_max_u64_span(std::uint64_t* values, std::size_t n) {
  require_active("allreduce_max_u64_span");
  allreduce_span_inplace(values, n, MPI_UINT64_T, MPI_MAX, "allreduce_max_u64_span",
                         "MPI_Allreduce(max_u64_span)");
}

void allreduce_max_f64_span(double* values, std::size_t n) {
  require_active("allreduce_max_f64_span");
  allreduce_span_inplace(values, n, MPI_DOUBLE, MPI_MAX, "allreduce_max_f64_span",
                         "MPI_Allreduce(max_f64_span)");
}

void allreduce_sum_f64_span(double* values, std::size_t n) {
  require_active("allreduce_sum_f64_span");
  allreduce_span_inplace(values, n, MPI_DOUBLE, MPI_SUM, "allreduce_sum_f64_span",
                         "MPI_Allreduce(sum_f64_span)");
}

namespace {

// MPI counts are int-sized; broadcast payloads in same-collective segments
// (every rank derives the same segmentation from the broadcast length).
void broadcast_segmented(std::byte* data, std::uint64_t bytes, int root, const char* what) {
  constexpr std::uint64_t kSegment = detail::kSegmentBytes;
  for (std::uint64_t off = 0; off < bytes; off += kSegment) {
    const int count = static_cast<int>(std::min(kSegment, bytes - off));
    check_mpi(MPI_Bcast(data + static_cast<std::size_t>(off), count, MPI_BYTE, root,
                        session().comm),
              what);
  }
}

}  // namespace

void broadcast_bytes(std::vector<std::byte>& buffer, int root) {
  require_active("broadcast_bytes");
  std::int64_t size = static_cast<std::int64_t>(buffer.size());
  check_mpi(MPI_Bcast(&size, 1, MPI_INT64_T, root, session().comm), "MPI_Bcast(bytes size)");
  if (size < 0) {
    throw std::runtime_error("compqsim: broadcast_bytes: negative length");
  }
  resize_or_abort(buffer, static_cast<std::size_t>(size), "broadcast_bytes");
  broadcast_segmented(buffer.data(), static_cast<std::uint64_t>(size), root,
                      "MPI_Bcast(bytes payload)");
}

void vote_error_or_throw(const std::string& local_error,
                         const std::function<void()>& on_error) {
  require_active("vote_error_or_throw");
  constexpr std::uint64_t kNoError = std::numeric_limits<std::uint64_t>::max();
  const int rank = session().rank;
  const std::uint64_t ticket = allreduce_min_u64(
      local_error.empty() ? kNoError : static_cast<std::uint64_t>(rank));
  if (ticket == kNoError) return;
  if (on_error) on_error();
  std::string message;
  if (static_cast<int>(ticket) == rank) message = local_error;
  std::vector<std::byte> bytes(
      reinterpret_cast<const std::byte*>(message.data()),
      reinterpret_cast<const std::byte*>(message.data()) + message.size());
  broadcast_bytes(bytes, static_cast<int>(ticket));
  throw UniformConfigError(
      std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
}


std::vector<std::byte> gather_bytes_root(const std::vector<std::byte>& sendbuf) {
  require_active("gather_bytes_root");
  const int root = 0;
  const std::int64_t my_bytes = static_cast<std::int64_t>(sendbuf.size());
  std::vector<std::int64_t> counts64(static_cast<std::size_t>(session().size));
  check_mpi(MPI_Allgather(&my_bytes, 1, MPI_INT64_T, counts64.data(), 1, MPI_INT64_T,
                           session().comm),
            "MPI_Allgather(gather_bytes_root counts)");
  std::vector<int> counts(counts64.size());
  std::vector<int> displacements(counts64.size(), 0);
  std::int64_t total = 0;
  for (std::size_t i = 0; i < counts64.size(); ++i) {
    if (counts64[i] < 0 || total > 0x7FFFFFFF - counts64[i]) {
      throw std::runtime_error(
          "compqsim: gather_bytes_root: total bytes exceed MPI count limit");
    }
    counts[i] = detail::checked_mpi_count(static_cast<std::uint64_t>(counts64[i]),
                                          "gather_bytes_root");
    displacements[i] = static_cast<int>(total);
    total += counts64[i];
  }
  std::vector<std::byte> gathered;
  if (session().rank == root && total > 0) {
    resize_or_abort(gathered, static_cast<std::size_t>(total), "gather_bytes_root");
  }
  check_mpi(MPI_Gatherv(const_cast<std::byte*>(sendbuf.data()),
                         static_cast<int>(sendbuf.size()), MPI_BYTE,
                         gathered.empty() ? nullptr : gathered.data(), counts.data(),
                         displacements.data(), MPI_BYTE, root, session().comm),
            "MPI_Gatherv(gather_bytes_root)");
  return gathered;
}

std::vector<std::pair<int, std::vector<std::byte>>> exchange_bytes_sparse(
    const std::vector<std::pair<int, std::vector<std::byte>>>& outgoing) {
  require_active("exchange_bytes_sparse");
  ExecutionSession& st = session();
  // Tag range [20, 27] is reserved for this exchange. Four rotating
  // phases keep consecutive rounds from matching stale messages.
  const int phase =
      static_cast<int>(st.sparse_exchange_seq % detail::kTagPhaseCount);
  ++st.sparse_exchange_seq;
  const int data_tag = detail::kTagSparseBase + phase;

  std::map<int, std::vector<std::byte>> merged;
  for (const auto& [dst, payload] : outgoing) {
    if (dst < 0 || dst >= st.size) {
      mpi_call_failed("exchange_bytes_sparse: dst out of range", MPI_ERR_ARG);
    }
    auto& slot = merged[dst];
    slot.insert(slot.end(), payload.begin(), payload.end());
  }

  std::map<int, std::vector<std::byte>> received;
  if (st.size <= 1) {
    const auto self = merged.find(0);
    if (self != merged.end()) {
      received.emplace(0, std::move(self->second));
    }
    std::vector<std::pair<int, std::vector<std::byte>>> result;
    result.reserve(received.size());
    for (auto& [src, bytes] : received) {
      result.emplace_back(src, std::move(bytes));
    }
    return result;
  }

  std::vector<std::pair<int, std::vector<std::byte>>> remotes;
  remotes.reserve(merged.size());
  for (auto& [dst, payload] : merged) {
    if (dst == st.rank) {
      received.emplace(dst, std::move(payload));
    } else {
      remotes.emplace_back(dst, std::move(payload));
    }
  }

  constexpr std::size_t kSparseSegmentBytes = static_cast<std::size_t>(detail::kSegmentBytes);
  std::vector<detail::NbxSendSegment> sends;
  sends.reserve(remotes.size());
  for (const auto& [dst, pkt] : remotes) {
    if (pkt.empty()) {
      sends.push_back({dst, nullptr, 0});
      continue;
    }
    for (std::size_t off = 0; off < pkt.size(); off += kSparseSegmentBytes) {
      const std::size_t chunk = std::min(kSparseSegmentBytes, pkt.size() - off);
      sends.push_back({dst, pkt.data() + off,
                       detail::checked_mpi_count(chunk, "exchange_bytes_sparse")});
    }
  }

  detail::nbx_exchange_sparse(
      st.comm, data_tag, sends,
      [&](int src, int count, MPI_Message* msg) {
        std::vector<std::byte> buf(static_cast<std::size_t>(count));
        check_mpi(MPI_Mrecv(count > 0 ? buf.data() : nullptr, count, MPI_BYTE, msg,
                            MPI_STATUS_IGNORE),
                  "MPI_Mrecv(exchange_bytes_sparse)");
        auto& slot = received[src];
        if (slot.empty()) {
          slot = std::move(buf);
        } else {
          slot.insert(slot.end(), buf.begin(), buf.end());
        }
      },
      [](const char* what) { mpi_call_failed(what, MPI_ERR_OTHER); });

  std::vector<std::pair<int, std::vector<std::byte>>> result;
  result.reserve(received.size());
  for (auto& [src, bytes] : received) {
    result.emplace_back(src, std::move(bytes));
  }
  return result;
}

void session_barrier() {
  require_active("session_barrier");
  check_mpi(MPI_Barrier(session().comm), "MPI_Barrier");
}

std::vector<std::uint64_t> local_allgather_u64(std::uint64_t value) {
  require_active("local_allgather_u64");
  const ExecutionSession& st = session();
  const std::size_t n = static_cast<std::size_t>(st.local_size);
  std::vector<std::uint64_t> all(n, 0);
  check_mpi(MPI_Allgather(&value, 1, MPI_UINT64_T, all.data(), 1, MPI_UINT64_T, st.local_comm),
            "MPI_Allgather(local)");
  return all;
}

void session_abort(int code) {
  abort_job(session().comm != MPI_COMM_NULL ? session().comm : MPI_COMM_WORLD, code);
}

std::uint64_t allocate_run_id() {
  require_active("allocate_run_id");
  ExecutionSession& st = session();
  if (st.next_run_id >= (std::uint64_t{1} << 63))
    throw_invalid("session storage identity exhausted");
  const std::uint64_t id = st.next_run_id;
  ++st.next_run_id;  // SPMD 集体调用 → 各 rank 一致递增
  return id;
}

std::shared_ptr<const ClusterTopology> session_topology() {
  const ExecutionSession& st = session();
  if (!st.initialized || st.finalized) return nullptr;
  return st.topology;
}

namespace detail {

int checked_mpi_count(std::uint64_t bytes, const char* what) {
  if (bytes > 0x7FFFFFFFull) {
    throw std::runtime_error(std::string("compqsim: ") + what +
                             ": byte count exceeds MPI count limit");
  }
  return static_cast<int>(bytes);
}

MPI_Comm session_comm() {
  require_active("session_comm");
  return session().comm;
}

void note_exchange_round_open() {
  require_active("note_exchange_round_open");
  ++session().open_exchange_rounds;
}

void note_exchange_round_closed() {
  // 关闭与开启严格成对(begin 开启,complete 关闭);失衡即内部缺陷。
  if (session().open_exchange_rounds == 0) {
    throw_invalid("note_exchange_round_closed: exchange round accounting underflow");
  }
  --session().open_exchange_rounds;
}

BulkTransportKey session_bulk_transport_key() {
  const ExecutionSession& st = session();
  BulkTransportKey key;
  key.installed = st.transport != nullptr;
  key.world_size = st.transport_world_size;
  key.device_id = st.transport_device_id;
  key.physical_hash = st.transport_physical_hash;
  return key;
}

bulk::DeviceBulkTransport* session_bulk_transport() {
  return session().transport.get();
}

std::uint64_t session_bulk_tile_bytes() { return session().transport_tile_bytes; }

std::uint64_t session_bulk_generation() {
  return session().transport_generation;
}

void install_session_bulk_transport(std::unique_ptr<bulk::DeviceBulkTransport> transport,
                                    BulkTransportKey key, std::uint64_t tile_bytes,
                                    std::function<void()> on_reset) {
  ExecutionSession& st = session();
  if (st.transport && st.transport->exclusive_held()) {
    throw_invalid("install_session_bulk_transport: transport in use");
  }
  st.transport = std::move(transport);
  st.transport_on_reset = std::move(on_reset);
  st.transport_world_size = key.world_size;
  st.transport_device_id = key.device_id;
  st.transport_physical_hash = key.physical_hash;
  st.transport_tile_bytes = tile_bytes;
  // 每次成功安装(含重建)使全局代次前进;所有 rank 经同一集体决策进入
  // 该函数,故代次在所有 rank 上一致。
  ++st.transport_generation;
}

void reset_session_bulk_transport() {
  ExecutionSession& st = session();
  if (!st.transport) return;
  if (st.transport->exclusive_held()) {
    throw_invalid("reset_session_bulk_transport: transport in use");
  }
  ++st.transport_generation;  // 集体销毁:代次递增使旧结果感知失效
  // 受控释放第一步:物理 staging 必须经检查释放成功(析构的 best-effort
  // 路径只用于异常退场,不得作为重建/finalize 的正常释放手段)。
  try {
    st.transport->release_staging();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "compqsim: controlled staging release failed: %s\n",
                 e.what() != nullptr ? e.what() : "unknown error");
    std::fflush(stderr);
    session_abort(42);
  }
  // 再销毁 transport 并执行外部清账回调,最后清空键字段。
  st.transport.reset();
  if (st.transport_on_reset) st.transport_on_reset();
  st.transport_on_reset = nullptr;
  st.transport_world_size = 0;
  st.transport_device_id = -1;
  st.transport_physical_hash = 0;
  st.transport_tile_bytes = 0;
}

bool bulk_transport_in_use() {
  const ExecutionSession& st = session();
  return st.transport && st.transport->exclusive_held();
}

}  // namespace detail

}  // namespace communication
}  // namespace compqsim
