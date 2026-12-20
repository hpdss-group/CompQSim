// 内部 MPI 类型访问(仅供 src/communication 的 .cpp 包含;<mpi.h> 不得
// 经由本文件进入任何头文件被其他目录引用 —— check_deps 守卫口径)。
// 公共头与 MPI-free 内部头需要会话信息时,一律走 include/compqsim/
// execution_session.hpp 的 MPI-free 结构。
#pragma once

#include <mpi.h>

#include <cstddef>
#include <exception>
#include <thread>
#include <vector>

namespace compqsim {
namespace communication {
namespace detail {

// 会话专用通信域(MPI_Comm_dup(MPI_COMM_WORLD)),库内唯一通信入口。
// 要求活跃会话,否则抛 std::invalid_argument。
MPI_Comm session_comm();

// 消息 tag 布局(全库唯一定义,禁止再散落字面量):线格式 wire [7,10]、
// 描述 desc [11,14]、IPC ack [15,18](四相轮转,避免相邻轮串扰;首轮
// wire 仍用 7,与既有契约一致)、稀疏字节交换 [20,27]。库专用会话
// 通信域进一步与调用者上下文隔离。
inline constexpr int kTagWireBase = 7;
inline constexpr int kTagDescBase = 11;
inline constexpr int kTagIpcAckBase = 15;
inline constexpr int kTagSparseBase = 20;
inline constexpr int kTagPhaseCount = 4;

// MPI counts are int-sized: packets larger than this are posted as a
// sequence of same-tag segments (MPI non-overtaking matching keeps the
// per-peer segment order). 全库唯一定义(mpi_exchange 分片贴出与
// mpi_session 分段广播共用)。
inline constexpr std::uint64_t kSegmentBytes = std::uint64_t{1} << 28;

// 未完成交换轮计数(供 MpiBlockExchange 记账;Loopback 无会话不参与):
// begin 开启、complete 成功/可清理失败或操作对象放弃(abandon)关闭,
// 严格成对。finalize 以“计数 == 0” 为前置守卫(两构建一致)。
void note_exchange_round_open();
void note_exchange_round_closed();

struct NbxSendSegment {
  int dst = 0;
  const void* data = nullptr;
  int bytes = 0;
};

// 统一的 Hoefler NBX 稀疏点对点交换引擎(mpi_session 与 mpi_exchange 共用):
// 所有发送以 MPI_Issend 贴出,全部匹配后才进 MPI_Ibarrier;循环内校验
// MPI_Get_count 返回非负字节数,并在异常/MPI 错路径立即走 on_fail(中止作业),
// 避免在途 MPI_Issend 尚未完成时栈展开造成 MPI UAF 或对端永久挂起。
template <typename OnRecv, typename OnFail>
void nbx_exchange_sparse(MPI_Comm comm, int tag, const std::vector<NbxSendSegment>& sends,
                         OnRecv&& on_recv, OnFail&& on_fail) {
  std::vector<MPI_Request> send_reqs;
  try {
    send_reqs.reserve(sends.size());
  } catch (const std::exception& e) {
    on_fail(e.what());
  }
  for (const auto& seg : sends) {
    MPI_Request req = MPI_REQUEST_NULL;
    if (MPI_Issend(const_cast<void*>(seg.data), seg.bytes, MPI_BYTE, seg.dst, tag, comm,
                   &req) != MPI_SUCCESS) {
      on_fail("MPI_Issend failed during NBX exchange");
    }
    send_reqs.push_back(req);
  }

  MPI_Request barrier_req = MPI_REQUEST_NULL;
  bool sends_done = false;
  bool barrier_done = false;
  unsigned idle_spins = 0;
  while (!(sends_done && barrier_done)) {
    bool progressed = false;
    for (;;) {
      int flag = 0;
      MPI_Message msg;
      MPI_Status status;
      if (MPI_Improbe(MPI_ANY_SOURCE, tag, comm, &flag, &msg, &status) != MPI_SUCCESS) {
        on_fail("MPI_Improbe failed during NBX exchange");
      }
      if (flag == 0) break;
      progressed = true;
      int bytes = 0;
      if (MPI_Get_count(&status, MPI_BYTE, &bytes) != MPI_SUCCESS || bytes < 0) {
        on_fail("MPI_Get_count returned negative or invalid byte count during NBX exchange");
      }
      const int src = status.MPI_SOURCE;
      try {
        on_recv(src, bytes, &msg);
      } catch (const std::exception& e) {
        on_fail(e.what());
      } catch (...) {
        on_fail("unknown exception during NBX receive");
      }
    }
    if (!sends_done) {
      int all_sent = send_reqs.empty() ? 1 : 0;
      if (all_sent == 0 &&
          MPI_Testall(static_cast<int>(send_reqs.size()), send_reqs.data(), &all_sent,
                      MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
        on_fail("MPI_Testall failed during NBX exchange");
      }
      if (all_sent != 0) {
        progressed = true;
        sends_done = true;
        if (MPI_Ibarrier(comm, &barrier_req) != MPI_SUCCESS) {
          on_fail("MPI_Ibarrier failed during NBX exchange");
        }
      }
    } else {
      int bflag = 0;
      if (MPI_Test(&barrier_req, &bflag, MPI_STATUS_IGNORE) != MPI_SUCCESS) {
        on_fail("MPI_Test failed during NBX barrier");
      }
      if (bflag != 0) {
        progressed = true;
        barrier_done = true;
      }
    }
    if (progressed) {
      idle_spins = 0;
    } else if (++idle_spins >= 64u) {
      std::this_thread::yield();
      idle_spins = 0;
    }
  }
}

}  // namespace detail
}  // namespace communication
}  // namespace compqsim
