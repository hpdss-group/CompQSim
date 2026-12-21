// 集体通信探针拦截库(验证正式构建未引入诊断通信)。
// 标准 MPI profiling 接口:拦截 MPI_Allreduce / MPI_Alltoall / MPI_Alltoallv /
// MPI_Allgather / MPI_Bcast / MPI_Ibarrier(NBX 描述协商的终止屏障),直转
// 对应 PMPI_*(无 dlsym)。RCCL 迁移后另拦截点对点原语
// (Send/Recv/Isend/Irecv/Mrecv/Sendrecv)累计方向字节与最大单消息字节,
// 证明探针区间内 MPI 点对点仅承载目录/控制帧(块载荷走 RCCL)。
// 驱动程序经链接序(拦截库先于 libmpi)使符号解析到此处;探针驱动通过下面的 C 接口划定
// 计数区间:
//   compqsim_probe_begin(name) .. compqsim_probe_end()
// 区间外的集体调用(Init/Finalize、测试自身通信)不计数。计数状态为
// 单线程假设(MPMD 测试均为单线程 MPI);进程内全局,不经通信。
//
// 除逐类计数外同时记录区间内的全序签名(算子/数据类型字节/计数/root,
// Alltoallv 另记录逐 peer 收发计数),供驱动做跨 rank 等值与配对核对;
// 签名比较在记录层进行,不改变任何真实集体调用。
//
// 断言口径说明:探针验证的是固定场景中的通信契约,不代表证明所有程序
// 路径。期望值由场景定义 + 计划推导 + 调用清单独立得出(见 probe_driver)。
#include <mpi.h>

#include <cstdint>
#include <vector>

namespace {

enum ProbeKind { kAllreduce = 0, kAlltoall = 1, kAlltoallv = 2, kAllgather = 3, kBcast = 4,
                 kIbarrier = 5 };

struct ProbeEntry {
  int kind = 0;
  int op_code = 0;       // Allreduce:预定义算子码(MIN/MAX/SUM/LAND…),其余 0
  int datatype_size = 0; // 元素字节数(PMPI_Type_size,跨 rank 可比)
  int count = 0;         // Allreduce/Alltoall/Allgather/Bcast 的 count
  int root = -1;         // Bcast 的 root,其余 -1
  std::vector<int> sendcounts;  // 仅 Alltoallv:逐 peer 发送计数
  std::vector<int> recvcounts;  // 仅 Alltoallv:逐 peer 接收计数
};

int op_code_of(MPI_Op op) {
  if (op == MPI_MIN) return 1;
  if (op == MPI_MAX) return 2;
  if (op == MPI_SUM) return 3;
  if (op == MPI_LAND) return 4;
  if (op == MPI_LOR) return 5;
  if (op == MPI_MINLOC) return 6;
  if (op == MPI_MAXLOC) return 7;
  return 99;
}

int datatype_size_of(MPI_Datatype datatype) {
  int size = 0;
  PMPI_Type_size(datatype, &size);
  return size;
}

std::vector<ProbeEntry> g_probe_entries;
std::vector<ProbeEntry> g_probe_last_entries;

}  // namespace

extern "C" {

enum { kProbeAllreduce = 0, kProbeAlltoall = 1, kProbeAlltoallv = 2,
       kProbeAllgather = 3, kProbeBcast = 4, kProbeIbarrier = 5 };
constexpr int kProbeKinds = 6;

unsigned long long g_probe_current[kProbeKinds];
unsigned long long g_probe_last[kProbeKinds];
bool g_probe_in_region = false;
// 点对点累计(方向字节 + 最大单消息 + 消息数);与集体签名分离计数。
unsigned long long g_probe_p2p_sent = 0;
unsigned long long g_probe_p2p_recv = 0;
unsigned long long g_probe_p2p_max = 0;
unsigned long long g_probe_p2p_msgs = 0;
unsigned long long g_probe_p2p_sent_last = 0;
unsigned long long g_probe_p2p_recv_last = 0;
unsigned long long g_probe_p2p_max_last = 0;
unsigned long long g_probe_p2p_msgs_last = 0;

// 开始一个计数区间(不允许嵌套;重复 begin 视为使用错误,保持原计数)。
void compqsim_probe_begin(const char* /*name*/) {
  if (g_probe_in_region) {
    return;
  }
  for (int i = 0; i < kProbeKinds; ++i) {
    g_probe_current[i] = 0;
  }
  g_probe_p2p_sent = 0;
  g_probe_p2p_recv = 0;
  g_probe_p2p_max = 0;
  g_probe_p2p_msgs = 0;
  g_probe_entries.clear();
  g_probe_in_region = true;
}

// 结束当前区间;快照可经 compqsim_probe_count / compqsim_probe_entry 查询。
void compqsim_probe_end() {
  if (!g_probe_in_region) {
    return;
  }
  for (int i = 0; i < kProbeKinds; ++i) {
    g_probe_last[i] = g_probe_current[i];
  }
  g_probe_p2p_sent_last = g_probe_p2p_sent;
  g_probe_p2p_recv_last = g_probe_p2p_recv;
  g_probe_p2p_max_last = g_probe_p2p_max;
  g_probe_p2p_msgs_last = g_probe_p2p_msgs;
  g_probe_last_entries = g_probe_entries;
  g_probe_in_region = false;
}

// 最近结束区间的点对点累计(dir: 0=发送字节, 1=接收字节)。
unsigned long long compqsim_probe_p2p_bytes(int dir) {
  return dir == 0 ? g_probe_p2p_sent_last : g_probe_p2p_recv_last;
}
unsigned long long compqsim_probe_p2p_max_bytes() { return g_probe_p2p_max_last; }
unsigned long long compqsim_probe_p2p_messages() { return g_probe_p2p_msgs_last; }

// 查询最近结束区间的计数(kind 见上方枚举)。
unsigned long long compqsim_probe_count(int kind) {
  if (kind < 0 || kind >= kProbeKinds) {
    return ~0ULL;
  }
  return g_probe_last[kind];
}

// 最近结束区间的全序签名条目数。
int compqsim_probe_sequence_length() {
  return static_cast<int>(g_probe_last_entries.size());
}

// 读取第 i 条签名条目(kind/op_code/datatype_size/count/root);成功返回 1。
int compqsim_probe_entry(int i, int* kind, int* op_code, int* datatype_size,
                         int* count, int* root) {
  if (i < 0 || i >= static_cast<int>(g_probe_last_entries.size())) return 0;
  const ProbeEntry& e = g_probe_last_entries[static_cast<std::size_t>(i)];
  *kind = e.kind;
  *op_code = e.op_code;
  *datatype_size = e.datatype_size;
  *count = e.count;
  *root = e.root;
  return 1;
}

// 读取 Alltoallv 条目 i 的某 peer 收发计数;非 Alltoallv 或越界返回 0。
int compqsim_probe_alltoallv_peer(int i, int peer, int* send_count, int* recv_count) {
  if (i < 0 || i >= static_cast<int>(g_probe_last_entries.size())) return 0;
  const ProbeEntry& e = g_probe_last_entries[static_cast<std::size_t>(i)];
  if (e.kind != kAlltoallv || peer < 0 ||
      peer >= static_cast<int>(e.sendcounts.size())) {
    return 0;
  }
  *send_count = e.sendcounts[static_cast<std::size_t>(peer)];
  *recv_count = e.recvcounts[static_cast<std::size_t>(peer)];
  return 1;
}

}  // extern "C"

// 原型与 /opt/mpi 的 mpi.h(MPI-3.1,const void* 形参)逐字一致。
int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype datatype,
                  MPI_Op op, MPI_Comm comm) {
  if (g_probe_in_region) {
    ++g_probe_current[kProbeAllreduce];
    ProbeEntry e;
    e.kind = kAllreduce;
    e.op_code = op_code_of(op);
    e.datatype_size = datatype_size_of(datatype);
    e.count = count;
    g_probe_entries.push_back(std::move(e));
  }
  return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

int MPI_Alltoall(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf,
                 int recvcount, MPI_Datatype recvtype, MPI_Comm comm) {
  if (g_probe_in_region) {
    ++g_probe_current[kProbeAlltoall];
    ProbeEntry e;
    e.kind = kAlltoall;
    e.datatype_size = datatype_size_of(sendtype);
    e.count = sendcount;
    g_probe_entries.push_back(std::move(e));
  }
  return PMPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
}

int MPI_Alltoallv(const void* sendbuf, const int sendcounts[], const int sdispls[],
                  MPI_Datatype sendtype, void* recvbuf, const int recvcounts[],
                  const int rdispls[], MPI_Datatype recvtype, MPI_Comm comm) {
  if (g_probe_in_region) {
    ++g_probe_current[kProbeAlltoallv];
    ProbeEntry e;
    e.kind = kAlltoallv;
    e.datatype_size = datatype_size_of(sendtype);
    int comm_size = 0;
    PMPI_Comm_size(comm, &comm_size);
    e.sendcounts.assign(sendcounts, sendcounts + comm_size);
    e.recvcounts.assign(recvcounts, recvcounts + comm_size);
    g_probe_entries.push_back(std::move(e));
  }
  return PMPI_Alltoallv(sendbuf, sendcounts, sdispls, sendtype, recvbuf, recvcounts,
                        rdispls, recvtype, comm);
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf,
                  int recvcount, MPI_Datatype recvtype, MPI_Comm comm) {
  if (g_probe_in_region) {
    ++g_probe_current[kProbeAllgather];
    ProbeEntry e;
    e.kind = kAllgather;
    e.datatype_size = datatype_size_of(sendtype);
    e.count = sendcount;
    g_probe_entries.push_back(std::move(e));
  }
  return PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
}

int MPI_Ibarrier(MPI_Comm comm, MPI_Request* request) {
  if (g_probe_in_region) {
    ++g_probe_current[kProbeIbarrier];
    ProbeEntry e;
    e.kind = kIbarrier;
    g_probe_entries.push_back(std::move(e));
  }
  return PMPI_Ibarrier(comm, request);
}

namespace {

void note_p2p(bool sent, unsigned long long bytes) {
  if (!g_probe_in_region) return;
  if (sent) {
    g_probe_p2p_sent += bytes;
  } else {
    g_probe_p2p_recv += bytes;
  }
  if (bytes > g_probe_p2p_max) g_probe_p2p_max = bytes;
  ++g_probe_p2p_msgs;
}

unsigned long long p2p_bytes_of(int count, MPI_Datatype datatype) {
  int size = 0;
  PMPI_Type_size(datatype, &size);
  return static_cast<unsigned long long>(count) * static_cast<unsigned long long>(size);
}

}  // namespace

int MPI_Send(const void* buffer, int count, MPI_Datatype datatype, int dest, int tag,
             MPI_Comm comm) {
  note_p2p(true, p2p_bytes_of(count, datatype));
  return PMPI_Send(buffer, count, datatype, dest, tag, comm);
}

int MPI_Recv(void* buffer, int count, MPI_Datatype datatype, int source, int tag,
             MPI_Comm comm, MPI_Status* status) {
  const int rc = PMPI_Recv(buffer, count, datatype, source, tag, comm, status);
  note_p2p(false, p2p_bytes_of(count, datatype));
  return rc;
}

int MPI_Isend(const void* buffer, int count, MPI_Datatype datatype, int dest, int tag,
              MPI_Comm comm, MPI_Request* request) {
  note_p2p(true, p2p_bytes_of(count, datatype));
  return PMPI_Isend(buffer, count, datatype, dest, tag, comm, request);
}

int MPI_Issend(const void* buffer, int count, MPI_Datatype datatype, int dest, int tag,
               MPI_Comm comm, MPI_Request* request) {
  note_p2p(true, p2p_bytes_of(count, datatype));
  return PMPI_Issend(buffer, count, datatype, dest, tag, comm, request);
}

int MPI_Irsend(const void* buffer, int count, MPI_Datatype datatype, int dest, int tag,
               MPI_Comm comm, MPI_Request* request) {
  note_p2p(true, p2p_bytes_of(count, datatype));
  return PMPI_Irsend(buffer, count, datatype, dest, tag, comm, request);
}

int MPI_Irecv(void* buffer, int count, MPI_Datatype datatype, int source, int tag,
              MPI_Comm comm, MPI_Request* request) {
  note_p2p(false, p2p_bytes_of(count, datatype));
  return PMPI_Irecv(buffer, count, datatype, source, tag, comm, request);
}

int MPI_Mrecv(void* buffer, int count, MPI_Datatype datatype, MPI_Message* message,
              MPI_Status* status) {
  const int rc = PMPI_Mrecv(buffer, count, datatype, message, status);
  if (rc == MPI_SUCCESS) {
    // 调用方(NBX)按 Improbe 计数精确分配缓冲,count 即消息字节数;
    // 不在拦截层再调 PMPI_Get_count(状态布局敏感)。
    note_p2p(false, p2p_bytes_of(count, datatype));
  }
  return rc;
}

int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype, int dest,
                 int sendtag, void* recvbuf, int recvcount, MPI_Datatype recvtype,
                 int source, int recvtag, MPI_Comm comm, MPI_Status* status) {
  note_p2p(true, p2p_bytes_of(sendcount, sendtype));
  note_p2p(false, p2p_bytes_of(recvcount, recvtype));
  return PMPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag, recvbuf, recvcount,
                       recvtype, source, recvtag, comm, status);
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm) {
  if (g_probe_in_region) {
    ++g_probe_current[kProbeBcast];
    ProbeEntry e;
    e.kind = kBcast;
    e.datatype_size = datatype_size_of(datatype);
    e.count = count;
    e.root = root;
    g_probe_entries.push_back(std::move(e));
  }
  return PMPI_Bcast(buffer, count, datatype, root, comm);
}
