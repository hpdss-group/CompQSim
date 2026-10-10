// 集体通信探针拦截库(ADR 0009 验收:验证正式构建未引入诊断通信)。
// 标准 MPI profiling 接口:拦截 MPI_Allreduce / MPI_Alltoall / MPI_Alltoallv /
// MPI_Allgather / MPI_Bcast,直转对应 PMPI_*(无 dlsym)。驱动程序经链接序
//(拦截库先于 libmpi)使符号解析到此处;探针驱动通过下面的 C 接口划定
// 计数区间:
//   compqsim_probe_begin(name) .. compqsim_probe_end()
// 区间外的集体调用(Init/Finalize、测试自身通信)不计数。计数状态为
// 单线程假设(MPMD 测试均为单线程 MPI);进程内全局,不经通信。
//
// 断言口径说明:探针验证的是固定场景中的通信契约,不代表证明所有程序
// 路径。期望值由场景定义 + 计划推导 + 调用清单独立得出(见 probe_driver)。
#include <mpi.h>

extern "C" {

enum { kProbeAllreduce = 0, kProbeAlltoall = 1, kProbeAlltoallv = 2,
       kProbeAllgather = 3, kProbeBcast = 4 };
constexpr int kProbeKinds = 5;

unsigned long long g_probe_current[kProbeKinds];
unsigned long long g_probe_last[kProbeKinds];
bool g_probe_in_region = false;

// 开始一个计数区间(不允许嵌套;重复 begin 视为使用错误,保持原计数)。
void compqsim_probe_begin(const char* /*name*/) {
  if (g_probe_in_region) {
    return;
  }
  for (int i = 0; i < kProbeKinds; ++i) {
    g_probe_current[i] = 0;
  }
  g_probe_in_region = true;
}

// 结束当前区间;快照可经 compqsim_probe_count 查询。
void compqsim_probe_end() {
  if (!g_probe_in_region) {
    return;
  }
  for (int i = 0; i < kProbeKinds; ++i) {
    g_probe_last[i] = g_probe_current[i];
  }
  g_probe_in_region = false;
}

// 查询最近结束区间的计数(kind 见上方枚举)。
unsigned long long compqsim_probe_count(int kind) {
  if (kind < 0 || kind >= kProbeKinds) {
    return ~0ULL;
  }
  return g_probe_last[kind];
}

}  // extern "C"

// 原型与 /opt/mpi 的 mpi.h(MPI-3.1,const void* 形参)逐字一致。
int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype datatype,
                  MPI_Op op, MPI_Comm comm) {
  if (g_probe_in_region) ++g_probe_current[kProbeAllreduce];
  return PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
}

int MPI_Alltoall(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf,
                 int recvcount, MPI_Datatype recvtype, MPI_Comm comm) {
  if (g_probe_in_region) ++g_probe_current[kProbeAlltoall];
  return PMPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
}

int MPI_Alltoallv(const void* sendbuf, const int sendcounts[], const int sdispls[],
                  MPI_Datatype sendtype, void* recvbuf, const int recvcounts[],
                  const int rdispls[], MPI_Datatype recvtype, MPI_Comm comm) {
  if (g_probe_in_region) ++g_probe_current[kProbeAlltoallv];
  return PMPI_Alltoallv(sendbuf, sendcounts, sdispls, sendtype, recvbuf, recvcounts,
                        rdispls, recvtype, comm);
}

int MPI_Allgather(const void* sendbuf, int sendcount, MPI_Datatype sendtype, void* recvbuf,
                  int recvcount, MPI_Datatype recvtype, MPI_Comm comm) {
  if (g_probe_in_region) ++g_probe_current[kProbeAllgather];
  return PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm);
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm) {
  if (g_probe_in_region) ++g_probe_current[kProbeBcast];
  return PMPI_Bcast(buffer, count, datatype, root, comm);
}
