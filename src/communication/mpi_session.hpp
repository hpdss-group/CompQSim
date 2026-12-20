// MPI 会话与集合通信薄封装(内部头;仅 src/communication/ 与 tests/mpi/
// 可包含 <mpi.h> —— check_deps 守卫)。实现公共头
// include/compqsim/execution_session.hpp 的契约。
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/schedule_math.hpp"
#include "core/types.hpp"

namespace compqsim {
namespace communication {

// ---- 集合通信薄封装(全部作用于会话通信域;未初始化会话抛错)----

std::uint64_t allreduce_min_u64(std::uint64_t value);
std::uint64_t allreduce_max_u64(std::uint64_t value);
bool allreduce_and(bool value);
double allreduce_sum_f64(double value);

// 打包归约:同类型同操作的多个字段一次 Allreduce,
// 长度必须全体一致;n 超过 MPI 计数限制时抛错。
void allreduce_sum_u64_span(std::uint64_t* values, std::size_t n);
void allreduce_max_u64_span(std::uint64_t* values, std::size_t n);
void allreduce_max_f64_span(double* values, std::size_t n);
void allreduce_sum_f64_span(double* values, std::size_t n);

// 节点内(SHARED 通信域)交换 u64:设备物理唯一性检查用。
std::vector<std::uint64_t> local_allgather_u64(std::uint64_t value);

// root 侧广播字节缓冲(先广播长度,再广播内容);非 root 侧 buf 被覆盖。
void broadcast_bytes(std::vector<std::byte>& buffer, int root);

// root 侧广播振幅数组(先长度后字节,位精确、不经算术;查询取块用)。
// 非 root 侧 amps 被覆盖为 root 内容。
void broadcast_amplitudes(std::vector<StateAmplitude>& amps, int root);

// root 侧收集:各 rank 的 counts/字节按 rank 升序拼接返回(root);
// 非 root 返回空。counts 为每 rank 待发字节(内部经 Allgather+Gatherv)。
std::vector<std::byte> gather_bytes_root(const std::vector<std::byte>& sendbuf);

// 稀疏点对点字节交换(Hoefler NBX 非阻塞协商屏障,集体调用,SPMD 程序序保证):
// outgoing 仅包含待发送的目标 rank 与字节载荷;若包含本 rank,则直接本地转交而不走 MPI 网络。
// 返回按发送方 rank 升序排列的 (sender_rank, bytes) 对(同一发送方合并至多一项)。
std::vector<std::pair<int, std::vector<std::byte>>> exchange_bytes_sparse(
    const std::vector<std::pair<int, std::vector<std::byte>>>& outgoing);

void session_barrier();

// 不可恢复错误:诊断输出后 MPI_Abort(不返回)。
[[noreturn]] void session_abort(int code);

// 供驱动/查询使用的 run_id 分配(全体一致;会话内单调递增)。
std::uint64_t allocate_run_id();

// Returns the session ClusterTopology (node-grouped canonical slots), or nullptr when inactive.
std::shared_ptr<const ClusterTopology> session_topology();

namespace detail {

// MPI 计数表示范围检查(纯函数,无需活跃会话):超过 INT_MAX 抛
// std::runtime_error。调用方须保证各 rank 以同一已广播长度调用,
// 使拒绝在全体同结论(参数拒绝而非单 rank 故障)。
int checked_mpi_count(std::uint64_t bytes, const char* what);

// finalize 存储集合守卫钩子(步骤 4d:会话层不再直引 memory):
// 由 runtime 侧适配器(MemoryPayloadPort)登记 sets_empty 实现;
// 未登记时视为集合为空(独立会话/无适配器路径)。交换轮计数声明
// 已移至 mpi_internal.hpp。
void install_memory_sets_empty_hook(bool (*hook)());
bool memory_sets_empty();

}  // namespace detail

}  // namespace communication
}  // namespace compqsim
