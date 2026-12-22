// MPI 会话与集合通信薄封装(内部头;仅 src/communication/ 与 tests/mpi/
// 可包含 <mpi.h> —— check_deps 守卫)。实现公共头
// include/compqsim/execution_session.hpp 的契约。
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/device_bulk_transport.hpp"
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

// 集体错误票(MIN 错误 rank + 根因字符串广播):任一 rank 非空时先调用
// on_error(如有),再由首错 rank 广播错误文本并全体抛 UniformConfigError。
void vote_error_or_throw(const std::string& local_error,
                         const std::function<void()>& on_error = {});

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

// finalize 存储集合守卫查询(步骤 4d:会话层不直引 memory 头文件):
// 由 runtime 侧适配器(MemoryPayloadPort TU)固定实现 sets_empty 查询。
// 交换轮计数声明已移至 mpi_internal.hpp。
bool memory_sets_empty();

// finalize 活跃读租约守卫(runtime 适配器实现,同 memory_sets_empty 口径)。
std::uint64_t memory_active_read_leases();

// ---- 会话 transport 所有权(计划 C9)----
// ExecutionSession 唯一持有 DeviceBulkTransport;runtime(transport_setup)
// 创建并注入,finalize 在守卫后 reset()。重建键由 setup 管理并经 install 传入。
struct BulkTransportKey {
  bool installed = false;
  int world_size = 0;
  int device_id = -1;
  std::uint64_t physical_hash = 0;
};

BulkTransportKey session_bulk_transport_key();
bulk::DeviceBulkTransport* session_bulk_transport();  // 未安装返回 nullptr
std::uint64_t session_bulk_tile_bytes();
// 安装(占用计数须为 0;旧实例由先行 reset 负责——setup 串行保证)。
// on_reset:transport 析构**后**执行的外部账本清零回调(绑定 device_id)。
void install_session_bulk_transport(std::unique_ptr<bulk::DeviceBulkTransport> transport,
                                    BulkTransportKey key, std::uint64_t tile_bytes,
                                    std::function<void()> on_reset);
// 销毁并清空:先代次递增 → 先释放 transport(GPU/pinned)→ 再执行 on_reset 清账本。
void reset_session_bulk_transport();
// 集体代次:每次集体安装/销毁递增(全体一致);结果对象记录绑定代次,
// 查询入口据此判定是否需要集体重建(本地判定不分叉,审阅 P0-1)。
std::uint64_t session_bulk_generation();
bool bulk_transport_in_use();  // 当前 transport 是否被独占租约持有

}  // namespace detail

}  // namespace communication
}  // namespace compqsim
