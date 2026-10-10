// 执行会话(ADR 0008 §2):分布式执行的生命周期边界。公开头保持
// MPI-free —— 实现位于 compqsim_dist(COMPQSIM_WITH_MPI=ON),CPU 无 MPI
// 构建由 stub 提供(调用即抛错)。
//
// 契约:
//   - MPI 已被调用者初始化 → 借用模式:finalize 不调用 MPI_Finalize,
//     但仍关闭本库会话并清理本库资源;
//   - 否则 initialize 执行 MPI_Init_thread(MPI_THREAD_SERIALIZED) 并标记
//     拥有,finalize 仅在拥有模式调用 MPI_Finalize;
//   - 会话持有一块库专用通信域(MPI_Comm_dup(MPI_COMM_WORLD)):库内
//     全部通信(交换/归约/广播/中止)仅经它,与调用者的通信上下文隔离;
//     节点身份由共享内存通信域(SHARED)发现,不依赖主机名/IP 推算;
//   - 初始化失败分类:MPI 启动前与 MPI_Init_thread 自身失败普通抛出
//     (单例保持未初始化);线程级别不足各 rank 一致(集体 MPI_Finalize
//     后抛出,单例标记不可重启);通信域复制/节点拓扑失败可能单 rank
//     不对称 → 作业级 MPI_Abort,不做局部恢复;
//   - finalize 前置守卫:存在未完成交换轮时抛 std::invalid_argument,
//     会话保持活跃;关闭顺序 = 计数守卫 → 释放本库通信域 → 仅拥有
//     模式 MPI_Finalize(无额外 Barrier);
//   - 拥有模式 finalize 后再 initialize/使用 = 抛错(MPI 不支持 finalize
//     后重启);未初始化会话调用 simulate() 抛 std::invalid_argument;
//   - 不经 mpirun 直接运行 = singleton(np=1),单卡用法不变。
#pragma once

#include <cstdint>

namespace compqsim {

enum class ExecutionSessionMode : std::uint8_t {
  kNotInitialized = 0,
  kOwned,      // 本库初始化的 MPI(拥有 finalize 权)
  kBorrowed,    // 调用者已初始化的 MPI(借用,不 finalize)
  kFinalized,   // 拥有模式已 finalize(不可重启)
};

struct ExecutionSessionInfo {
  int rank = 0;
  int size = 1;
  int local_rank = 0;  // 节点内 local rank(SHARED 通信域;单进程为 0)
  int local_size = 1;
  int node_id = 0;     // 所在节点编号(按节点代表 rank 升序,0 起;单节点 0)
  int node_count = 1;  // 会话覆盖节点数(单节点 1;多节点 = SHARED 域个数)
  ExecutionSessionMode mode = ExecutionSessionMode::kNotInitialized;
};

// 初始化(或借用)执行会话;未 finalize 前重复调用幂等返回当前信息。
// argc/argv 引用透传给 MPI_Init_thread(借用模式下不修改)。
ExecutionSessionInfo initialize_execution_session(int& argc, char**& argv);

// 当前会话信息;未初始化/已 finalize 抛 std::invalid_argument。
ExecutionSessionInfo execution_session_info();

bool execution_session_active() noexcept;

// 关闭会话:清理本库资源;拥有模式额外调用 MPI_Finalize。未初始化时
// no-op。finalize 后再 initialize/使用 = 抛错。
void finalize_execution_session();

}  // namespace compqsim
