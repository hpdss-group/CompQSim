// 执行会话(ADR 0008 §2):分布式执行的生命周期边界。公开头保持
// MPI-free —— 实现位于 compqsim_dist(COMPQSIM_WITH_MPI=ON),CPU 无 MPI
// 构建由 stub 提供(调用即抛错)。
//
// 契约:
//   - MPI 已被调用者初始化 → 借用模式:finalize 不调用 MPI_Finalize,
//     但仍关闭本库会话并清理本库资源;
//   - 否则 initialize 执行 MPI_Init_thread(MPI_THREAD_SERIALIZED) 并标记
//     拥有,finalize 仅在拥有模式调用 MPI_Finalize;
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
  ExecutionSessionMode mode = ExecutionSessionMode::kNotInitialized;
  // 会话内结果身份代号(ADR 0008 §9):每次集体 simulate 集体递增,
  // 存入 SimulationResult,查询 digest 以此区分不同次模拟。
  std::uint64_t next_run_id = 1;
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
