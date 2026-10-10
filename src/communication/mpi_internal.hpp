// 内部 MPI 类型访问(仅供 src/communication 的 .cpp 包含;<mpi.h> 不得
// 经由本文件进入任何头文件被其他目录引用 —— check_deps 守卫口径)。
// 公共头与 MPI-free 内部头需要会话信息时,一律走 include/compqsim/
// execution_session.hpp 的 MPI-free 结构。
#pragma once

#include <mpi.h>

namespace compqsim {
namespace communication {
namespace detail {

// 会话专用通信域(MPI_Comm_dup(MPI_COMM_WORLD)),库内唯一通信入口。
// 要求活跃会话,否则抛 std::invalid_argument。
MPI_Comm session_comm();

}  // namespace detail
}  // namespace communication
}  // namespace compqsim
