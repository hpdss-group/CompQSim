// Orbit-alias 记录的全局收集(运行时侧):长度前缀 gather 到 root 后
// broadcast,每 rank 得到按 rank 序拼接的全量记录。经通信层执行,
// state 层只负责枚举与序列化,不依赖 MPI 会话头。
#pragma once

#include <vector>

#include "state/orbit_alias_table.hpp"

namespace compqsim {

// 收集全体 rank 的本地记录并广播回全体(集体调用,SPMD 程序序保证)。
std::vector<orbit_alias_table::Record> gather_orbit_alias_records(
    const std::vector<orbit_alias_table::Record>& local);

}  // namespace compqsim
