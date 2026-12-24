// Orbit-alias 记录的按目标路由(运行时侧):本 rank 的记录按目标函数
// 路由到相关 rank,无关 rank 不接收也不存储。经通信层执行,state 层
// 只负责枚举与序列化,不依赖 MPI 会话头。
#pragma once

#include <functional>
#include <vector>

#include "state/orbit_alias_table.hpp"

namespace compqsim {

// 按目标路由函数将本 rank 的 orbit-alias 记录通过稀疏 NBX 点对点路由到相关 rank。
// targets_fn(record) 返回需要该记录的目标 rank 列表(可含本 rank 与重复项,内部去重)。
// 当 MPI 会话活跃且 rank 数 > 1 时通过 exchange_bytes_sparse 传输;否则直接本地过滤返回。
std::vector<orbit_alias_table::Record> route_orbit_alias_records(
    const std::vector<orbit_alias_table::Record>& local,
    const std::function<std::vector<int>(const orbit_alias_table::Record&)>& targets_fn);

}  // namespace compqsim
