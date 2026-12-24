// 阶段起始别名表按 rank 路由(窗口流水线另有 Trial 收尾):29B 路由记录送达
// owner 源与 alias 目标两方;owner 整包改由窗口首触随窗统一交换送达并缓存
// (StageAliasPlan),kAlias 元数据在目标 rank 本地合成,不再有阶段起始定向取包。
#include "runtime/window_driver_internal.hpp"

#include <string>
#include <utility>
#include <vector>

#include "core/errors.hpp"
#include "runtime/orbit_alias_exchange.hpp"
#include "state/orbit_alias_table.hpp"

namespace compqsim {
namespace window_detail {

// Stage 起始别名表:每 Native R>1 stage 把每条 (alias, owner, transform)
// 记录路由到持有 owner 与下一阶段执行者两方(其余 rank 既不发包也不读 owner)。
// 集体也为空表执行,全体 rank 同序进入稀疏交换。
std::vector<orbit_alias_table::Record> build_alias_table(
    CompressedState& state, const StageDistribution& current,
    const StageDistribution& next_distribution) {
  return route_orbit_alias_records(
      orbit_alias_table::records_of(state),
      [&current, &next_distribution](const orbit_alias_table::Record& r) {
        return std::vector<int>{current.holder(r.owner), next_distribution.holder(r.alias)};
      });
}

}  // namespace window_detail
}  // namespace compqsim
