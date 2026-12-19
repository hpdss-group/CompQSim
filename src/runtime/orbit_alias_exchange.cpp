#include "runtime/orbit_alias_exchange.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

#include "communication/mpi_session.hpp"
#include "compqsim/execution_session.hpp"

namespace compqsim {

std::vector<orbit_alias_table::Record> route_orbit_alias_records(
    const std::vector<orbit_alias_table::Record>& local,
    const std::function<std::vector<int>(const orbit_alias_table::Record&)>& targets_fn) {
  std::map<int, std::vector<orbit_alias_table::Record>> per_target;
  for (const auto& rec : local) {
    std::vector<int> targets = targets_fn(rec);
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    for (const int dst : targets) {
      per_target[dst].push_back(rec);
    }
  }

  if (!execution_session_active() || execution_session_info().size <= 1) {
    const auto own = per_target.find(0);
    if (own == per_target.end()) return {};
    return std::move(own->second);
  }

  std::vector<std::pair<int, std::vector<std::byte>>> outgoing;
  outgoing.reserve(per_target.size());
  for (auto& [dst, recs] : per_target) {
    outgoing.emplace_back(dst, orbit_alias_table::serialize(recs));
  }
  const auto incoming = communication::exchange_bytes_sparse(outgoing);
  std::vector<orbit_alias_table::Record> result;
  std::size_t est = 0;
  for (const auto& [src, bytes] : incoming) {
    static_cast<void>(src);
    est += bytes.size() / 29;
  }
  result.reserve(est);
  for (const auto& [src, bytes] : incoming) {
    static_cast<void>(src);
    auto recs = orbit_alias_table::parse(bytes.data(), bytes.size());
    result.insert(result.end(), std::make_move_iterator(recs.begin()),
                  std::make_move_iterator(recs.end()));
  }
  return result;
}

}  // namespace compqsim
