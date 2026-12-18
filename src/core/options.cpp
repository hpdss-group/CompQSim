#include "compqsim/options.hpp"
#include "core/errors.hpp"

#include <limits>
#include <string>

#include "core/layout.hpp"

namespace compqsim {
namespace {

// MiB → 字节的换算不得溢出 size_t。
constexpr std::size_t kMaxBudgetMb = std::numeric_limits<std::size_t>::max() >> 20;

}  // namespace

void Options::validate() const {
  if (device_id < -1) {
    throw_invalid("Options::device_id must be -1 (auto) or >= 0, got " +
                  std::to_string(device_id));
  }
  if (aggregate_blocks == 0 || aggregate_blocks > 0xFFFF) {
    throw_invalid("Options::aggregate_blocks must be in [1, 65535], got " +
                  std::to_string(aggregate_blocks));
  }
  if (aggregate_bytes < 64 || aggregate_bytes > 0xFFFFFFFFull) {
    throw_invalid("Options::aggregate_bytes must be in [64, 4294967295] "
                  "(message header + envelope to u32 wire payload length), got " +
                  std::to_string(aggregate_bytes));
  }
  if (block_qubits != 0 && block_qubits > kMaxQubits) {
    throw_invalid("Options::block_qubits must be 0 (default) or in [1, 63], got " +
                  std::to_string(block_qubits));
  }
  if (group_qubits != 0 && group_qubits > kMaxQubits) {
    throw_invalid("Options::group_qubits must be 0 (default) or in [1, 63], got " +
                  std::to_string(group_qubits));
  }
  if (block_qubits != 0 && group_qubits != 0 && block_qubits > group_qubits) {
    throw_invalid("Options::block_qubits must be <= group_qubits (got block=" +
                  std::to_string(block_qubits) + ", group=" + std::to_string(group_qubits) + ")");
  }
  if (codec != "native" && codec != "raw") {
    throw_invalid("Options::codec must be native (raw is internal exact storage)");
  }
  if (!(fidelity_error_budget >= 0.0 && fidelity_error_budget < 1.0))
    throw_invalid("Options::fidelity_error_budget must be finite and in [0,1)");
  if (fidelity_error_budget > 0.0 && !(fidelity_target() < 1.0))
    throw_invalid("Options::fidelity_error_budget positive value must give a "
                  "representable fidelity target below 1");
  if (fidelity_strategy != FidelityStrategy::kTriangle &&
      fidelity_strategy != FidelityStrategy::kRss)
    throw_invalid("unknown fidelity strategy");
  if (fidelity_layout != FidelityLayout::kPlanar &&
      fidelity_layout != FidelityLayout::kInterleaved)
    throw_invalid("unknown fidelity layout");
  if (device_memory_budget_mb > kMaxBudgetMb || host_memory_budget_mb > kMaxBudgetMb ||
      window_host_budget_mb > kMaxBudgetMb) {
    throw_invalid("Options memory budget too large to represent in bytes");
  }
}

}  // namespace compqsim
