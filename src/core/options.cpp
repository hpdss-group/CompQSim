#include "compqsim/options.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "core/layout.hpp"

namespace compqsim {
namespace {

[[noreturn]] void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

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
  if (aggregate_bytes < 64) {
    throw_invalid("Options::aggregate_bytes must be >= 64 (message header + envelope), "
                  "got " +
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
  if (codec != "raw" && codec != "hipszp") {
    throw_invalid("Options::codec must be \"raw\" or \"hipszp\", got \"" + codec + "\"");
  }
  const bool abs_mode = abs_error_bound != 0.0;
  const bool rel_mode = rel_error_bound != 0.0;
  if (codec == "hipszp") {
    // 误差界二选一:恰一个 > 0(显式同时给两个或都不给均非法)。
    if (abs_mode == rel_mode) {
      throw_invalid("Options: codec \"hipszp\" requires exactly one of "
                    "abs_error_bound / rel_error_bound > 0");
    }
    if (abs_mode) {
      if (!(abs_error_bound > 0.0) || !std::isfinite(abs_error_bound)) {
        throw_invalid("Options::abs_error_bound must be > 0 and finite when codec is "
                      "\"hipszp\"");
      }
    } else {
      // 下限 = 量化守护的可满足域(rel 过小 → 量化值溢出 INT_MAX,
      // 每块都会回退 Raw);上限保持相对界语义(rel ≥ 1 无意义)。
      if (!std::isfinite(rel_error_bound) || rel_error_bound < 1e-9 ||
          rel_error_bound > 1.0) {
        throw_invalid("Options::rel_error_bound must be finite in [1e-9, 1] when "
                      "codec is \"hipszp\"");
      }
    }
  } else if (abs_mode || rel_mode) {
    throw_invalid("Options: abs_error_bound / rel_error_bound are only valid with "
                  "codec \"hipszp\"");
  }
  if (device_memory_budget_mb > kMaxBudgetMb || host_memory_budget_mb > kMaxBudgetMb ||
      window_host_budget_mb > kMaxBudgetMb) {
    throw_invalid("Options memory budget too large to represent in bytes");
  }
}

}  // namespace compqsim
