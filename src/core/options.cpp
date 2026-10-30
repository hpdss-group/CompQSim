#include "compqsim/options.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "core/layout.hpp"
#include "compression/block_format.hpp"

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
  if (codec != "raw" && !compression::is_lossy_codec(codec)) {
    throw_invalid("Options::codec must be raw, hipsz, pfpl, pfpl_raw, pfpl_xor or pcodec");
  }
  if (error_control != ErrorControl::kAbsolute && error_control != ErrorControl::kRms &&
      error_control != ErrorControl::kFidelity) throw_invalid("unknown error control");
  if (hipsz_layout != HipSZLayout::kInterleaved && hipsz_layout != HipSZLayout::kPlanar)
    throw_invalid("unknown hipSZ layout");
  if (codec != "raw" && error_control == ErrorControl::kAbsolute) {
    if (!(abs_error_bound > 0.0) || !std::isfinite(abs_error_bound))
      throw_invalid("Options::abs_error_bound must be > 0 and finite for ABS compression");
  } else if (abs_error_bound != 0.0) {
    throw_invalid("Options::abs_error_bound is only valid with lossy ABS compression");
  }
  if (!(rms_tolerance > 0.0) || !std::isfinite(rms_tolerance))
    throw_invalid("Options::rms_tolerance must be positive and finite");
  if (!(fidelity_target > 0.0 && fidelity_target <= 1.0))
    throw_invalid("Options::fidelity_target must be in (0,1]");
  if (fidelity_search != FidelitySearch::kBaseline &&
      fidelity_search != FidelitySearch::kGentle &&
      fidelity_search != FidelitySearch::kFinalSearch &&
      fidelity_search != FidelitySearch::kCombined)
    throw_invalid("unknown fidelity search");
  if (fidelity_search != FidelitySearch::kBaseline &&
      (error_control != ErrorControl::kFidelity || codec == "raw"))
    throw_invalid("fidelity search requires a lossy codec with fidelity control");
  if (fidelity_proposal != FidelityProposal::kPlaneRms &&
      fidelity_proposal != FidelityProposal::kAbsolute)
    throw_invalid("unknown fidelity proposal");
  if (fidelity_layout != FidelityLayout::kPlanar &&
      fidelity_layout != FidelityLayout::kInterleaved)
    throw_invalid("unknown fidelity layout");
  if (fidelity_layout == FidelityLayout::kInterleaved &&
      (error_control != ErrorControl::kFidelity || codec == "raw"))
    throw_invalid("interleaved fidelity layout requires a lossy codec with fidelity control");
  if (fidelity_predictor != FidelityPredictor::kBaseline &&
      fidelity_predictor != FidelityPredictor::kFeedback &&
      fidelity_predictor != FidelityPredictor::kCalibrated)
    throw_invalid("unknown fidelity predictor");
  if (fidelity_predictor != FidelityPredictor::kBaseline &&
      (error_control != ErrorControl::kFidelity || codec == "raw"))
    throw_invalid("fidelity prediction requires a lossy codec with fidelity control");
  if (fidelity_predictor == FidelityPredictor::kCalibrated &&
      fidelity_proposal != FidelityProposal::kAbsolute)
    throw_invalid("calibrated fidelity prediction requires absolute proposals");
  if (fidelity_proposal == FidelityProposal::kAbsolute) {
    if (error_control != ErrorControl::kFidelity || codec == "raw")
      throw_invalid("absolute fidelity proposals require a lossy codec with fidelity control");
    if (!(fidelity_abs_error_bound > 0.0) || !std::isfinite(fidelity_abs_error_bound))
      throw_invalid("absolute fidelity proposal bound must be positive and finite");
  } else if (fidelity_abs_error_bound != 0.0) {
    throw_invalid("fidelity_abs_error_bound requires absolute fidelity proposals");
  }
  if (pfpl_dither_preserve_zero && !pfpl_dither)
    throw_invalid("zero-preserving dither requires dither to be enabled");
  if (!std::isfinite(pfpl_dither_zero_threshold) ||
      (pfpl_dither_zero_threshold != -1.0 &&
       (pfpl_dither_zero_threshold < 0.0 || pfpl_dither_zero_threshold > 1.0)))
    throw_invalid("dither zero threshold must be -1 (off) or within [0,1]");
  if (pfpl_dither_zero_threshold >= 0.0 && (!pfpl_dither || pfpl_dither_preserve_zero))
    throw_invalid("dither zero threshold requires ordinary subtractive dither");
  if (pfpl_dither && (codec != "pfpl_raw" || error_control != ErrorControl::kFidelity ||
                      fidelity_layout != FidelityLayout::kInterleaved))
    throw_invalid("subtractive dither requires PFPLraw with interleaved fidelity control");
  if (device_memory_budget_mb > kMaxBudgetMb || host_memory_budget_mb > kMaxBudgetMb ||
      window_host_budget_mb > kMaxBudgetMb) {
    throw_invalid("Options memory budget too large to represent in bytes");
  }
}

}  // namespace compqsim
