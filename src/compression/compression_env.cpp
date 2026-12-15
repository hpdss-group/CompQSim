#include "compression/compression_env.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/fnv1a.hpp"

namespace compqsim::compression {
namespace {

using detail::Fnv1a;

const char* const kRetired[] = {
    "COMPQSIM_UNIFIED_CERTIFIED_COMMIT", "COMPQSIM_UNIFIED_CERTIFIED_RETIRE",
    "COMPQSIM_UNIFIED_GUARDED", "COMPQSIM_UNIFIED_AFFINE",
    "COMPQSIM_UNIFIED_WINDOW_BUDGET", "COMPQSIM_COMPARE_TRIANGLE",
    "COMPQSIM_PROOF_STAGE_GAIN", "COMPQSIM_PROOF_REAL_DITHER",
    "COMPQSIM_PROOF_REAL_DITHER_RECODE", "COMPQSIM_PROOF_REAL_DITHER_FAST_RATE",
    "COMPQSIM_PROOF_REAL_DITHER_FUSE_RELOAD", "COMPQSIM_PROOF_SHARED_QUANT",
    "COMPQSIM_ORBIT_ALIAS", "COMPQSIM_ORBIT_GROUP_ORDER", "COMPQSIM_UNIFIED_ORBIT_RESERVE",
    "COMPQSIM_DITHER_GRID", "COMPQSIM_DITHER_MOMENT_NOMINATION",
    "COMPQSIM_REAL_WIRE", "COMPQSIM_INDEX_TEMPLATE", "COMPQSIM_TEMPLATE_SCREEN",
    "COMPQSIM_PFPL_TEMPLATE_BUDGET_SCREEN", "COMPQSIM_PFPL_RICE",
    "COMPQSIM_PFPL_PREDICT", "COMPQSIM_PFPL_ABS_RATE_MASS",
    "COMPQSIM_TEMPLATE_HINTS"};

const char* const kFlags[] = {
    "COMPQSIM_PFPL_BUCKET_RELOAD", "COMPQSIM_PFPL_BUDGET_FAST_PIPELINE",
    "COMPQSIM_PFPL_BUDGET_FAST_RELOAD", "COMPQSIM_PFPL_BUDGET_FUSED_CHECKS",
    "COMPQSIM_PFPL_BUDGET_REUSE_DENSITY", "COMPQSIM_PFPL_DIRECT_INPUT",
    "COMPQSIM_PROOF_REAL_DITHER_FAST_MATH", "COMPQSIM_PROOF_REAL_DITHER_FAST_RELOAD",
    "COMPQSIM_S3_PIPELINE", "COMPQSIM_SHADOW_DEBIT", "COMPQSIM_PROOF_REAL_RECEIPTS",
    "COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY", "COMPQSIM_NORM_AUDIT"};

const char* const kStringFlags[] = {"COMPQSIM_TEMPLATE_SUBTYPE_ABLATION",
                                    "COMPQSIM_RUNTIME_TRACE"};

std::uint64_t fnv_bytes(const std::string& s) {
  Fnv1a h;
  h.bytes(s.data(), s.size());
  return h.state;
}

bool boolean_value(const char* value) {
  return value && (std::strcmp(value, "0") == 0 || std::strcmp(value, "1") == 0);
}

}  // namespace

StartupCheck validate_compression_environment() {
  StartupCheck result;
  for (const char* name : kRetired) {
    if (std::getenv(name)) {
      result.ok = false;
      result.error = std::string("retired compression switch is set: ") + name;
      return result;
    }
  }
  for (const char* name : kFlags) {
    const char* value = std::getenv(name);
    if (value && !boolean_value(value)) {
      result.ok = false;
      result.error = std::string(name) + " must be 0 or 1";
      return result;
    }
  }
  for (const char* name : kStringFlags) {
    const char* value = std::getenv(name);
    if (!value) continue;
    if (std::strcmp(name, "COMPQSIM_TEMPLATE_SUBTYPE_ABLATION") == 0) {
      const std::string_view mode(value);
      if (mode != "main" && mode != "lossy-zero-off" && mode != "constant-off" &&
          mode != "sparse-off" && mode != "phase-off" && mode != "template-use-off") {
        result.ok = false;
        result.error = std::string(name) + " has an unknown value: " + value;
        return result;
      }
    }
  }
  std::string canonical;
  for (const char* name : kRetired) canonical += std::string(name) + "=\n";
  // Diagnostics that only route logs or local trace files may legitimately
  // differ per rank; functional and performance switches must agree.
  const auto local_only = [](const char* name) {
    const std::string_view key(name);
    return key == "COMPQSIM_RUNTIME_TRACE" || key == "COMPQSIM_SHADOW_DEBIT" ||
           key == "COMPQSIM_PROOF_REAL_RECEIPTS" ||
           key == "COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY";
  };
  for (const char* name : kFlags) {
    if (local_only(name)) continue;
    canonical += std::string(name) + "=" + (std::getenv(name) ? std::getenv(name) : "") + "\n";
  }
  for (const char* name : kStringFlags) {
    if (local_only(name)) continue;
    canonical += std::string(name) + "=" + (std::getenv(name) ? std::getenv(name) : "") + "\n";
  }
  result.digest = fnv_bytes(canonical);
  return result;
}

TemplateHintsParse parse_template_hints(const std::string& path,
                                        std::size_t num_qubits,
                                        const std::vector<std::size_t>& stage_cuts) {
  TemplateHintsParse result;
  if (path.empty()) return result;
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    result.ok = false;
    result.error = "template hints file cannot be opened: " + path;
    return result;
  }
  const std::string contents((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
  if (file.bad()) {
    result.ok = false;
    result.error = "template hints file cannot be read: " + path;
    return result;
  }
  result.content_hash = fnv_bytes(contents);
  // Token-cursor parsing: every token must be consumed exactly once, so a
  // trailing partial record is an error rather than silent EOF.
  std::vector<std::string> tokens;
  {
    std::istringstream in(contents);
    std::string token;
    while (in >> token) tokens.push_back(token);
  }
  std::size_t pos = 0;
  const auto next_u64 = [&]() -> std::optional<std::uint64_t> {
    if (pos >= tokens.size()) return std::nullopt;
    const std::string& token = tokens[pos];
    if (token.empty() || token[0] < '0' || token[0] > '9') return std::nullopt;
    try {
      std::size_t used = 0;
      const auto value = std::stoull(token, &used, 10);
      if (used != token.size()) return std::nullopt;
      ++pos;
      return value;
    } catch (const std::exception&) {
      return std::nullopt;
    }
  };
  const auto next_double = [&]() -> std::optional<double> {
    if (pos >= tokens.size()) return std::nullopt;
    try {
      std::size_t used = 0;
      const double value = std::stod(tokens[pos], &used);
      if (used != tokens[pos].size()) return std::nullopt;
      ++pos;
      return value;
    } catch (const std::exception&) {
      return std::nullopt;
    }
  };
  const auto within_bits = [](std::uint64_t mask, std::uint64_t bits) {
    return bits >= 64 || (mask >> bits) == 0;
  };
  const auto fail = [&](const std::string& what) {
    result.ok = false;
    result.error = what;
    result.recipes.clear();
    return result;
  };
  std::size_t rows = 0;
  while (pos < tokens.size()) {
    ++rows;
    const auto stage = next_u64();
    const auto cut = next_u64();
    const auto qubits = next_u64();
    const auto count = next_u64();
    if (stage != rows || !cut || !qubits || !count)
      return fail("incomplete logical template hints");
    if (rows > stage_cuts.size() || *cut != stage_cuts[rows - 1] || *count > 2 ||
        *qubits > 32 || *qubits < num_qubits)
      return fail("invalid logical template hint row " + std::to_string(rows));
    TemplateHintRecipe recipe;
    recipe.cut = static_cast<std::size_t>(*cut);
    recipe.qubits = static_cast<std::uint32_t>(*qubits);
    for (std::uint64_t j = 0; j < *count; ++j) {
      TemplateHintTerm term;
      const auto support_mask = next_u64();
      const auto support_value = next_u64();
      const auto terms = next_u64();
      if (!support_mask || !support_value || !terms || *terms > 128 ||
          !within_bits(*support_mask, *qubits) ||
          !within_bits(*support_value, *qubits) ||
          !within_bits(*support_mask, num_qubits) ||
          !within_bits(*support_value, num_qubits) ||
          (*support_value & ~*support_mask) != 0)
        return fail("invalid logical hint support at row " + std::to_string(rows));
      term.support_mask = *support_mask;
      term.support_value = *support_value;
      for (std::uint64_t k = 0; k < *terms; ++k) {
        TemplateHintPhase phase;
        const auto mask = next_u64();
        const auto turn = next_double();
        if (!mask || !turn || !within_bits(*mask, *qubits) ||
            !within_bits(*mask, num_qubits) || !std::isfinite(*turn) ||
            std::abs(*turn) > .5)
          return fail("invalid logical phase at row " + std::to_string(rows));
        phase.mask = *mask;
        phase.turn = *turn;
        const auto local = phase.mask & 65535u;
        if (local && (local & (local - 1)) != 0)
          return fail("nonseparable low phase in logical hint at row " +
                      std::to_string(rows));
        term.phases.push_back(phase);
      }
      recipe.terms.push_back(std::move(term));
    }
    result.recipes.push_back(std::move(recipe));
  }
  if (rows == 0 || rows != stage_cuts.size())
    return fail("incomplete logical template hints");
  return result;
}

bool norm_audit_enabled() {
  const auto* value = std::getenv("COMPQSIM_NORM_AUDIT");
  return value && std::strcmp(value, "1") == 0;
}

std::uint64_t combine_startup_digest(std::uint64_t a, std::uint64_t b) {
  Fnv1a h;
  h.u64(a);
  h.u64(b);
  return h.state;
}

}  // namespace compqsim::compression
