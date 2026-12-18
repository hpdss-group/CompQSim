#include "compression/compression_env.hpp"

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

#include "core/fnv1a.hpp"
#include "core/layout.hpp"

namespace compqsim::compression {
namespace {

using detail::Fnv1a;

const char* const kFlags[] = {"COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY",
                              "COMPQSIM_NORM_AUDIT"};

const char* const kStringFlags[] = {"COMPQSIM_RUNTIME_TRACE"};

std::uint64_t fnv_bytes(const std::string& s) {
  Fnv1a h;
  h.bytes(s.data(), s.size());
  return h.state;
}

bool boolean_value(const char* value) {
  return value && (std::strcmp(value, "0") == 0 || std::strcmp(value, "1") == 0);
}

// Entries that may legitimately differ per rank and therefore stay out of the
// MPI startup digest: log/trace routing. Deterministic key replay is
// rank-local yet changes compression results, so it stays out of the digest
// but inside the experiment identity; the per-rank trace path is excluded
// from both.
bool digest_local_only(const char* name) {
  const std::string_view key(name);
  return key == "COMPQSIM_RUNTIME_TRACE" ||
         key == "COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY";
}

bool identity_excluded(const char* name) {
  return std::string_view(name) == "COMPQSIM_RUNTIME_TRACE";
}


}  // namespace

CompressionEnvironmentDescription describe_compression_environment() {
  // 单次捕获:每个变量只 getenv 一次,条目/退役检查/布尔校验/摘要/身份
  // 共用这一份读数(env 中途变更不会拼出混合快照)。
  struct Captured {
    const char* name;
    bool retired;
    bool present;
    std::string value;
  };
  std::vector<Captured> captured;
  const auto capture = [&captured](const char* name, bool retired) {
    const char* value = std::getenv(name);
    captured.push_back({name, retired, value != nullptr, value != nullptr ? value : ""});
  };
  for (const char* name : kRetiredEnvVars) capture(name, true);
  for (const char* name : kFlags) capture(name, false);
  for (const char* name : kStringFlags) capture(name, false);

  CompressionEnvironmentDescription result;
  for (const Captured& item : captured) {
    CompressionEnvEntry entry;
    entry.name = item.name;
    entry.value = item.value;
    entry.retired = item.retired;
    entry.in_digest = !item.retired && !digest_local_only(item.name);
    entry.in_identity = !item.retired && !identity_excluded(item.name);
    result.entries.push_back(std::move(entry));
  }
  for (const Captured& item : captured) {
    if (item.retired && item.present) {
      result.ok = false;
      result.retired_present = item.name;
      result.error = std::string("retired compression switch is set: ") + item.name;
      return result;
    }
  }
  for (const Captured& item : captured) {
    if (item.retired) continue;
    bool is_flag = false;
    for (const char* flag : kFlags)
      if (item.name == flag) is_flag = true;
    if (is_flag && item.present && !boolean_value(item.value.c_str())) {
      result.ok = false;
      result.error = std::string(item.name) + " must be 0 or 1";
      return result;
    }
  }
  // Startup digest canonical form: retired names with empty values first, then
  // every in-digest entry in table order (cross-rank comparable).
  std::string canonical;
  std::string identity_canonical;
  for (const auto& item : result.entries) {
    if (item.retired) canonical += item.name + "=\n";
    else if (item.in_digest) canonical += item.name + "=" + item.value + "\n";
    if (item.in_identity) identity_canonical += item.name + "=" + item.value + "\n";
  }
  result.digest = fnv_bytes(canonical);
  result.identity_digest = fnv_bytes(identity_canonical);
  return result;
}

TemplateHintsParse parse_template_hints(const std::string& path,
                                        std::size_t num_qubits,
                                        std::size_t block_qubits,
                                        const std::vector<std::size_t>& stage_cuts) {
  return parse_template_hints(path, num_qubits, stage_cuts, block_qubits);
}

TemplateHintsParse parse_template_hints(const std::string& path,
                                        std::size_t num_qubits,
                                        const std::vector<std::size_t>& stage_cuts,
                                        std::size_t block_qubits) {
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
        *qubits > kMaxQubits || *qubits < num_qubits)
      return fail("invalid logical template hint row " + std::to_string(rows));
    TemplateHintRecipe recipe;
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
        // Same free-bit rule as template specialization, at the actual
        // block width: bits above the block and bits fixed by the support
        // mask contribute a per-block sign only.
        const auto vary =
            template_phase_vary_mask(phase.mask, *support_mask, block_qubits);
        if (vary && (vary & (vary - 1)) != 0)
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

RuntimeSwitches runtime_switches(const CompressionEnvironmentDescription& description) {
  RuntimeSwitches switches;
  for (const CompressionEnvEntry& entry : description.entries) {
    if (entry.name == "COMPQSIM_NORM_AUDIT") {
      switches.norm_audit = entry.value == "1";
    } else if (entry.name == "COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY") {
      switches.dither_key_replay = entry.value == "1";
    } else if (entry.name == "COMPQSIM_RUNTIME_TRACE" && !entry.value.empty()) {
      switches.trace_path = entry.value;
    }
  }
  return switches;
}

std::uint64_t combine_startup_digest(std::uint64_t a, std::uint64_t b) {
  Fnv1a h;
  h.u64(a);
  h.u64(b);
  return h.state;
}

}  // namespace compqsim::compression
