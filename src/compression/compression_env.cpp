#include "compression/compression_env.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <optional>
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
