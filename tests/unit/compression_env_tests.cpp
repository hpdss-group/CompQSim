// Startup configuration validation: retired switches, boolean values and digest
// stability.
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <string>

#include "compression/compression_env.hpp"

namespace {
struct ScopedEnv {
  std::string name;
  std::string value;
  bool had = false;
  ScopedEnv(const char* n, const char* v) : name(n) {
    const char* old = std::getenv(n);
    had = old != nullptr;
    if (had) value = old;
    ::setenv(n, v, 1);
  }
  ~ScopedEnv() {
    if (had) ::setenv(name.c_str(), value.c_str(), 1);
    else ::unsetenv(name.c_str());
  }
};
}  // namespace

TEST_CASE("compression environment rejects retired switches", "[env][config]") {
  {
    ScopedEnv retired("COMPQSIM_UNIFIED_CERTIFIED_COMMIT", "1");
    const auto check = compqsim::compression::describe_compression_environment();
    CHECK_FALSE(check.ok);
    CHECK(check.error.find("retired") != std::string::npos);
  }
  for (const char* name : {"COMPQSIM_TEMPLATE_SUBTYPE_ABLATION", "COMPQSIM_SHADOW_DEBIT",
                           "COMPQSIM_PROOF_REAL_RECEIPTS"}) {
    ScopedEnv retired(name, "1");
    const auto check = compqsim::compression::describe_compression_environment();
    CHECK_FALSE(check.ok);
    CHECK(check.retired_present == name);
  }
  {
    ScopedEnv flag("COMPQSIM_NORM_AUDIT", "maybe");
    const auto check = compqsim::compression::describe_compression_environment();
    CHECK_FALSE(check.ok);
  }
  {
    ScopedEnv flag("COMPQSIM_NORM_AUDIT", "0");
    const auto check = compqsim::compression::describe_compression_environment();
    CHECK(check.ok);
  }
}

TEST_CASE("compression environment digest is stable and ignores per-rank trace paths",
          "[env][config]") {
  const auto baseline = compqsim::compression::describe_compression_environment();
  REQUIRE(baseline.ok);
  {
    ScopedEnv trace("COMPQSIM_RUNTIME_TRACE", "/tmp/trace.rank0");
    const auto with_trace = compqsim::compression::describe_compression_environment();
    CHECK(with_trace.ok);
    CHECK(with_trace.digest == baseline.digest);
  }
  {
    ScopedEnv perf("COMPQSIM_NORM_AUDIT", "1");
    const auto changed = compqsim::compression::describe_compression_environment();
    CHECK(changed.ok);
    CHECK(changed.digest != baseline.digest);
  }
}

TEST_CASE("experiment identity and MPI digest are separate projections of one table",
          "[env][config]") {
  using namespace compqsim::compression;
  const auto baseline = describe_compression_environment();
  REQUIRE(baseline.ok);
  // Runtime switches derive from the same captured description (single
  // env read): baseline ambient env has no switches set in the test env.
  const auto base_switches = runtime_switches(baseline);
  CHECK_FALSE(base_switches.norm_audit);
  CHECK_FALSE(base_switches.dither_key_replay);
  CHECK_FALSE(base_switches.trace_path.has_value());
  const auto find = [](const CompressionEnvironmentDescription& d, const char* name) {
    for (const auto& entry : d.entries)
      if (entry.name == name) return &entry;
    return static_cast<const CompressionEnvEntry*>(nullptr);
  };
  {
    // Deterministic key replay changes random keys and compression results
    // but is rank-local: identity must change, digest must not.
    ScopedEnv replay("COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY", "1");
    const auto changed = describe_compression_environment();
    REQUIRE(changed.ok);
    CHECK(changed.digest == baseline.digest);
    CHECK(changed.identity_digest != baseline.identity_digest);
    const auto* entry = find(changed, "COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY");
    REQUIRE(entry != nullptr);
    CHECK_FALSE(entry->in_digest);
    CHECK(entry->in_identity);
    CHECK(runtime_switches(changed).dither_key_replay);
  }
  {
    // The per-rank trace path is neither digest nor identity.
    ScopedEnv trace("COMPQSIM_RUNTIME_TRACE", "/tmp/trace.rank3");
    const auto changed = describe_compression_environment();
    REQUIRE(changed.ok);
    CHECK(changed.digest == baseline.digest);
    CHECK(changed.identity_digest == baseline.identity_digest);
    const auto* entry = find(changed, "COMPQSIM_RUNTIME_TRACE");
    REQUIRE(entry != nullptr);
    CHECK_FALSE(entry->in_digest);
    CHECK_FALSE(entry->in_identity);
    CHECK(runtime_switches(changed).trace_path.value_or("") == "/tmp/trace.rank3");
  }
  {
    ScopedEnv retired("COMPQSIM_COMPARE_TRIANGLE", "1");
    const auto changed = describe_compression_environment();
    CHECK_FALSE(changed.ok);
    CHECK(changed.retired_present == "COMPQSIM_COMPARE_TRIANGLE");
  }
}

