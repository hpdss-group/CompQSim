// Startup configuration validation: retired switches, boolean values, digest
// stability, multi-retired precedence, cross-rank divergence, and single-snapshot
// isolation against mid-run environment mutations.
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <string>

#include "core/startup_env.hpp"

namespace {
struct ScopedEnv {
  std::string name;
  std::string value;
  bool had = false;
  ScopedEnv(const char* n, const char* v) : name(n) {
    const char* old = std::getenv(n);
    had = old != nullptr;
    if (had) value = old;
    if (v == nullptr) ::unsetenv(n);
    else ::setenv(n, v, 1);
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
    const auto check = compqsim::describe_startup_environment();
    CHECK_FALSE(check.ok);
    CHECK(check.error.find("retired") != std::string::npos);
  }
  for (const char* name : {"COMPQSIM_TEMPLATE_SUBTYPE_ABLATION", "COMPQSIM_SHADOW_DEBIT",
                           "COMPQSIM_PROOF_REAL_RECEIPTS"}) {
    ScopedEnv retired(name, "1");
    const auto check = compqsim::describe_startup_environment();
    CHECK_FALSE(check.ok);
    CHECK(check.retired_present == name);
  }
  {
    ScopedEnv flag("COMPQSIM_NORM_AUDIT", "maybe");
    const auto check = compqsim::describe_startup_environment();
    CHECK_FALSE(check.ok);
  }
  {
    ScopedEnv flag("COMPQSIM_NORM_AUDIT", "0");
    const auto check = compqsim::describe_startup_environment();
    CHECK(check.ok);
  }
}

TEST_CASE("compression environment digest is stable and ignores per-rank trace paths",
          "[env][config]") {
  const auto baseline = compqsim::describe_startup_environment();
  REQUIRE(baseline.ok);
  {
    ScopedEnv trace("COMPQSIM_RUNTIME_TRACE", "/tmp/trace.rank0");
    const auto with_trace = compqsim::describe_startup_environment();
    CHECK(with_trace.ok);
    CHECK(with_trace.digest == baseline.digest);
  }
  {
    ScopedEnv perf("COMPQSIM_NORM_AUDIT", "1");
    const auto changed = compqsim::describe_startup_environment();
    CHECK(changed.ok);
    CHECK(changed.digest != baseline.digest);
  }
}

TEST_CASE("experiment identity and MPI digest are separate projections of one table",
          "[env][config]") {
  using namespace compqsim;
  const auto baseline = describe_startup_environment();
  REQUIRE(baseline.ok);
  const auto base_switches = runtime_switches(baseline);
  CHECK_FALSE(base_switches.norm_audit);
  CHECK_FALSE(base_switches.dither_key_replay);
  CHECK_FALSE(base_switches.trace_path.has_value());
  const auto find = [](const StartupEnvironmentDescription& d, const char* name) {
    for (const auto& entry : d.entries)
      if (entry.name == name) return &entry;
    return static_cast<const StartupEnvEntry*>(nullptr);
  };
  {
    ScopedEnv replay("COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY", "1");
    const auto changed = describe_startup_environment();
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
    ScopedEnv trace("COMPQSIM_RUNTIME_TRACE", "/tmp/trace.rank3");
    const auto changed = describe_startup_environment();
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
    const auto changed = describe_startup_environment();
    CHECK_FALSE(changed.ok);
    CHECK(changed.retired_present == "COMPQSIM_COMPARE_TRIANGLE");
  }
}

TEST_CASE("startup environment preserves 070cdae baseline digests and edge validation",
          "[env][config]") {
  using namespace compqsim;
  // Unset all active switches to verify exact 070cdae canonical digest parity.
  ScopedEnv u1("COMPQSIM_NORM_AUDIT", nullptr);
  ScopedEnv u2("COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY", nullptr);
  ScopedEnv u3("COMPQSIM_RUNTIME_TRACE", nullptr);

  const auto clean = describe_startup_environment();
  REQUIRE(clean.ok);
  CHECK(clean.digest == 7463451481872980751ULL);
  CHECK(clean.identity_digest == 9419042674385986779ULL);

  // Empty string for boolean flag must fail; empty string for trace path is unset.
  for (const char* bad : {"", "2", "true", " 1"}) {
    ScopedEnv bad_flag("COMPQSIM_NORM_AUDIT", bad);
    const auto res = describe_startup_environment();
    CHECK_FALSE(res.ok);
    CHECK(res.digest == 0);
    CHECK(res.identity_digest == 0);
  }
  {
    ScopedEnv empty_trace("COMPQSIM_RUNTIME_TRACE", "");
    const auto res = describe_startup_environment();
    REQUIRE(res.ok);
    CHECK_FALSE(runtime_switches(res).trace_path.has_value());
    CHECK(res.digest == clean.digest);
    CHECK(res.identity_digest == clean.identity_digest);
  }

  // Multiple retired switches present simultaneously: reports first in canonical order.
  {
    ScopedEnv r_later("COMPQSIM_PROOF_REAL_RECEIPTS", "1");
    ScopedEnv r_earlier("COMPQSIM_UNIFIED_AFFINE", "0");
    const auto res = describe_startup_environment();
    CHECK_FALSE(res.ok);
    CHECK(res.retired_present == "COMPQSIM_UNIFIED_AFFINE");
    CHECK(res.digest == 0);
    CHECK(res.identity_digest == 0);
  }

  // Mid-run environment mutation does not alter an already-captured snapshot.
  {
    ScopedEnv audit("COMPQSIM_NORM_AUDIT", "1");
    ScopedEnv trace("COMPQSIM_RUNTIME_TRACE", "/tmp/snap.log");
    const auto snap = describe_startup_environment();
    REQUIRE(snap.ok);
    ::setenv("COMPQSIM_NORM_AUDIT", "0", 1);
    ::setenv("COMPQSIM_RUNTIME_TRACE", "/tmp/mutated.log", 1);
    const auto sw = runtime_switches(snap);
    CHECK(sw.norm_audit);
    CHECK(sw.trace_path.value_or("") == "/tmp/snap.log");
  }
}
