// Startup configuration validation: retired switches, boolean values, digest
// stability and template-hint geometry checks.
#include <catch2/catch_test_macros.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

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

TEST_CASE("template hints geometry is checked against the plan", "[env][hints]") {
  const std::string path =
      std::string(COMPQSIM_TESTS_DATA_DIR) + "/qasm/corpus/multicard/phase.hints";
  // phase.qasm plan: four stages ending at ops 19, 21, 23, 25 (last_op).
  const std::vector<std::size_t> cuts{19, 21, 23, 25};
  const auto good = compqsim::compression::parse_template_hints(path, 20, cuts);
  REQUIRE(good.ok);
  CHECK(good.content_hash != 0);
  CHECK(good.recipes.size() == cuts.size());
  // Stage-count mismatch in both directions is rejected.
  CHECK_FALSE(compqsim::compression::parse_template_hints(path, 20, {19, 21}).ok);
  CHECK_FALSE(compqsim::compression::parse_template_hints(
                  path, 20, {19, 21, 23, 25, 25})
                  .ok);
  // A cut that disagrees with the plan is rejected even with the right count.
  CHECK_FALSE(compqsim::compression::parse_template_hints(
                  path, 20, {18, 21, 23, 999999})
                  .ok);
  const auto missing = compqsim::compression::parse_template_hints(
      path + ".missing", 20, cuts);
  CHECK_FALSE(missing.ok);
  const auto empty = compqsim::compression::parse_template_hints("", 20, {});
  CHECK(empty.ok);
  CHECK(empty.recipes.empty());
}

TEST_CASE("template hints accept 32-qubit masks without wide shifts", "[env][hints]") {
  namespace fs = std::filesystem;
  const auto path = fs::temp_directory_path() / "compqsim_hints_32.txt";
  const auto write = [&path](const std::string& content) {
    std::ofstream out(path);
    REQUIRE(out.good());
    out << content;
    out.close();
    REQUIRE(out.good());
  };
  // qubits=32, support uses bit 31 (legal in uint64_t, UB in uint32_t).
  write("1 18 32 1 2147483648 2147483648 1 4294967296 0.125\n");
  const auto wide = compqsim::compression::parse_template_hints(
      path.string(), 32, {18});
  // phase mask 2^32 is outside the 32-qubit space: rejected, not UB.
  CHECK_FALSE(wide.ok);
  write("1 18 32 1 2147483648 2147483648 1 2147483648 0.125\n");
  const auto ok = compqsim::compression::parse_template_hints(path.string(), 32, {18});
  REQUIRE(ok.ok);
  REQUIRE(ok.recipes.size() == 1);
  CHECK(ok.recipes[0].terms[0].support_mask == (std::uint64_t{1} << 31));

  // 40-qubit recipes: bit 39 is legal, bit 40 is outside, and
  // qubits=64 exceeds kMaxQubits.
  write("1 18 40 1 549755813888 549755813888 1 549755813888 0.125\n");
  const auto ok40 = compqsim::compression::parse_template_hints(path.string(), 40, {18});
  REQUIRE(ok40.ok);
  REQUIRE(ok40.recipes.size() == 1);
  CHECK(ok40.recipes[0].terms[0].support_mask == (std::uint64_t{1} << 39));
  write("1 18 40 1 1099511627776 1099511627776 1 1099511627776 0.125\n");
  const auto wide40 = compqsim::compression::parse_template_hints(path.string(), 40, {18});
  CHECK_FALSE(wide40.ok);
  write("1 18 64 1 0 0 1 0 0.125\n");
  const auto over63 =
      compqsim::compression::parse_template_hints(path.string(), 40, {18});
  CHECK_FALSE(over63.ok);

  // A mask bit at or beyond the circuit width is rejected even when it fits
  // the (larger) recipe qubit space: bit 20 does not exist in a 20-qubit
  // circuit, and neither do support bits there.
  write("1 19 28 1 0 0 1 1048576 0.125\n");
  CHECK_FALSE(compqsim::compression::parse_template_hints(path.string(), 20, {19}).ok);
  write("1 19 28 1 1048576 1048576 0\n");
  CHECK_FALSE(compqsim::compression::parse_template_hints(path.string(), 20, {19}).ok);

  // A trailing partial record is an error, not silent EOF.
  write("1 19 28 1 0 0 1 1 0.125\n5 18\n");
  CHECK_FALSE(compqsim::compression::parse_template_hints(path.string(), 20, {19}).ok);
  write("1 19 28 1 0 0 1 1\n");
  CHECK_FALSE(compqsim::compression::parse_template_hints(path.string(), 20, {19}).ok);
  std::error_code ec;
  fs::remove(path, ec);
}

TEST_CASE("template hints judge phase separability at the actual block width",
          "[env][hints][geometry]") {
  namespace fs = std::filesystem;
  using compqsim::compression::parse_template_hints;
  const auto path = fs::temp_directory_path() / "compqsim_hints_geometry.txt";
  const auto write = [&path](const std::string& content) {
    std::ofstream out(path);
    REQUIRE(out.good());
    out << content;
    out.close();
    REQUIRE(out.good());
  };
  const std::vector<std::size_t> cuts{19};
  // b=12: bits 0 and 12 vary jointly only if the block is wider than 12;
  // at the actual width bit 12 is a per-block sign and bit 0 is the sole
  // free bit. The fixed low-16 check formerly rejected this legal hint.
  write("1 19 20 1 0 0 1 4097 0.125\n");
  CHECK(parse_template_hints(path.string(), 20, cuts, 12).ok);
  CHECK(parse_template_hints(path.string(), 20, 12, cuts).ok);
  CHECK_FALSE(parse_template_hints(path.string(), 20, cuts, 16).ok);
  CHECK_FALSE(parse_template_hints(path.string(), 20, cuts).ok);
  // Both bits above a b=12 block: no free bit at all, still legal.
  write("1 19 20 1 0 0 1 12288 0.125\n");
  CHECK(parse_template_hints(path.string(), 20, cuts, 12).ok);
  // b=18: bits 16 and 17 are both free, which the fixed low-16 check used
  // to pass (specialization then silently kept only the lowest bit).
  write("1 19 20 1 0 0 1 196608 0.125\n");
  CHECK_FALSE(parse_template_hints(path.string(), 20, cuts, 18).ok);
  CHECK(parse_template_hints(path.string(), 20, cuts, 16).ok);
  // Fixing bit 17 through the support mask leaves a single free bit.
  write("1 19 20 1 131072 131072 1 196608 0.125\n");
  CHECK(parse_template_hints(path.string(), 20, cuts, 18).ok);
  std::error_code ec;
  fs::remove(path, ec);
}
