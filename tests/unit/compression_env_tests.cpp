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
    const auto check = compqsim::compression::validate_compression_environment();
    CHECK_FALSE(check.ok);
    CHECK(check.error.find("retired") != std::string::npos);
  }
  {
    ScopedEnv flag("COMPQSIM_PFPL_DIRECT_INPUT", "maybe");
    const auto check = compqsim::compression::validate_compression_environment();
    CHECK_FALSE(check.ok);
  }
  {
    ScopedEnv flag("COMPQSIM_PFPL_DIRECT_INPUT", "0");
    const auto check = compqsim::compression::validate_compression_environment();
    CHECK(check.ok);
  }
}

TEST_CASE("compression environment digest is stable and ignores per-rank trace paths",
          "[env][config]") {
  const auto baseline = compqsim::compression::validate_compression_environment();
  REQUIRE(baseline.ok);
  {
    ScopedEnv trace("COMPQSIM_RUNTIME_TRACE", "/tmp/trace.rank0");
    const auto with_trace = compqsim::compression::validate_compression_environment();
    CHECK(with_trace.ok);
    CHECK(with_trace.digest == baseline.digest);
  }
  {
    ScopedEnv perf("COMPQSIM_PFPL_BUDGET_FAST_PIPELINE", "0");
    const auto changed = compqsim::compression::validate_compression_environment();
    CHECK(changed.ok);
    CHECK(changed.digest != baseline.digest);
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
  CHECK(good.recipes[0].cut == 19);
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
