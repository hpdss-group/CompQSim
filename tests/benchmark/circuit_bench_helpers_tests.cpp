// Exercise benchmark input/measurement helpers without starting MPI or HIP.
#include "../../benchmark/circuit/circuit_bench_impl.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cerrno>

namespace {

struct TemporaryReference {
  std::filesystem::path directory;
  std::filesystem::path path;
  explicit TemporaryReference(const std::vector<std::byte>& bytes) {
    static unsigned counter = 0;
    directory = std::filesystem::temp_directory_path() /
        ("compqsim-reference-helper-" + std::to_string(
            std::chrono::steady_clock::now().time_since_epoch().count()) + "-" +
         std::to_string(counter++));
    if (!std::filesystem::create_directory(directory))
      throw std::runtime_error("cannot create isolated reference fixture directory");
    path = directory / "state.f64";
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (!file) throw std::runtime_error("cannot write reference fixture");
  }
  ~TemporaryReference() {
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
  }
};

std::vector<std::byte> binary_reference(const std::vector<double>& components) {
  std::vector<std::byte> bytes;
  for (double value : components) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    for (unsigned shift = 0; shift < 64; shift += 8)
      bytes.push_back(static_cast<std::byte>((bits >> shift) & 255));
  }
  return bytes;
}

std::vector<std::byte> text_reference(const std::string& text) {
  const auto* first = reinterpret_cast<const std::byte*>(text.data());
  return {first, first + text.size()};
}

bool arguments(std::vector<std::string> words, compqsim_bench::Args& args) {
  std::vector<char*> argv;
  for (auto& word : words) argv.push_back(word.data());
  std::string error;
  return compqsim_bench::parse_args(static_cast<int>(argv.size()), argv.data(), args, error);
}

}  // namespace

TEST_CASE("reference readers preserve FP64 values and reject invalid extents or data",
          "[benchmark][reference]") {
  using namespace compqsim_bench;
  const auto bytes = binary_reference({2, -.25, -3.5, .125});
  const auto expected = parse_reference(bytes, 1, "binary-fp64");
  REQUIRE(expected.size() == 2);
  CHECK(expected[0] == std::complex<double>(2, -.25));
  CHECK(expected[1] == std::complex<double>(-3.5, .125));
  CHECK(parse_reference(text_reference("2 -.25\n-3.5 .125\n"), 1, "text") == expected);
  for (const char* text : {"1 0\n0", "1 0\n0 0\nextra", "1 0\nnan 0"})
    CHECK_THROWS_AS(parse_reference(text_reference(text), 1, "text"), std::invalid_argument);
  CHECK(binary_reference_extent(32) == (std::uint64_t{64} << 30));
  for (auto n : {std::size_t{33}, std::numeric_limits<std::size_t>::max()})
    CHECK_THROWS_AS(binary_reference_extent(n), std::invalid_argument);
  auto short_bytes = bytes, extra_bytes = bytes;
  short_bytes.pop_back();
  extra_bytes.push_back(std::byte{});
  for (const auto& bad : {short_bytes, extra_bytes, binary_reference({0, 0, 0, 0}),
                         binary_reference({1, 0, std::numeric_limits<double>::infinity(), 0}),
                         binary_reference({1, 0, std::numeric_limits<double>::quiet_NaN(), 0})}) {
    TemporaryReference file(bad);
    CHECK_THROWS_AS(parse_reference(bad, 1, "binary-fp64"), std::invalid_argument);
    CHECK_THROWS_AS(inspect_binary_reference(file.path.string(), 1), std::invalid_argument);
  }
  TemporaryReference file(bytes);
  CHECK_THROWS_AS(BinaryReferenceReader(file.path.string(), 32), std::invalid_argument);
  BinaryReferenceReader reader(file.path.string(), 1);
  std::filesystem::resize_file(file.path, 16);
  std::vector<std::complex<double>> chunk;
  CHECK_THROWS_AS(reader.read(2, chunk), std::invalid_argument);
}

TEST_CASE("streamed verification binds H to the reference bytes actually consumed",
          "[benchmark][reference][H][regression]") {
  using namespace compqsim_bench;
  const auto original = binary_reference({1, 0, 0, 0});
  const auto replacement = binary_reference({0, 0, 1, 0});
  TemporaryReference fixture(original);
  const auto expected_sha = inspect_binary_reference(fixture.path.string(), 1);
  struct Output {
    std::vector<std::complex<double>> values{{1, 0}, {0, 0}};
    std::filesystem::path restore_path;
    std::vector<std::byte> restore_bytes;
    std::vector<std::complex<double>> amplitudes(const std::vector<std::uint64_t>& indices) {
      if (!restore_path.empty()) {
        // Restore the file after the verifier consumed its changed bytes. A
        // separate hash pass over the filename would miss this substitution.
        std::ofstream file(restore_path, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(restore_bytes.data()), restore_bytes.size());
        if (!file) throw std::runtime_error("cannot restore reference fixture");
      }
      std::vector<std::complex<double>> out;
      for (auto index : indices) out.push_back(values.at(index));
      return out;
    }
    double norm() { throw std::runtime_error("H must not query a normalized result"); }
  } output;

  bool changed = false;
  SECTION("unchanged input passes") {}
  SECTION("equal-length replacement cannot pass even when H would be one") {
    changed = true;
  }
  SECTION("restoring the file after reading does not hide changed consumed bytes") {
    changed = true;
    output.restore_path = fixture.path;
    output.restore_bytes = original;
  }
  if (changed) {
    std::ofstream file(fixture.path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(replacement.data()), replacement.size());
    REQUIRE(file.good());
    output.values = {{0, 0}, {1, 0}};
  }
  const auto result = verify_ref_binary(output, 1, fixture.path.string(), expected_sha,
                                       -1, .001, true, .999);
  CHECK(result.ran);
  CHECK(result.evaluated);
  if (changed) {
    CHECK_FALSE(result.passed);
    CHECK(result.fail_reason.find("SHA256 mismatch") != std::string::npos);
    CHECK(verification_json(result).find("\"H\":null") != std::string::npos);
  } else {
    CHECK(result.passed);
    CHECK(result.overlap_abs == 1.0);
    CHECK(result.fail_reason.empty());
  }
  if (!output.restore_path.empty())
    CHECK(inspect_binary_reference(fixture.path.string(), 1) == expected_sha);
}

TEST_CASE("H measures unnormalized overlap including phase and both sides of one", "[benchmark][H]") {
  using namespace compqsim_bench;
  for (const std::complex<double> psi : {std::complex<double>{0, .45}, {.55, 0}, {0, .5}}) {
    const auto result = verify_ref_batches(1,
        [](std::uint64_t, std::size_t, auto& out) { out = {{2, 0}, {0, 0}}; },
        [&](const auto&) { return std::vector<std::complex<double>>{psi, {0, 0}}; },
        []() -> double { throw std::runtime_error("H must not normalize the result"); },
        [] {}, -1, .001, true, .999);
    const double h = 1 - std::abs(std::norm(2.0 * psi) - 1);
    CHECK(result.passed == (h >= .999));
    CHECK(result.norm == std::abs(psi));
    CHECK(result.ref_norm == 2);
    const auto record = verification_json(result);
    CHECK(record.find("\"H\":" + fmt_g(h)) != std::string::npos);
    CHECK(record.find("\"F\":") == std::string::npos);
  }
}

TEST_CASE("stage CR uses the harmonic mean of completed stages, not trials or byte sums",
          "[benchmark][storage]") {
  using namespace compqsim_bench;
  compqsim::RunStats stats;
  stats.stage_storage = {{0, 1600, 200}, {1, 800, 400}};
  compqsim::CompressionTrialStats unrelated_trial;
  unrelated_trial.raw_bytes = 800; unrelated_trial.stored_bytes = 1;
  stats.compression_trials.push_back(unrelated_trial);
  CHECK(stage_compression_ratio_mean(stats) == 3.2); // Neither arithmetic 5 nor byte ratio 4.
  const auto json = [&] { return json_section([&](JsonFields& f) { stage_storage_fields(f, stats); }); };
  CHECK(json().find("\"stage_compression_ratio_mean_method\":\"harmonic\"") != std::string::npos);
  CHECK(json().find("\"stage\":1,\"raw_bytes\":800,\"stored_bytes\":400") != std::string::npos);
  stats.stage_storage.clear();
  CHECK(json().find("\"stage_compression_ratio_mean\":null") != std::string::npos);
  for (bool empty_raw : {false, true}) {
    stats.stage_storage = {{0, empty_raw ? 0u : 800u, empty_raw ? 100u : 0u}};
    CHECK_FALSE(std::isfinite(stage_compression_ratio_mean(stats)));
  }
}

TEST_CASE("benchmark entry preserves native defaults, profiles and codec identity",
          "[benchmark][profiles]") {
  using namespace compqsim;
  compqsim_bench::Args defaults;
  REQUIRE(arguments({"bench", "--qasm", "c.qasm"}, defaults));
  const auto base = compqsim_bench::make_options(defaults);
  CHECK(defaults.fidelity_profile == "triangle-aos");
  CHECK(base.codec == "native");
  CHECK(defaults.block_qubits == 0);
  CHECK(defaults.group_qubits == 0);
  CHECK(defaults.aggregate_blocks == 256);
  CHECK(defaults.aggregate_bytes == (std::uint64_t{16} << 20));
  for (const auto* profile : {"triangle-aos", "triangle-soa", "rss-aos", "rss-soa"}) {
    CAPTURE(profile);
    compqsim_bench::Args args;
    REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--fidelity-profile", profile,
                       "--codec", "native"}, args));
    const auto options = compqsim_bench::make_options(args);
    const std::string name = profile;
    const bool soa = name.substr(name.size() - 3) == "soa";
    CHECK(options.codec == "native");
    CHECK(options.fidelity_strategy == (name.rfind("rss-", 0) == 0 ? FidelityStrategy::kRss : FidelityStrategy::kTriangle));
    CHECK(options.fidelity_layout == (soa ? FidelityLayout::kPlanar : FidelityLayout::kInterleaved));
    CHECK_NOTHROW(options.validate());
    const ExecutionSessionInfo session{};
    const std::vector<std::pair<std::string, std::string>> meta;
    compqsim_bench::RecordCtx record_ctx{args, session, meta};
    record_ctx.compression_config = "{}";
    const auto record = compqsim_bench::build_record(record_ctx, "prepared", "");
    CHECK(record.find("\"codec\":\"native\"") != std::string::npos);
    CHECK(record.find(soa ? "\"workspace_layout\":\"soa\"" : "\"workspace_layout\":\"aos\"") != std::string::npos);
  }
  for (const auto& extra : std::vector<std::vector<std::string>>{
           {"--codec", "raw"}, {"--codec", "pfpl_raw"}, {"--codec", "pfpl_xor"},
           {"--codec", "pcodec"}, {"--codec", "unknown"}, {"--codec"},
           {"--codec", "native", "--codec", "native"}, {"--state-format", "float32"}}) {
    std::vector<std::string> argv{"bench", "--qasm", "c.qasm"};
    argv.insert(argv.end(), extra.begin(), extra.end());
    compqsim_bench::Args bad;
    CHECK_FALSE(arguments(argv, bad));
  }
}

TEST_CASE("benchmark keeps the fidelity budget double and rejects ambiguous input", "[benchmark][profiles]") {
  compqsim_bench::Args args;
  REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--fidelity-budget", ".001"}, args));
  const auto options = compqsim_bench::make_options(args);
  CHECK(options.fidelity_error_budget == .001);
  // Reconstructing the budget from rounded H would change the seed.
  CHECK(options.fidelity_error_budget != 1.0 - options.fidelity_target());
  errno = ERANGE;  // A previous failed conversion must not reject explicit zero.
  compqsim_bench::Args exact;
  REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--fidelity-budget", "0"}, exact));
  CHECK(exact.fidelity_budget == 0.0);
  for (const auto* budget : {"1", "-.001", "nan", "inf", ".001x", "1e-20",
                             "1e-400", "-1e-400"}) {
    CAPTURE(budget);
    compqsim_bench::Args bad;
    CHECK_FALSE(arguments({"bench", "--qasm", "c.qasm", "--fidelity-budget", budget}, bad));
  }
  for (const auto& extra : std::vector<std::vector<std::string>>{
           {"--fidelity-profile", "unknown"},
           {"--fidelity-profile", "triangle-aos", "--fidelity-profile", "rss-soa"},
           {"--fidelity-budget", ".001", "--fidelity-budget", ".002"}}) {
    std::vector<std::string> argv{"bench", "--qasm", "c.qasm"};
    argv.insert(argv.end(), extra.begin(), extra.end());
    compqsim_bench::Args bad;
    CHECK_FALSE(arguments(argv, bad));
  }
}

TEST_CASE("benchmark numeric options reject malformed values instead of becoming zero",
          "[benchmark][options]") {
  // 旧实现对多数数值选项用未检 strtoull/strtod:"abc" 静默变 0、
  // "--device -1" 之外的负数变巨值、"nan" 直接通过(float 比较恒假还会
  // 跳过范数超限判定)。严格解析须以选项名报错拒绝。
  for (const auto& extra : std::vector<std::vector<std::string>>{
           {"--device", "abc"},
           {"--device", "1.5"},
           {"--device-budget-mb", "abc"},
           {"--host-budget-mb", "-1"},
           {"--window-budget-mb", "12x"},
           {"--block-qubits", "-1"},
           {"--group-qubits", "3.0"},
           {"--aggregate-blocks", ""},
           {"--aggregate-bytes", "99999999999999999999999"},
           {"--warmup", "abc"},
           {"--repeats", "-2"},
           {"--queries", "1e3"},
           {"--fidelity-min", "abc"},
           {"--fidelity-min", "nan"},
           {"--fidelity-min", "1.5"},
           {"--fidelity-min", "-0.1"},
           {"--norm-tol", "nan"},
           {"--norm-tol", "inf"},
           {"--norm-tol", "-1e-3"}}) {
    CAPTURE(extra[0], extra[1]);
    std::vector<std::string> words{"bench", "--qasm", "c.qasm"};
    words.insert(words.end(), extra.begin(), extra.end());
    std::vector<char*> argv;
    for (auto& word : words) argv.push_back(word.data());
    compqsim_bench::Args bad;
    std::string error;
    CHECK_FALSE(compqsim_bench::parse_args(static_cast<int>(argv.size()), argv.data(), bad,
                                           error));
    CHECK(error.find(extra[0]) != std::string::npos);
  }
  // 合法边界值仍接受(解析收紧不得误伤合法输入)。
  compqsim_bench::Args good_args;
  REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--device", "-1",
                     "--block-qubits", "16", "--warmup", "0", "--repeats", "1",
                     "--fidelity-min", "0.99", "--norm-tol", "0"},
                    good_args));
  CHECK(good_args.device_id == -1);
  CHECK(good_args.block_qubits == 16);
}

TEST_CASE("retired compression entry points fail explicitly", "[benchmark][options]") {
  for (const auto* flag : {"--mode", "--hipsz-layout", "--error-control",
                          "--epsilon", "--abs-error-bound", "--rms-tolerance", "--fidelity-target",
                          "--h-min", "--fidelity-proposal", "--fidelity-layout", "--fidelity-predictor",
                          "--fidelity-abs-bound", "--fidelity-search", "--pfpl-dither", "--pfpl-dither-seed",
                          "--pfpl-dither-zero-threshold", "--fidelity-gate-budget",
                          "--fidelity-plane-tolerances", "--fidelity-rms-calibration"}) {
    std::vector<std::string> words{"bench", "--qasm", "c.qasm", flag, "0"};
    std::vector<char*> argv;
    for (auto& word : words) argv.push_back(word.data());
    compqsim_bench::Args args;
    std::string error;
    CHECK_FALSE(compqsim_bench::parse_args(static_cast<int>(argv.size()), argv.data(), args, error));
    CHECK(error.find("retired compression option") != std::string::npos);
  }
}

TEST_CASE("reference verification rejects a nonfinite queried norm", "[benchmark][verify]") {
  using namespace compqsim_bench;
  for (const double queried : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity()}) {
    CAPTURE(queried);
    const auto result = verify_ref_batches(1,
        [](std::uint64_t, std::size_t, std::vector<std::complex<double>>& out) {
          out = {{1, 0}, {0, 0}};
        },
        [](const auto&) { return std::vector<std::complex<double>>{{1, 0}, {0, 0}}; },
        [&]() { return queried; }, [] {}, .99, .001, false, 0.0);
    CHECK_FALSE(result.passed);
    CHECK_FALSE(result.fail_reason.empty());
  }
}

TEST_CASE("shared verification thresholds check finiteness before thresholds", "[benchmark][verify]") {
  using namespace compqsim_bench;
  const auto judged = [](double norm, double fidelity, double overlap, double ref_norm,
                         double l2, double fidelity_min, double norm_tol) {
    VerifyResult vr;
    vr.norm = norm;
    vr.fidelity = fidelity;
    vr.overlap_abs = overlap;
    vr.ref_norm = ref_norm;
    vr.l2_phase_aligned = l2;
    vr.passed = true;
    apply_verification_thresholds(vr, fidelity_min, norm_tol);
    return vr;
  };
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  // Nonfinite participating values fail even with thresholds disabled.
  CHECK_FALSE(judged(nan, 1.0, 1.0, 1.0, 0.0, 0.0, .001).passed);
  CHECK_FALSE(judged(1.0, nan, 1.0, 1.0, 0.0, 0.0, .001).passed);
  CHECK_FALSE(judged(1.0, 1.0, nan, 1.0, 0.0, .99, .001).passed);
  CHECK_FALSE(judged(1.0, 1.0, 1.0, inf, 0.0, 0.0, .001).passed);
  CHECK_FALSE(judged(1.0, 1.0, 1.0, 1.0, nan, 0.0, .001).passed);
  // Equality at either threshold passes (strict inequalities preserved).
  CHECK(judged(1.125, .75, .875, 1.0, .25, .75, .125).passed);
  // Finite threshold failures keep the original diagnostics.
  const auto low_fidelity = judged(1.0, .5, .5, 1.0, .5, .75, .125);
  CHECK_FALSE(low_fidelity.passed);
  CHECK(low_fidelity.fail_reason.find("fidelity") != std::string::npos);
  const auto bad_norm = judged(1.25, 1.0, 1.0, 1.0, .25, 0.0, .125);
  CHECK_FALSE(bad_norm.passed);
  CHECK(bad_norm.fail_reason.find("norm dev") != std::string::npos);
}
