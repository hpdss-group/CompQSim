// Exercise benchmark input/measurement helpers without starting MPI or HIP.
#define main compqsim_circuit_bench_program_main
#include "../../benchmark/circuit/circuit_bench.cpp"
#undef main

#include <catch2/catch_test_macros.hpp>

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

TEST_CASE("benchmark reference input preserves unnormalized complex doubles", "[benchmark][reference]") {
  using compqsim_bench::parse_reference;
  const auto bytes = binary_reference({2.0, -0.25, -3.5, 0.125});
  const auto binary = parse_reference(bytes, 1, "binary-fp64");
  REQUIRE(binary.size() == 2);
  CHECK(binary[0] == std::complex<double>(2.0, -0.25));
  CHECK(binary[1] == std::complex<double>(-3.5, 0.125));
  CHECK(parse_reference(text_reference("2 -.25\n-3.5 .125\n"), 1, "text") == binary);

  auto truncated = bytes;
  truncated.pop_back();
  CHECK_THROWS_AS(parse_reference(truncated, 1, "binary-fp64"), std::invalid_argument);
  auto extra = bytes;
  extra.push_back(std::byte{0});
  CHECK_THROWS_AS(parse_reference(extra, 1, "binary-fp64"), std::invalid_argument);
  CHECK_THROWS_AS(parse_reference(text_reference("1 0\n0"), 1, "text"), std::invalid_argument);
  CHECK_THROWS_AS(parse_reference(text_reference("1 0\n0 0\nextra"), 1, "text"), std::invalid_argument);
  CHECK_THROWS_AS(parse_reference(binary_reference({1, 0, std::numeric_limits<double>::infinity(), 0}),
                                  1, "binary-fp64"), std::invalid_argument);
  CHECK_THROWS_AS(parse_reference(binary_reference({1, 0, std::numeric_limits<double>::quiet_NaN(), 0}),
                                  1, "binary-fp64"), std::invalid_argument);
  CHECK_THROWS_AS(parse_reference(text_reference("1 0\nnan 0"), 1, "text"), std::invalid_argument);
  CHECK_THROWS_AS(parse_reference(binary_reference({0, 0, 0, 0}), 1, "binary-fp64"),
                  std::invalid_argument);
}

TEST_CASE("benchmark H gate retains amplitude scale and rejects both sides of one", "[benchmark][H]") {
  using namespace compqsim_bench;
  VerifyResult result;
  result.mode = "ref-h";
  result.ran = result.evaluated = result.passed = true;
  result.overlap_abs = 1.0;
  enforce_h_target(result, .999);
  REQUIRE(result.passed);
  const std::string record = verification_json(result);
  CHECK(record.find("\"H\":1") != std::string::npos);
  CHECK(record.find("\"F\":") == std::string::npos);
  CHECK(record.find("\"fidelity\":") == std::string::npos);
  CHECK(record.find("\"norm\":null") != std::string::npos);
  result.norm = 1.25;
  result.ref_norm = 0.75;
  const auto diagnostic = verification_json(result);
  CHECK(diagnostic.find("\"norm\":1.25") != std::string::npos);
  CHECK(diagnostic.find("\"ref_norm\":0.75") != std::string::npos);
  CHECK(diagnostic.find("\"overlap_abs\":1") != std::string::npos);
  CHECK(diagnostic.find("\"H\":1") != std::string::npos);

  // A normalized-fidelity implementation would falsely pass both scales.
  for (double overlap : {0.9, 1.1, 2.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
    result.passed = true;
    result.overlap_abs = overlap;
    enforce_h_target(result, .999);
    CHECK_FALSE(result.passed);
  }
  result.overlap_abs = 2.0;
  CHECK(verification_json(result).find("\"H\":-2") != std::string::npos);
}

TEST_CASE("benchmark default options defer to production planner and packing", "[benchmark][options]") {
  compqsim_bench::Args args;
  REQUIRE(arguments({"bench", "--qasm", "unused.qasm"}, args));
  CHECK(args.block_qubits == 0);
  CHECK(args.group_qubits == 0);
  const compqsim::Options options = compqsim_bench::make_options(args);
  const auto cfg = compqsim::resolve_plan_config(options, 20);
  CHECK(cfg.block_qubits == 16);
  CHECK(cfg.group_qubits == 20);
  CHECK(args.aggregate_blocks == options.aggregate_blocks);
  CHECK(args.aggregate_bytes == options.aggregate_bytes);
  CHECK(args.aggregate_blocks == 8);
  CHECK(args.aggregate_bytes == (std::uint64_t{4} << 20));

  compqsim_bench::Args ref_args;
  CHECK(arguments({"bench", "--qasm", "unused.qasm", "--verify", "ref-h",
                   "--abs-budget", ".001", "--state-format", "binary-fp64"}, ref_args));
  compqsim_bench::Args bad_h;
  CHECK_FALSE(arguments({"bench", "--qasm", "unused.qasm", "--abs-budget", "nan"}, bad_h));
  compqsim_bench::Args bad_format;
  CHECK_FALSE(arguments({"bench", "--qasm", "unused.qasm", "--state-format", "float32"}, bad_format));
}

TEST_CASE("binary reference streaming checks 32-bit extents before bounded allocation",
          "[benchmark][reference]") {
  using namespace compqsim_bench;
  CHECK(binary_reference_extent(32) == (std::uint64_t{64} << 30));
  CHECK_THROWS_AS(binary_reference_extent(33), std::invalid_argument);
  CHECK_THROWS_AS(binary_reference_extent(std::numeric_limits<std::size_t>::max()),
                  std::invalid_argument);
  TemporaryReference tiny(binary_reference({1, 0, 0, 0}));
  CHECK_THROWS_AS(BinaryReferenceReader(tiny.path.string(), 32), std::invalid_argument);
  auto short_bytes = binary_reference({1, 0, 0, 0});
  short_bytes.pop_back();
  TemporaryReference short_file(short_bytes);
  CHECK_THROWS_AS(BinaryReferenceReader(short_file.path.string(), 1), std::invalid_argument);
  short_bytes.push_back(std::byte{});
  short_bytes.push_back(std::byte{});
  TemporaryReference extra_file(short_bytes);
  CHECK_THROWS_AS(BinaryReferenceReader(extra_file.path.string(), 1), std::invalid_argument);
}

TEST_CASE("streamed reference preserves every FP64 component and the complete file hash",
          "[benchmark][reference]") {
  using namespace compqsim_bench;
  constexpr std::size_t amplitudes = std::size_t{1} << 17;
  std::vector<double> components(amplitudes * 2);
  for (std::size_t i = 0; i < amplitudes; ++i) {
    components[2 * i] = double(i % 71) / 37;
    components[2 * i + 1] = -double(i % 43) / 19;
  }
  const auto bytes = binary_reference(components);
  const auto expected = parse_reference(bytes, 17, "binary-fp64");
  TemporaryReference fixture(bytes);
  BinaryReferenceReader reader(fixture.path.string(), 17, true);
  CHECK(reader.buffer_bytes() == (std::size_t{1} << 20));
  std::vector<std::complex<double>> chunk;
  std::size_t base = 0;
  while (reader.remaining()) {
    const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(
        reader.remaining(), base == 0 ? 7 : kReferenceBatchAmplitudes));
    reader.read(count, chunk);
    REQUIRE(chunk.size() == count);
    CHECK(std::equal(chunk.begin(), chunk.end(), expected.begin() + base));
    base += count;
  }
  CHECK(base == amplitudes);
  CHECK(reader.finish() == Sha256::hex_of(bytes));
}

TEST_CASE("streamed reference rejects nonfinite zero and truncated input",
          "[benchmark][reference]") {
  using namespace compqsim_bench;
  for (double bad : {std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()}) {
    TemporaryReference fixture(binary_reference({1, 0, bad, 0}));
    CHECK_THROWS_AS(inspect_binary_reference(fixture.path.string(), 1), std::invalid_argument);
  }
  TemporaryReference zeros(binary_reference({0, 0, 0, 0}));
  CHECK_THROWS_AS(inspect_binary_reference(zeros.path.string(), 1), std::invalid_argument);
  TemporaryReference truncated(binary_reference({1, 0, 2, 0}));
  BinaryReferenceReader reader(truncated.path.string(), 1);
  std::filesystem::resize_file(truncated.path, 16);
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

TEST_CASE("streamed full H keeps the old long-double order and never normalizes",
          "[benchmark][reference][H]") {
  using namespace compqsim_bench;
  constexpr std::size_t n = 14, amplitudes = std::size_t{1} << n;
  std::vector<double> components(amplitudes * 2);
  std::vector<std::complex<double>> psi(amplitudes);
  long double overlap_re = 0, overlap_im = 0, psi_sq = 0, ref_sq = 0;
  for (std::size_t i = 0; i < amplitudes; ++i) {
    const std::complex<double> ref{double(i % 97) / 32768, -double(i % 59) / 16384};
    psi[i] = {ref.real() * 1.11 + 1e-5, ref.imag() * .93 - 2e-5};
    components[2 * i] = ref.real();
    components[2 * i + 1] = ref.imag();
    // This is the original verifier's exact expression/traversal order.
    overlap_re += static_cast<long double>(ref.real()) * psi[i].real() +
                  static_cast<long double>(ref.imag()) * psi[i].imag();
    overlap_im += static_cast<long double>(ref.real()) * psi[i].imag() -
                  static_cast<long double>(ref.imag()) * psi[i].real();
    psi_sq += static_cast<long double>(psi[i].real()) * psi[i].real() +
              static_cast<long double>(psi[i].imag()) * psi[i].imag();
    ref_sq += static_cast<long double>(ref.real()) * ref.real() +
              static_cast<long double>(ref.imag()) * ref.imag();
  }
  TemporaryReference fixture(binary_reference(components));
  BinaryReferenceReader reader(fixture.path.string(), n);
  unsigned queries = 0;
  const auto result = verify_ref_batches(n,
      [&](std::uint64_t, std::size_t count, auto& out) { reader.read(count, out); },
      [&](const auto& indices) {
        ++queries;
        return std::vector<std::complex<double>>(psi.begin() + indices.front(),
                                                psi.begin() + indices.back() + 1);
      }, []() -> double { throw std::runtime_error("H must not query a normalized result"); },
      [&]() { reader.finish(); }, -1, .001, true, .999);
  CHECK(queries == 4);
  const double expected_overlap = static_cast<double>(std::abs(
      std::complex<long double>(overlap_re, overlap_im)));
  CHECK(result.overlap_abs == expected_overlap);
  CHECK(result.norm == static_cast<double>(std::sqrt(psi_sq)));
  CHECK(result.ref_norm == static_cast<double>(std::sqrt(ref_sq)));
  CHECK_FALSE(result.passed);
  CHECK(verification_json(result).find("\"H\":" +
      fmt_g(1 - std::abs(expected_overlap * expected_overlap - 1))) != std::string::npos);
}

TEST_CASE("stage compression average is equal-weight harmonic over completed stages only",
          "[benchmark][storage]") {
  using namespace compqsim_bench;
  compqsim::RunStats stats;
  stats.stage_storage = {{0, 800, 100}, {1, 800, 400}};
  compqsim::CompressionTrialStats rejected;
  rejected.accepted = false;
  rejected.raw_bytes = 800;
  rejected.stored_bytes = 1;
  stats.compression_trials.push_back(rejected);
  CHECK(stage_compression_ratio_mean(stats) == 3.2);
  CHECK(stage_compression_ratio_mean(stats) != 5);
  const auto record = json_section([&](JsonFields& fields) { stage_storage_fields(fields, stats); });
  CHECK(record.find("\"stage_compression_ratio_mean\":" + fmt_g(3.2)) != std::string::npos);
  CHECK(record.find("\"stage_compression_ratio_mean_method\":\"harmonic\"") != std::string::npos);
  CHECK(record.find("\"stage\":1,\"raw_bytes\":800,\"stored_bytes\":400") != std::string::npos);
  // The ratios remain 8 and 2, so an equal-weight harmonic mean remains 3.2
  // even when their raw extents differ. A ratio of byte sums would be 4.0.
  stats.stage_storage = {{0, 1600, 200}, {1, 800, 400}};
  CHECK(stage_compression_ratio_mean(stats) == 3.2);
  CHECK(stage_compression_ratio_mean(stats) != 2400.0 / 600);
  stats.stage_storage.clear();
  const auto empty = json_section([&](JsonFields& fields) { stage_storage_fields(fields, stats); });
  CHECK(empty.find("\"stage_storage\":[]") != std::string::npos);
  CHECK(empty.find("\"stage_compression_ratio_mean\":null") != std::string::npos);
  CHECK(empty.find("\"stage_compression_ratio_mean_method\":\"harmonic\"") != std::string::npos);
  stats.stage_storage = {{0, 800, 0}};
  CHECK_FALSE(std::isfinite(stage_compression_ratio_mean(stats)));
  stats.stage_storage = {{0, 0, 100}};
  CHECK_FALSE(std::isfinite(stage_compression_ratio_mean(stats)));
}

TEST_CASE("benchmark four profiles preserve budget and select the actual layout", "[benchmark][profiles]") {
  using namespace compqsim;
  for (const auto* name : {"triangle-aos", "triangle-soa", "rss-aos", "rss-soa"}) {
    compqsim_bench::Args args;
    REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--meta", "c.meta",
        "--fidelity-profile", name, "--abs-budget", ".001", "--warmup", "1", "--repeats", "2",
        "--verify", "ref-h", "--state-format", "binary-fp64", "--state-file", "c.f64",
        "--label", "four-profiles", "--out", "runner.jsonl"}, args));
    const std::string profile = name;
    const bool soa = profile.substr(profile.size() - 3) == "soa";
    const Options options = compqsim_bench::make_options(args);
    CHECK(args.fidelity_profile == profile);
    CHECK(options.fidelity_strategy == (profile.rfind("rss-", 0) == 0
        ? FidelityStrategy::kRss : FidelityStrategy::kTriangle));
    CHECK(options.fidelity_layout == (soa ? FidelityLayout::kPlanar : FidelityLayout::kInterleaved));
    CHECK(options.fidelity_error_budget == .001);
    CHECK(options.fidelity_target() == 1.0 - .001);
    CHECK_NOTHROW(options.validate());
    compqsim_bench::Args exact;
    REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--fidelity-profile", name,
                       "--abs-budget", "0"}, exact));
    CHECK(compqsim_bench::make_options(exact).fidelity_target() == 1.0);
    const ExecutionSessionInfo session{};
    const std::vector<std::pair<std::string, std::string>> meta;
    const compqsim_bench::RecordCtx context{args, session, meta};
    const auto record = compqsim_bench::build_record(context, "prepared", "");
    CHECK(record.find(soa ? "\"workspace_layout\":\"soa\"" : "\"workspace_layout\":\"aos\"") != std::string::npos);
    for (const auto* retired_field : {"error_control", "rms_tolerance", "hipsz_layout",
                                      "fidelity_proposal", "fidelity_predictor", "fidelity_abs_error_bound", "h_min"})
      CHECK(record.find("\"" + std::string(retired_field) + "\":") == std::string::npos);
  }
  compqsim_bench::Args defaults;
  REQUIRE(arguments({"bench", "--qasm", "c.qasm"}, defaults));
  CHECK(defaults.fidelity_profile == "triangle-aos");
  CHECK(compqsim_bench::make_options(defaults).codec == "pfpl_raw");
}

TEST_CASE("benchmark keeps the original ABS budget double and rejects ambiguous input", "[benchmark][profiles]") {
  compqsim_bench::Args args;
  REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--abs-budget", ".001"}, args));
  const auto options = compqsim_bench::make_options(args);
  CHECK(options.fidelity_error_budget == .001);
  // Reconstructing the budget from rounded H would change the seed.
  CHECK(options.fidelity_error_budget != 1.0 - options.fidelity_target());
  errno = ERANGE;  // A previous failed conversion must not reject explicit zero.
  compqsim_bench::Args exact;
  REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--abs-budget", "0"}, exact));
  CHECK(exact.abs_budget == 0.0);
  for (const auto* budget : {"1", "-.001", "nan", "inf", ".001x", "1e-20",
                             "1e-400", "-1e-400"}) {
    CAPTURE(budget);
    compqsim_bench::Args bad;
    CHECK_FALSE(arguments({"bench", "--qasm", "c.qasm", "--abs-budget", budget}, bad));
  }
  for (const auto& extra : std::vector<std::vector<std::string>>{
           {"--fidelity-profile", "unknown"},
           {"--fidelity-profile", "triangle-aos", "--fidelity-profile", "rss-soa"},
           {"--abs-budget", ".001", "--abs-budget", ".002"}}) {
    std::vector<std::string> argv{"bench", "--qasm", "c.qasm"};
    argv.insert(argv.end(), extra.begin(), extra.end());
    compqsim_bench::Args bad;
    CHECK_FALSE(arguments(argv, bad));
  }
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

TEST_CASE("benchmark selects each native codec without changing the four profiles", "[benchmark][profiles]") {
  for (const auto* codec : {"pfpl_raw", "pfpl_xor", "pcodec"}) {
    for (const auto* profile : {"triangle-aos", "triangle-soa", "rss-aos", "rss-soa"}) {
      CAPTURE(codec, profile);
      compqsim_bench::Args args;
      REQUIRE(arguments({"bench", "--qasm", "c.qasm", "--codec", codec,
                         "--fidelity-profile", profile}, args));
      const auto options = compqsim_bench::make_options(args);
      CHECK(options.codec == codec);
      CHECK(options.fidelity_error_budget == .001);
      const compqsim::ExecutionSessionInfo session{};
      const std::vector<std::pair<std::string, std::string>> meta;
      const compqsim_bench::RecordCtx context{args, session, meta};
      const auto record = compqsim_bench::build_record(context, "prepared", "");
      CHECK(record.find("\"codec\":\"" + std::string(codec) + "\"") != std::string::npos);
    }
  }
  for (const auto* codec : {"raw", "zero", "pfpl", "hipsz", "unknown"}) {
    compqsim_bench::Args args;
    CHECK_FALSE(arguments({"bench", "--qasm", "c.qasm", "--codec", codec}, args));
  }
  compqsim_bench::Args missing, duplicate;
  CHECK_FALSE(arguments({"bench", "--qasm", "c.qasm", "--codec"}, missing));
  CHECK_FALSE(arguments({"bench", "--qasm", "c.qasm", "--codec", "pfpl_raw",
                         "--codec", "pfpl_xor"}, duplicate));
}
