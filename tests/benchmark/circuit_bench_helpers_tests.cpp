// Exercise benchmark input/measurement helpers without starting MPI or HIP.
#define main compqsim_circuit_bench_program_main
#include "../../benchmark/circuit/circuit_bench.cpp"
#undef main

#include <catch2/catch_test_macros.hpp>

namespace {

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
  CHECK(record.find("\"norm\":") == std::string::npos);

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
  REQUIRE(arguments({"bench", "--qasm", "unused.qasm", "--codec", "raw"}, args));
  CHECK(args.block_qubits == 0);
  CHECK(args.group_qubits == 0);
  compqsim::Options options;
  options.codec = args.codec;
  options.error_control = args.error_control;
  options.block_qubits = args.block_qubits;
  options.group_qubits = args.group_qubits;
  const auto cfg = compqsim::resolve_plan_config(options, 20);
  CHECK(cfg.block_qubits == 16);
  CHECK(cfg.group_qubits == 20);
  CHECK(args.aggregate_blocks == options.aggregate_blocks);
  CHECK(args.aggregate_bytes == options.aggregate_bytes);
  CHECK(args.aggregate_blocks == 8);
  CHECK(args.aggregate_bytes == (std::uint64_t{4} << 20));

  compqsim_bench::Args ref_args;
  CHECK(arguments({"bench", "--qasm", "unused.qasm", "--codec", "raw", "--verify", "ref-h",
                   "--h-min", ".999", "--state-format", "binary-fp64"}, ref_args));
  compqsim_bench::Args bad_h;
  CHECK_FALSE(arguments({"bench", "--qasm", "unused.qasm", "--h-min", "nan"}, bad_h));
  compqsim_bench::Args bad_format;
  CHECK_FALSE(arguments({"bench", "--qasm", "unused.qasm", "--state-format", "float32"}, bad_format));
}
