// MQT Bench 金值 × 公共 simulate() 块组生产路径(默认配置):
// 49 条 ≤8q 电路经 simulate → 结果查询(按块合并批量)对照生成期 Qiskit
// 参考态向量(独立数值来源;global_phase 由结果查询恰乘一次)。
// 与 executor_corpus_hip(稠密差分对照)互为证据。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_validation.hpp>
#include <compqsim/options.hpp>
#include <compqsim/qasm.hpp>
#include <compqsim/simulator.hpp>

using compqsim::Circuit;
using compqsim::load_qasm2;
using compqsim::validate_circuit;
using C = std::complex<double>;

namespace {

constexpr const char* kCorpusEnvVar = "COMPQSIM_MQT_CORPUS_DIR";

std::string corpus_path(const std::string& name) {
  const char* dir = std::getenv(kCorpusEnvVar);
  if (dir == nullptr || *dir == '\0') {
    SKIP("MQT corpus not configured: set COMPQSIM_MQT_CORPUS_DIR to the "
         "directory produced by scripts/generate_mqt_corpus.sh");
  }
  return std::string(dir) + "/" + name;
}

std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    FAIL("required corpus file is missing or unreadable: " + path);
  }
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

}  // namespace

TEST_CASE("simulate_corpus_mqt_hip", "[corpus][mqt][simulate]") {
  const std::vector<std::string> manifest = read_lines(corpus_path("MANIFEST.txt"));
  REQUIRE(manifest.size() == 63);

  std::size_t amplitude_checked = 0;
  std::size_t nonzero_phase_instances = 0;
  for (const std::string& entry : manifest) {
    std::istringstream fields(entry);
    std::string qasm_name;
    std::string meta_name;
    std::string state_name;
    fields >> qasm_name >> meta_name >> state_name;
    INFO("instance: " << qasm_name);
    if (state_name == "-") {
      continue;
    }

    std::map<std::string, std::string> meta;
    for (const std::string& line : read_lines(corpus_path(meta_name))) {
      const auto colon = line.find(": ");
      if (colon == std::string::npos) {
        FAIL("malformed metadata line: " << line);
      }
      meta[line.substr(0, colon)] = line.substr(colon + 2);
    }

    Circuit circuit = load_qasm2(corpus_path(qasm_name));
    REQUIRE_NOTHROW(validate_circuit(circuit));
    REQUIRE(circuit.num_qubits == std::stoull(meta.at("qubits")));
    // OpenQASM 2 无法表达整条电路的全局相位:按元数据设置一次
    // (与 executor_corpus_hip 的对照口径一致,结果查询恰乘一次)。
    circuit.global_phase = std::stod(meta.at("global_phase"));

    const compqsim::Options options;  // 默认:raw、b=min(n,16)、g=min(n,22)
    auto result = compqsim::simulate(circuit, options);

    // 全索引批量查询(按块合并,每块只解码一次);global_phase 恰乘一次。
    const std::uint64_t dim = std::uint64_t{1} << circuit.num_qubits;
    std::vector<std::uint64_t> indices(dim);
    for (std::uint64_t i = 0; i < dim; ++i) {
      indices[static_cast<std::size_t>(i)] = i;
    }
    const std::vector<C> got = result.amplitudes(indices);

    std::vector<C> want;
    for (const std::string& line : read_lines(corpus_path(state_name))) {
      std::istringstream parts(line);
      double re = 0.0;
      double im = 0.0;
      parts >> re >> im;
      want.emplace_back(re, im);
    }
    REQUIRE(want.size() == dim);
    const double global_phase = std::stod(meta.at("global_phase"));
    if (global_phase != 0.0) {
      ++nonzero_phase_instances;
    }
    const double atol = 1e-12;
    const double rtol = 1e-10;
    double max_abs_dev = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const double dev = std::abs(got[i] - want[i]);
      max_abs_dev = std::max(max_abs_dev, dev);
      INFO("index " << i << " got " << got[i] << " want " << want[i]);
      REQUIRE(dev <= atol + rtol * std::abs(want[i]));
    }

    // 概率总和 ≈ 1(独立于相位)。
    double psum = 0.0;
    for (std::uint64_t i = 0; i < dim; ++i) {
      psum += result.probability(i);
    }
    CHECK(std::abs(psum - 1.0) < 1e-10);
    ++amplitude_checked;
  }

  CHECK(amplitude_checked == 49);
  CHECK(nonzero_phase_instances > 0);
}
