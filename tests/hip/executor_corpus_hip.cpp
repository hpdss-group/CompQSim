// MQT Bench 金值 × HIP 生产 executor：49 条 ≤8q 电路经 prepare_gates →
// HIP apply_gates → 下载 → 乘一次元数据 global_phase 后与生成期 Qiskit
// 参考态向量逐振幅对照（期望值独立于 CompQSim）。与 frontend_corpus_mqt
// （独立解释器路径）互为证据：两条实现路径互不共享索引逻辑。
//
// 语料经 COMPQSIM_MQT_CORPUS_DIR 传入：未设置时跳过；设置后缺失即失败。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_validation.hpp>
#include <compqsim/qasm.hpp>
#include "backend/executor.hpp"
#include "backend/hip/executor.hpp"
#include "hip/support/device_amplitude_buffer.hpp"
#include "support/amplitude_checks.hpp"

using compqsim::Circuit;
using compqsim::load_qasm2;
using compqsim::prepare_gates;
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

TEST_CASE("executor_corpus_mqt_hip", "[corpus][mqt][hip]") {
  REQUIRE(hipSetDevice(0) == hipSuccess);
  hipStream_t stream = nullptr;
  REQUIRE(hipStreamCreate(&stream) == hipSuccess);

  const std::vector<std::string> manifest = read_lines(corpus_path("MANIFEST.txt"));
  REQUIRE(manifest.size() == 63);  // 7 族 x (2..8 金值档 + 16q/24q 无金值档)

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
      continue;  // 16q 结构档：金值路径只覆盖 ≤8q 实例
    }

    std::map<std::string, std::string> meta;
    for (const std::string& line : read_lines(corpus_path(meta_name))) {
      const auto colon = line.find(": ");
      if (colon == std::string::npos) {
        FAIL("malformed metadata line: " + line);
      }
      meta[line.substr(0, colon)] = line.substr(colon + 2);
    }

    const Circuit circuit = load_qasm2(corpus_path(qasm_name));
    REQUIRE_NOTHROW(validate_circuit(circuit));
    REQUIRE(circuit.num_qubits == std::stoull(meta.at("qubits")));

    std::vector<C> want;
    for (const std::string& line : read_lines(corpus_path(state_name))) {
      std::istringstream parts(line);
      double re = 0.0;
      double im = 0.0;
      parts >> re >> im;
      want.emplace_back(re, im);
    }

    // |0...0> 初态 → 生产 executor 全振幅路径。
    const std::size_t dim = std::size_t{1} << circuit.num_qubits;
    std::vector<C> initial(dim, C(0.0, 0.0));
    initial[0] = C(1.0, 0.0);
    const std::vector<compqsim::PreparedGate> prepared =
        prepare_gates(circuit.ops, circuit.num_qubits);
    compqsim::test::DeviceAmplitudeBuffer buffer(dim);
    buffer.upload(initial.data(), stream);
    compqsim::backend::hip::apply_gates(buffer.data(), dim, prepared.data(), prepared.size(),
                                        stream);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);
    std::vector<C> got(dim);
    buffer.download(got.data(), stream);
    REQUIRE(hipStreamSynchronize(stream) == hipSuccess);

    // QASM 2 无法表达整条电路的全局相位：按元数据乘一次 exp(i*phi)。
    const double global_phase = std::stod(meta.at("global_phase"));
    if (global_phase != 0.0) {
      ++nonzero_phase_instances;
    }
    const C factor = std::polar(1.0, global_phase);
    for (auto& amp : got) {
      amp *= factor;
    }
    compqsim::test::require_amplitudes_close(got, want);
    ++amplitude_checked;
  }

  CHECK(amplitude_checked == 49);           // 7 族 x 7 个规模档全部实际执行
  CHECK(nonzero_phase_instances > 0);       // 相位处理路径被真实触发
  static_cast<void>(hipStreamDestroy(stream));
}
