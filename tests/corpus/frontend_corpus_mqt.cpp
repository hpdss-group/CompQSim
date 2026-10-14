// MQT Bench 主语料测试：对 corpus/mqtbench/（本地生成、不入库）做解析 +
// 公共校验 + 门计数对照；2–8q 实例与生成期导出的 Qiskit 参考态向量做
// 全振幅对照（先乘一次元数据 global_phase——QASM 2 无法表达该相位；
// 不做任何比值修正）。期望值来自 MQT/Qiskit 生成侧，独立于 CompQSim。
//
// 语料经环境变量 COMPQSIM_MQT_CORPUS_DIR 传入（SGLang 式"数据不入库、
// 显式传路径"）：未设置时本测试跳过（注册仍无条件，收集在任何环境一致）；
// 设置后语料缺失或不完整则明确失败。生成入口 scripts/generate_mqt_corpus.sh。
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <compqsim/circuit.hpp>
#include <compqsim/circuit_validation.hpp>
#include <compqsim/qasm.hpp>
#include "support/amplitude_checks.hpp"
#include "support/reference_sim.hpp"

using compqsim::Circuit;
using compqsim::GateType;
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

// 元数据使用 Qiskit 源名；u1/u3 与内部规范门 P/U3 分层映射。
GateType gate_from_qiskit_name(const std::string& name) {
  if (name == "u1") {
    return GateType::P;
  }
  if (name == "u3") {
    return GateType::U3;
  }
  static const std::map<std::string, GateType> kMap = {
      {"id", GateType::I},     {"x", GateType::X},      {"y", GateType::Y},
      {"z", GateType::Z},      {"h", GateType::H},      {"s", GateType::S},
      {"sdg", GateType::SDG},  {"t", GateType::T},      {"tdg", GateType::TDG},
      {"rx", GateType::RX},    {"ry", GateType::RY},    {"rz", GateType::RZ},
      {"cx", GateType::CX},    {"cz", GateType::CZ},    {"swap", GateType::SWAP}};
  const auto it = kMap.find(name);
  if (it == kMap.end()) {
    FAIL("metadata carries a gate outside the supported subset: " + name);
  }
  return it->second;
}

}  // namespace

TEST_CASE("frontend_corpus_mqt", "[corpus][mqt]") {
  const std::vector<std::string> manifest = read_lines(corpus_path("MANIFEST.txt"));
  REQUIRE(manifest.size() == 63);  // 7 族 x (2..8 金值档 + 16q 结构档 + 24q digest 档)

  std::size_t amplitude_checked = 0;
  std::size_t structural_only = 0;
  std::size_t nonzero_phase_instances = 0;
  for (const std::string& entry : manifest) {
    std::istringstream fields(entry);
    std::string qasm_name;
    std::string meta_name;
    std::string state_name;
    fields >> qasm_name >> meta_name >> state_name;
    INFO("instance: " << qasm_name);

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
    CHECK(circuit.num_qubits == std::stoull(meta.at("qubits")));
    CHECK(circuit.num_clbits == std::stoull(meta.at("clbits")));

    std::map<GateType, std::size_t> expected;
    for (const auto& kv : meta) {
      if (kv.first.rfind("count.", 0) == 0) {
        expected[gate_from_qiskit_name(kv.first.substr(6))] += std::stoull(kv.second);
      }
    }
    std::map<GateType, std::size_t> actual;
    for (const auto& op : circuit.ops) {
      ++actual[op.type];
    }
    CHECK(actual == expected);
    CHECK(circuit.ops.size() == std::stoull(meta.at("gate_total")));

    if (state_name == "-") {
      ++structural_only;
      continue;
    }
    ++amplitude_checked;
    const double global_phase = std::stod(meta.at("global_phase"));
    if (global_phase != 0.0) {
      ++nonzero_phase_instances;
    }
    std::vector<C> want;
    for (const std::string& line : read_lines(corpus_path(state_name))) {
      std::istringstream parts(line);
      double re = 0.0;
      double im = 0.0;
      parts >> re >> im;
      want.emplace_back(re, im);
    }
    std::vector<C> got = compqsim::test::reference_statevector(circuit);
    // QASM 2 无法表达整条电路的全局相位：按元数据乘一次 exp(i*phi)，
    // 不依据候选与参考的比值修改输出。
    const C factor = std::polar(1.0, global_phase);
    for (auto& amp : got) {
      amp *= factor;
    }
    compqsim::test::require_amplitudes_close(got, want);
  }

  CHECK(amplitude_checked == 49);  // 7 族 x 7 个规模档
  CHECK(structural_only == 14);    // 每族一个 16q 结构档 + 一个 24q digest 档
  CHECK(nonzero_phase_instances > 0);  // 相位处理路径被真实触发
}
