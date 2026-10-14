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

#include "support/mqt_corpus.hpp"

namespace mqt = compqsim::test::mqt;

using compqsim::Circuit;
using compqsim::load_qasm2;
using compqsim::validate_circuit;
using C = std::complex<double>;

namespace {

}  // namespace

TEST_CASE("simulate_corpus_mqt_hip", "[corpus][mqt][simulate]") {
  const std::vector<mqt::ManifestEntry> manifest = mqt::read_manifest();
  REQUIRE(manifest.size() == 63);

  std::size_t amplitude_checked = 0;
  std::size_t nonzero_phase_instances = 0;
  for (const mqt::ManifestEntry& entry : manifest) {
    const std::string& qasm_name = entry.qasm_name;
    const std::string& meta_name = entry.meta_name;
    const std::string& state_name = entry.state_name;
    INFO("instance: " << qasm_name);
    if (state_name == "-") {
      continue;
    }

    const std::map<std::string, std::string> meta = mqt::read_metadata(meta_name);

    Circuit circuit = load_qasm2(mqt::corpus_path(qasm_name));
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

    const std::vector<C> want = mqt::read_state(state_name);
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

    // 注:不再逐例求 probability 总和 —— 全振幅已对照金值,probability
    // 的契约由 Result 查询测试集中覆盖(避免 63×dim 次重复查询)。
    ++amplitude_checked;
  }

  CHECK(amplitude_checked == 49);
  CHECK(nonzero_phase_instances > 0);
}
