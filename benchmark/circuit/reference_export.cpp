// Test-side FP64 oracle export; never invokes simulate(), HIP, or a codec.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "compqsim/options.hpp"
#include "compqsim/qasm.hpp"
#include "planner/planner.hpp"
#include "support/reference_sim.hpp"

namespace {
double elapsed_ms(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
}
void append_f64_le(std::vector<unsigned char>& bytes, double value) {
  static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
                "binary reference requires IEEE754 binary64");
  std::uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  for (unsigned i = 0; i < 8; ++i)
    bytes.push_back(static_cast<unsigned char>((bits >> (8 * i)) & 0xffU));
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::string qasm_path, output_path;
    bool plan_only = false;
    for (int i = 1; i < argc; ++i) {
      const std::string flag(argv[i]);
      if (flag == "--plan-only") {
        plan_only = true;
      } else if ((flag == "--qasm" || flag == "--out") && i + 1 < argc) {
        (flag == "--qasm" ? qasm_path : output_path) = argv[++i];
      } else {
        throw std::invalid_argument("usage: compqsim_reference_export --qasm FILE "
                                    "[--plan-only | --out BINARY_FILE]");
      }
    }
    if (qasm_path.empty() || (!plan_only && output_path.empty()) ||
        (plan_only && !output_path.empty()))
      throw std::invalid_argument("specify --qasm and either --plan-only or --out");
    const auto started = std::chrono::steady_clock::now();
    const auto circuit = compqsim::load_qasm2(qasm_path);
    compqsim::test::ref_check_qubits(circuit.num_qubits);
    compqsim::Options options;
    const auto cfg = compqsim::resolve_plan_config(options, circuit.num_qubits);
    const auto plan = compqsim::plan(circuit, options);
    const double preflight_ms = elapsed_ms(started);
    double reference_ms = 0.0, norm_sq = 0.0;
    std::uint64_t bytes_written = 0;
    if (!plan_only) {
      const std::filesystem::path output(output_path);
      const std::filesystem::path temporary(output_path + ".partial");
      if (std::filesystem::exists(output) || std::filesystem::exists(temporary))
        throw std::invalid_argument("reference output or partial file already exists");
      const auto ref_start = std::chrono::steady_clock::now();
      const auto state = compqsim::test::reference_statevector(circuit);
      reference_ms = elapsed_ms(ref_start);
      long double norm = 0.0L;
      std::vector<unsigned char> bytes;
      bytes.reserve(state.size() * 16);
      for (const auto amp : state) {
        if (!std::isfinite(amp.real()) || !std::isfinite(amp.imag()))
          throw std::runtime_error("reference contains nonfinite amplitude");
        norm += static_cast<long double>(amp.real()) * amp.real() +
                static_cast<long double>(amp.imag()) * amp.imag();
        append_f64_le(bytes, amp.real());
        append_f64_le(bytes, amp.imag());
      }
      norm_sq = static_cast<double>(norm);
      if (std::abs(norm - 1.0L) > 1e-9L)
        throw std::runtime_error("independent FP64 reference norm validation failed");
      if (!output.parent_path().empty())
        std::filesystem::create_directories(output.parent_path());
      std::ofstream file(temporary, std::ios::binary | std::ios::out);
      if (!file) throw std::runtime_error("cannot create reference output");
      file.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
      file.close();
      if (!file) throw std::runtime_error("cannot complete reference output");
      std::filesystem::rename(temporary, output);
      bytes_written = bytes.size();
    }
    std::cout << std::setprecision(17)
              << "{\"schema\":\"compqsim.reference/1\",\"num_qubits\":"
              << circuit.num_qubits << ",\"num_ops\":" << circuit.ops.size()
              << ",\"block_qubits\":" << cfg.block_qubits
              << ",\"group_qubits\":" << cfg.group_qubits
              << ",\"stages\":" << plan.stages.size()
              << ",\"global_phase\":" << circuit.global_phase
              << ",\"raw_fp32_bytes\":" << (std::uint64_t{8} << circuit.num_qubits)
              << ",\"reference_bytes\":" << bytes_written
              << ",\"reference_norm_squared\":" << norm_sq
              << ",\"preflight_ms\":" << preflight_ms
              << ",\"reference_ms\":" << reference_ms
              << ",\"stage_spans\":[";
    for (std::size_t i = 0; i < plan.stages.size(); ++i) {
      if (i) std::cout << ',';
      const auto& s = plan.stages[i];
      std::cout << "{\"first_op\":" << s.first_op << ",\"last_op\":"
                << s.last_op << ",\"inner\":[";
      for (std::size_t j = 0; j < s.inner.size(); ++j) {
        if (j) std::cout << ',';
        std::cout << s.inner[j];
      }
      std::cout << "]}";
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "reference export failed: " << error.what() << '\n';
    return 2;
  }
}
