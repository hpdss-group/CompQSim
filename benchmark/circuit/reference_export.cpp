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
#include "reference_large.hpp"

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
    std::uint64_t max_state_bytes = compqsim::large_reference::kDefaultMaxStateBytes;
    for (int i = 1; i < argc; ++i) {
      const std::string flag(argv[i]);
      if (flag == "--plan-only") {
        plan_only = true;
      } else if ((flag == "--qasm" || flag == "--out") && i + 1 < argc) {
        (flag == "--qasm" ? qasm_path : output_path) = argv[++i];
      } else if (flag == "--max-state-bytes" && i + 1 < argc) {
        const std::string value(argv[++i]);
        std::size_t used = 0;
        if (value.empty() || value.front() == '-')
          throw std::invalid_argument("--max-state-bytes requires a positive integer");
        max_state_bytes = std::stoull(value, &used);
        if (used != value.size() || max_state_bytes == 0)
          throw std::invalid_argument("--max-state-bytes requires a positive integer");
      } else {
        throw std::invalid_argument("usage: compqsim_reference_export --qasm FILE "
                                    "[--plan-only | --out BINARY_FILE] [--max-state-bytes N]");
      }
    }
    if (qasm_path.empty() || (!plan_only && output_path.empty()) ||
        (plan_only && !output_path.empty()))
      throw std::invalid_argument("specify --qasm and either --plan-only or --out");
    const auto started = std::chrono::steady_clock::now();
    const auto circuit = compqsim::load_qasm2(qasm_path);
    const auto required_state_bytes = compqsim::large_reference::checked_state_bytes(circuit.num_qubits);
    compqsim::Options options;
    const auto cfg = compqsim::resolve_plan_config(options, circuit.num_qubits);
    const auto plan = compqsim::plan(circuit, options, 1);
    const double preflight_ms = elapsed_ms(started);
    double reference_ms = 0.0, norm_sq = 0.0;
    std::uint64_t bytes_written = 0;
    constexpr std::size_t chunk_bytes = std::size_t{1} << 20;
    if (!plan_only) {
      const std::filesystem::path output(output_path);
      const std::filesystem::path temporary(output_path + ".partial");
      if (std::filesystem::exists(output) || std::filesystem::exists(temporary))
        throw std::invalid_argument("reference output or partial file already exists");
      const auto ref_start = std::chrono::steady_clock::now();
      const auto state = compqsim::large_reference::reference_statevector(circuit, max_state_bytes);
      reference_ms = elapsed_ms(ref_start);
      // One FP64 state plus a bounded serialization buffer, including at 32q.
      if (!output.parent_path().empty())
        std::filesystem::create_directories(output.parent_path());
      std::ofstream file(temporary, std::ios::binary | std::ios::out);
      if (!file) throw std::runtime_error("cannot create reference output");
      long double norm = 0.0L;
      std::vector<unsigned char> bytes;
      bytes.reserve(chunk_bytes);
      const auto flush = [&]() {
        if (bytes.empty()) return;
        file.write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
        if (!file) throw std::runtime_error("cannot write reference output chunk");
        bytes_written += bytes.size();
        bytes.clear();
      };
      for (const auto amp : state) {
        if (!std::isfinite(amp.real()) || !std::isfinite(amp.imag()))
          throw std::runtime_error("reference contains nonfinite amplitude");
        norm += static_cast<long double>(amp.real()) * amp.real() +
                static_cast<long double>(amp.imag()) * amp.imag();
        append_f64_le(bytes, amp.real());
        append_f64_le(bytes, amp.imag());
        if (bytes.size() == chunk_bytes) flush();
      }
      flush();
      file.close();
      if (!file) throw std::runtime_error("cannot complete reference output");
      norm_sq = static_cast<double>(norm);
      if (std::abs(norm - 1.0L) > 1e-9L)
        throw std::runtime_error("independent FP64 reference norm validation failed");
      if (bytes_written != required_state_bytes)
        throw std::runtime_error("reference output byte count mismatch");
      std::filesystem::rename(temporary, output);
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
              << ",\"required_state_bytes\":" << required_state_bytes
              << ",\"max_state_bytes\":" << max_state_bytes
              << ",\"io_buffer_bytes\":" << chunk_bytes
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
