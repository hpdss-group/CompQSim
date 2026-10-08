// CompQSim 命令行入口（薄入口，不含模拟逻辑）。
//
// 提供 --help / --version / --check-config 与前端电路检查：
//   --qasm <file> --check-circuit   摘要与校验结果
//   --qasm <file> --dump-circuit    摘要 + 规范门序列/barrier/读出映射
// 退出码：0 成功；2 输入/语法/不支持功能/参数错误；1 意外内部失败。
#include <cstdio>
#include <exception>
#include <string>

#include "backend/backend_info.hpp"
#include "compqsim/circuit.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/qasm.hpp"
#include "compqsim/version.hpp"
#include "frontend/circuit_dump.hpp"

namespace {

void print_help() {
  std::printf(
      "CompQSim %s - a compression-centric quantum circuit simulator\n"
      "\n"
      "Usage:\n"
      "  compqsim_cli --qasm <file> --check-circuit\n"
      "  compqsim_cli --qasm <file> --dump-circuit\n"
      "  compqsim_cli --help | --version | --check-config\n"
      "\n"
      "Circuit inspection is front-end only: parse an OpenQASM 2 subset,\n"
      "validate the circuit and print its canonical representation. No\n"
      "simulation amplitudes or counts are produced (execution is a later\n"
      "stage).\n",
      COMPQSIM_VERSION);
}

void print_version() { std::printf("CompQSim %s\n", COMPQSIM_VERSION); }

void print_check_config() {
  std::printf("CompQSim %s\n", COMPQSIM_VERSION);
  std::printf("compiler: %s %s\n", COMPQSIM_COMPILER_ID, COMPQSIM_COMPILER_VERSION);
  std::printf("hip support compiled: %s\n",
              compqsim::backend::hip_support_compiled() ? "yes" : "no");
  const auto devices = compqsim::backend::query_devices();
  if (devices.empty()) {
    std::printf("devices (runtime query): none (query failed or unavailable)\n");
    return;
  }
  std::printf("devices (runtime query): %zu\n", devices.size());
  for (const auto& device : devices) {
    std::printf("  [%d] %s\n", device.index, device.name.c_str());
  }
}

bool run_sole_option(int argc, char** argv) {
  const std::string option = argv[1];
  if (argc != 2) {
    std::fprintf(stderr, "compqsim_cli: '%s' does not take extra arguments\n", option.c_str());
    return false;
  }
  if (option == "--help" || option == "-h") {
    print_help();
  } else if (option == "--version") {
    print_version();
  } else {
    print_check_config();
  }
  return true;
}

int run_qasm(const std::string& path, const std::string& action) {
  try {
    const compqsim::Circuit circuit = compqsim::load_qasm2(path);
    compqsim::validate_circuit(circuit);
    std::printf("%s", compqsim::frontend::format_circuit_summary(circuit).c_str());
    std::printf("validation: OK\n");
    if (action == "--dump-circuit") {
      std::printf("%s", compqsim::frontend::format_circuit_dump_detail(circuit).c_str());
    }
    return 0;
  } catch (const compqsim::QasmError& error) {
    std::fprintf(stderr, "compqsim_cli: %s\n", error.what());
    return 2;
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "compqsim_cli: invalid circuit: %s\n", error.what());
    return 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "compqsim_cli: internal error: %s\n", error.what());
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_help();
    return 0;
  }
  const std::string first = argv[1];
  if (first == "--help" || first == "-h" || first == "--version" || first == "--check-config") {
    return run_sole_option(argc, argv) ? 0 : 2;
  }
  if (first == "--check-circuit" || first == "--dump-circuit") {
    std::fprintf(stderr, "compqsim_cli: '%s' requires a preceding --qasm <file>\n",
                 first.c_str());
    return 2;
  }
  if (first != "--qasm") {
    std::fprintf(stderr, "compqsim_cli: unknown option '%s'\n", first.c_str());
    return 2;
  }
  if (argc != 4) {
    std::fprintf(stderr,
                 "compqsim_cli: --qasm requires exactly one file and one action "
                 "(--check-circuit or --dump-circuit)\n");
    return 2;
  }
  const std::string path = argv[2];
  const std::string action = argv[3];
  if (action != "--check-circuit" && action != "--dump-circuit") {
    std::fprintf(stderr,
                 "compqsim_cli: unknown action '%s' (expected --check-circuit or "
                 "--dump-circuit)\n",
                 action.c_str());
    return 2;
  }
  return run_qasm(path, action);
}
