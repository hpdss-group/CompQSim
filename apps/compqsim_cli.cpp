// CompQSim 命令行入口（薄入口，不含模拟逻辑）。
//
// 第一阶段仅提供 --help / --version / --check-config；
// --qasm 与内置电路运行在第二阶段提供。
#include <cstdio>
#include <string>

#include "backend/backend_info.hpp"
#include "compqsim/version.hpp"

namespace {

void print_help() {
  std::printf(
      "CompQSim %s - a compression-centric quantum circuit simulator\n"
      "\n"
      "Usage: compqsim_cli [option]\n"
      "\n"
      "Options (stage 1):\n"
      "  --help           Show this help\n"
      "  --version        Show version\n"
      "  --check-config   Show build info, compiled HIP support, and runtime devices\n"
      "\n"
      "Not yet available (stage 2): --qasm <file>, built-in circuit presets,\n"
      "measurement/probability output.\n",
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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_help();
    return 0;
  }
  const std::string arg = argv[1];
  if (arg == "--help" || arg == "-h") {
    print_help();
    return 0;
  }
  if (arg == "--version") {
    print_version();
    return 0;
  }
  if (arg == "--check-config") {
    print_check_config();
    return 0;
  }
  std::fprintf(stderr,
               "compqsim_cli: unknown option '%s' (stage 1 supports --help, --version, "
               "--check-config)\n",
               arg.c_str());
  return 2;
}
