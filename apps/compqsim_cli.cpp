// CompQSim 命令行入口(薄入口,不含模拟逻辑)。
//
// 前端检查(任意构建可用):
//   --qasm <file> --check-circuit   摘要与校验结果
//   --qasm <file> --dump-circuit    摘要 + 规范门序列/barrier/读出映射
//   --help | --version | --check-config
// 分布式执行(需 COMPQSIM_BUILD_HIP=ON + COMPQSIM_WITH_MPI=ON 构建,经
// mpirun 启动;单进程直跑 = singleton np=1):
//   --qasm <file> --simulate [选项]
//     --codec native             CompQSim 原生压缩，默认
//     --fidelity-profile <p>       triangle-aos|triangle-soa|rss-aos|rss-soa
//     --fidelity-budget <budget>       H=1-budget，默认.001；原生要求正预算；精确存储用 --codec raw
//     --block-qubits <b>           持久分块位宽(0 = 默认 min(n,16))
//     --group-qubits <g>           工作集位宽上限(0 = 默认 min(n,22))
//     --window-host-budget-mb <m>  有界组窗口 Host 缓冲预算(0 = 不限)
// QASM 字节仅 rank0 读取并广播;每 rank 一行 [rank R] 摘要,root 打印
// 结果摘要(范数/统计)。
// 退出码:0 成功;2 输入/语法/不支持功能/参数错误;1 意外内部失败。
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include "backend/backend_info.hpp"
#include "compqsim/circuit.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compqsim/qasm.hpp"
#include "compqsim/simulator.hpp"
#include "compqsim/version.hpp"
#include "frontend/circuit_dump.hpp"

#ifdef COMPQSIM_CLI_HAS_DIST
#include "communication/mpi_session.hpp"
#endif

namespace {

void print_help() {
  std::printf(
      "CompQSim %s - a compression-centric quantum circuit simulator\n"
      "\n"
      "Usage:\n"
      "  compqsim_cli --qasm <file> --check-circuit\n"
      "  compqsim_cli --qasm <file> --dump-circuit\n"
      "  compqsim_cli --qasm <file> --simulate [--fidelity-profile <p>]\n"
      "                 [--codec native] [--fidelity-budget <e>] [--block-qubits <b>]\n"
      "                 [--group-qubits <g>] [--window-host-budget-mb <m>]\n"
      "  compqsim_cli --help | --version | --check-config\n"
      "\n"
      "Profiles: triangle-aos, triangle-soa, rss-aos, rss-soa.\n"
      "Defaults: triangle-aos, fidelity budget 0.001; H=1-budget.\n"
      "Codec: native (default).\n"
      "SoA profiles use the planar working layout. The direct-budget path uses AoS.\n"
      "Native requires a positive budget; use --codec raw for exact storage.\n"
      "Retired control/epsilon/RMS/proposal/predictor selectors fail.\n"
      "\n"
      "Simulation runs the distributed execution engine (one rank per\n"
      "device): launch under mpirun; a bare run is a singleton.\n"
      "Requires a build with COMPQSIM_BUILD_HIP=ON and COMPQSIM_WITH_MPI=ON.\n",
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


double parse_number(const std::string& flag, const std::string& value) {
  char* end = nullptr;
  errno = 0;
  const double parsed = std::strtod(value.c_str(), &end);
  if (value.empty() || end != value.c_str() + value.size() || errno == ERANGE ||
      !std::isfinite(parsed)) {
    throw std::invalid_argument("invalid finite number for " + flag + ": " + value);
  }
  return parsed;
}

std::size_t parse_size(const std::string& flag, const std::string& value) {
  char* end = nullptr;
  errno = 0;
  const auto parsed = std::strtoull(value.c_str(), &end, 10);
  if (value.empty() || value[0] == '-' || end != value.c_str() + value.size() ||
      errno == ERANGE || parsed > std::numeric_limits<std::size_t>::max()) {
    throw std::invalid_argument("invalid unsigned integer for " + flag + ": " + value);
  }
  return static_cast<std::size_t>(parsed);
}

compqsim::Options parse_simulate_options(int argc, char** argv) {
  compqsim::Options options;
  bool profile_set = false, budget_set = false, codec_set = false;
  for (int i = 0; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--mode" || flag == "--error-control" ||
        flag == "--hipsz-layout" || flag == "--abs-error-bound" || flag == "--eb" ||
        flag == "--epsilon" || flag == "--rms-tolerance" || flag == "--fidelity-target" ||
        flag == "--h-min" || flag == "--fidelity-proposal" || flag == "--fidelity-layout" ||
        flag == "--fidelity-predictor" || flag == "--fidelity-abs-bound")
      throw std::invalid_argument("retired compression option '" + flag + "'; use --fidelity-profile and --fidelity-budget");
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + flag);
    const std::string value = argv[++i];
    if (flag == "--codec") {
      if (codec_set) throw std::invalid_argument("repeated --codec");
      codec_set = true;
      if (value != "native" && value != "raw")
        throw std::invalid_argument("unknown --codec: " + value);
      options.codec = value;
    } else if (flag == "--fidelity-profile") {
      if (profile_set) throw std::invalid_argument("repeated --fidelity-profile");
      profile_set = true;
      if (value != "triangle-aos" && value != "triangle-soa" && value != "rss-aos" && value != "rss-soa")
        throw std::invalid_argument("unknown --fidelity-profile: " + value);
      options.fidelity_strategy = value.rfind("rss-", 0) == 0
          ? compqsim::FidelityStrategy::kRss : compqsim::FidelityStrategy::kTriangle;
      options.fidelity_layout = value.substr(value.size() - 3) == "soa"
          ? compqsim::FidelityLayout::kPlanar : compqsim::FidelityLayout::kInterleaved;
    } else if (flag == "--fidelity-budget") {
      if (budget_set) throw std::invalid_argument("repeated --fidelity-budget");
      budget_set = true;
      options.fidelity_error_budget = parse_number(flag, value);
    } else if (flag == "--block-qubits") options.block_qubits = parse_size(flag, value);
    else if (flag == "--group-qubits") options.group_qubits = parse_size(flag, value);
    else if (flag == "--window-host-budget-mb") options.window_host_budget_mb = parse_size(flag, value);
    else if (flag == "--template-hints") options.template_hints_path = value;
    else throw std::invalid_argument("unknown simulate option '" + flag + "'");
  }
  options.validate();
  if (options.fidelity_error_budget > 0.0 && !(options.fidelity_target() < 1.0))
    throw std::invalid_argument("positive --fidelity-budget must give representable H below1");
  return options;
}

#ifdef COMPQSIM_CLI_HAS_DIST

// 读 QASM 文本(仅 rank0 读盘),字节广播(跨节点无共享路径假设)。
std::string broadcast_qasm_text(const std::string& path) {
  std::vector<std::byte> bytes;
  std::string input_error;
  const int rank = compqsim::execution_session_info().rank;
  if (rank == 0) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) {
      input_error = "cannot open file";
    } else {
      char buf[4096];
      std::size_t got = 0;
      while ((got = std::fread(buf, 1, sizeof(buf), file)) > 0) {
        const auto* raw = reinterpret_cast<const std::byte*>(buf);
        bytes.insert(bytes.end(), raw, raw + got);
      }
      if (std::ferror(file)) input_error = "cannot read file";
      else if (bytes.empty()) input_error = "empty file";
      std::fclose(file);
    }
  }
  // All ranks take the same error path before any rank broadcasts the QASM.
  const auto* error_data = reinterpret_cast<const std::byte*>(input_error.data());
  std::vector<std::byte> error_bytes(error_data, error_data + input_error.size());
  compqsim::communication::broadcast_bytes(error_bytes, 0);
  if (!error_bytes.empty()) {
    throw compqsim::QasmError(
        compqsim::QasmErrorKind::Io, path, 0, 0,
        std::string(reinterpret_cast<const char*>(error_bytes.data()), error_bytes.size()));
  }
  compqsim::communication::broadcast_bytes(bytes, 0);
  return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

int run_simulate(const std::string& path, const compqsim::Options& options) {
  const int rank = compqsim::execution_session_info().rank;
  const int size = compqsim::execution_session_info().size;
  try {

    const std::string text = broadcast_qasm_text(path);
    const compqsim::Circuit circuit =
        compqsim::parse_qasm2(std::string_view(text), path);
    compqsim::validate_circuit(circuit);

    const bool soa = options.fidelity_layout == compqsim::FidelityLayout::kPlanar;
    const char* profile = options.fidelity_strategy == compqsim::FidelityStrategy::kRss
        ? (soa ? "rss-soa" : "rss-aos") : (soa ? "triangle-soa" : "triangle-aos");
    std::printf("[rank %d/%d] simulating %zu-qubit circuit (profile=%s codec=%s budget=%.17g b=%zu g=%zu)\n",
                rank, size, circuit.num_qubits, profile, options.codec.c_str(), options.fidelity_error_budget,
                options.block_qubits, options.group_qubits);
    std::fflush(stdout);

    // Diagnostic only(CLI 墙钟类计时,见 profile_clock.hpp 三分类):
    // all ranks retain the same collective query obligations.
    const bool timing_dump = std::getenv("COMPQSIM_TIMING") != nullptr;
    const auto t_simulate0 = std::chrono::steady_clock::now();
    compqsim::SimulationResult result = compqsim::simulate(circuit, options);
    const auto t_simulate1 = std::chrono::steady_clock::now();

    // 每 rank 一行摘要;集体查询(norm)全体配对调用,仅 root 打印;
    // 统计已归约缓存,root 单独读取不触发隐式集合。统计未采集(未开
    // COMPQSIM_ENABLE_PROFILING)时明确标记不可用,不以全零
    // 冒充;误差轮次恒有效。
    const auto& stats = result.stats();
    const double norm_value = result.norm();  // 集体调用:所有 rank 配对
    const auto t_norm1 = std::chrono::steady_clock::now();
    if (timing_dump && rank == 0) {
      const auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
      };
      std::printf("timing_segments_ms: simulate=%.1f norm=%.1f\n",
                  ms(t_simulate0, t_simulate1), ms(t_simulate1, t_norm1));
    }
    if (stats.performance_collected) {
      std::printf("[rank %d/%d] done: groups=%llu blocks=%llu fallbacks=%llu\n", rank, size,
                  static_cast<unsigned long long>(stats.groups),
                  static_cast<unsigned long long>(stats.blocks_encoded),
                  static_cast<unsigned long long>(stats.raw_fallbacks));
      if (rank == 0) {
        std::printf("norm: %.12f\n", norm_value);
        std::printf("stats: stages=%llu groups=%llu blocks_encoded=%llu "
                    "encode_raw=%llu encode_lossy=%llu fallbacks=%llu rounds=%zu\n",
                    static_cast<unsigned long long>(stats.stages),
                    static_cast<unsigned long long>(stats.groups),
                    static_cast<unsigned long long>(stats.blocks_encoded),
                    static_cast<unsigned long long>(stats.encode_calls_raw),
                    static_cast<unsigned long long>(stats.encode_calls_lossy),
                    static_cast<unsigned long long>(stats.raw_fallbacks),
                    stats.encode_round_error_bounds.size());
        std::printf("timing_ms: init=%.1f execute=%.1f host_submit=%.1f device=%.1f\n",
                    stats.init_wall_ms, stats.execute_wall_ms, stats.host_submit_ms,
                    stats.device_ms);
      }
    } else {
      std::printf("[rank %d/%d] done: rounds=%zu (performance stats not collected)\n",
                  rank, size, stats.encode_round_error_bounds.size());
      if (rank == 0) {
        std::printf("norm: %.12f\n", norm_value);
      }
    }
    if (rank == 0) {
      std::printf("compression: native_calls=%llu abs_rejections=%llu compress_ms=%.3f "
                  "validation_ms=%.3f decode_ms=%.3f trials=%zu\n",
                  static_cast<unsigned long long>(stats.native_compress_calls),
                  static_cast<unsigned long long>(stats.abs_rejections),
                  stats.codec_compress_ms, stats.codec_validation_ms, stats.codec_decode_ms,
                  stats.compression_trials.size());
      for (const auto& trial : stats.compression_trials) {
        std::printf("compression_trial: stage=%zu attempt=%u accepted=%d exact=%d "
                    "raw_bytes=%llu stored_bytes=%llu relative_l2=%.9g "
                    "certificate_lower=%.12g certificate_upper=%.12g wall_ms=%.3f\n",
                    trial.stage, trial.attempt, trial.accepted, trial.exact,
                    static_cast<unsigned long long>(trial.raw_bytes),
                    static_cast<unsigned long long>(trial.stored_bytes), trial.relative_l2,
                    trial.certificate_lower, trial.certificate_upper, trial.wall_ms);
      }
    }
    std::fflush(stdout);
    return 0;
  } catch (const compqsim::QasmError& error) {
    std::fprintf(stderr, "[rank %d] compqsim_cli: %s\n", rank, error.what());
    return 2;
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "[rank %d] compqsim_cli: %s\n", rank, error.what());
    return 2;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "[rank %d] compqsim_cli: internal error: %s\n", rank, error.what());
    return 1;
  }
}

#endif  // COMPQSIM_CLI_HAS_DIST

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
  if (first == "--check-circuit" || first == "--dump-circuit" || first == "--simulate") {
    std::fprintf(stderr, "compqsim_cli: '%s' requires a preceding --qasm <file>\n",
                 first.c_str());
    return 2;
  }
  if (first != "--qasm") {
    std::fprintf(stderr, "compqsim_cli: unknown option '%s'\n", first.c_str());
    return 2;
  }
  if (argc < 4) {
    std::fprintf(stderr, "compqsim_cli: --qasm requires a file and an action\n");
    return 2;
  }
  const std::string path = argv[2];
  const std::string action = argv[3];

  if (action == "--simulate") {
    compqsim::Options options;
    try {
      options = parse_simulate_options(argc - 4, argv + 4);
    } catch (const std::invalid_argument& error) {
      std::fprintf(stderr, "compqsim_cli: %s\n", error.what());
      return 2;
    }
#ifdef COMPQSIM_CLI_HAS_DIST
    int& argc_ref = argc;
    char**& argv_ref = argv;
    compqsim::initialize_execution_session(argc_ref, argv_ref);
    const int rc = run_simulate(path, options);
    compqsim::finalize_execution_session();
    return rc;
#else
    std::fprintf(stderr, "compqsim_cli: --simulate requires HIP and MPI support\n");
    return 2;
#endif
  }
  if (action != "--check-circuit" && action != "--dump-circuit") {
#ifdef COMPQSIM_CLI_HAS_DIST
    std::fprintf(stderr,
                  "compqsim_cli: unknown action '%s' (expected --check-circuit, "
                  "--dump-circuit or --simulate)\n",
                  action.c_str());
#else
    std::fprintf(stderr,
                  "compqsim_cli: unknown action '%s' (expected --check-circuit or "
                  "--dump-circuit; --simulate requires COMPQSIM_WITH_MPI=ON)\n",
                  action.c_str());
#endif
    return 2;
  }
  if (argc != 4) {
    std::fprintf(stderr,
                 "compqsim_cli: --check-circuit/--dump-circuit do not take extra "
                 "arguments\n");
    return 2;
  }
  return run_qasm(path, action);
}
