// 分节片段:命令行 Args 与严格解析。依赖:JSON 原语段(fmt 等)。
// 由 circuit_bench_impl.hpp 按序包含,不可独立包含。
// ---------------------------------------------------------------------------
// 命令行。
// 必须与 compqsim::Options{}.fidelity_error_budget 默认值一致(helpers 测试断言)。
constexpr double kDefaultFidelityBudget = 1e-3;

struct Args {
  std::string qasm;
  std::string meta;
  compqsim::FidelityLayout fidelity_layout = compqsim::FidelityLayout::kInterleaved;
  compqsim::FidelityStrategy fidelity_strategy = compqsim::FidelityStrategy::kTriangle;
  std::string fidelity_profile = "triangle-aos";
  std::string codec = compqsim::Options{}.codec;
  double fidelity_budget = kDefaultFidelityBudget;
  std::size_t block_qubits = 0;
  std::size_t group_qubits = 0;
  int device_id = -1;
  std::size_t device_budget_mb = 0;
  std::size_t host_budget_mb = 0;
  std::size_t window_budget_mb = 0;
  std::size_t aggregate_blocks = compqsim::Options{}.aggregate_blocks;
  std::uint64_t aggregate_bytes = compqsim::Options{}.aggregate_bytes;
  unsigned warmup = 1;
  unsigned repeats = 5;
  unsigned queries = 0;
  std::string verify = "none";
  std::string state_file;
  std::string state_format = "text";
  double fidelity_min = 0.0;
  double norm_tol = 1e-3;
  std::string label;
  std::string out;

  double fidelity_target() const noexcept { return 1.0 - fidelity_budget; }
};

compqsim::Options make_options(const Args& args) {
  compqsim::Options options;
  options.codec = args.codec;
  options.fidelity_error_budget = args.fidelity_budget;
  options.fidelity_strategy = args.fidelity_strategy;
  options.fidelity_layout = args.fidelity_layout;
  options.block_qubits = args.block_qubits;
  options.group_qubits = args.group_qubits;
  options.device_id = args.device_id;
  options.device_memory_budget_mb = args.device_budget_mb;
  options.host_memory_budget_mb = args.host_budget_mb;
  options.window_host_budget_mb = args.window_budget_mb;
  options.aggregate_blocks = args.aggregate_blocks;
  options.aggregate_bytes = args.aggregate_bytes;
  return options;
}

void print_usage() {
  std::fprintf(stderr,
      "compqsim_circuit_bench - native-codec circuit benchmark\n\n"
      "Usage: compqsim_circuit_bench --qasm <file> [options]\n"
      "       compqsim_circuit_bench --print-compression-config (standalone probe)\n\n"
      "  --fidelity-profile <p> triangle-aos|triangle-soa|rss-aos|rss-soa\n"
      "                         default triangle-aos; direct-budget path uses AoS\n"
      "  --codec native         CompQSim native compression (default)\n"
      "  --fidelity-budget <e>       fidelity budget, 0<=e<1; H=1-e (default .001)\n"
      "  --meta <file>          frozen circuit metadata\n"
      "  --block-qubits <b>     persistent block width (0 = production default)\n"
      "  --group-qubits <g>     working-set width cap (0 = production default)\n"
      "  --device <id>          device id (-1 = auto)\n"
      "  --device-budget-mb <m> device memory budget (0 = default)\n"
      "  --host-budget-mb <m>   host memory budget (0 = no check)\n"
      "  --window-budget-mb <m> window host buffer budget (0 = unlimited)\n"
      "  --aggregate-blocks <k> communication packing threshold (blocks)\n"
      "  --aggregate-bytes <b>  communication packing threshold (bytes)\n"
      "  --warmup <k>           untimed warmup runs (default 1)\n"
      "  --repeats <k>          timed runs (default 5)\n"
      "  --queries <k>          cold/warm/batch query timing\n"
      "  --verify <mode>        none|ref|ref-h|analytic:ghz|analytic:w\n"
      "  --state-file <f>       independent reference statevector\n"
      "  --state-format <mode>  text|binary-fp64\n"
      "  --fidelity-min <f>     optional normalized-F diagnostic threshold\n"
      "  --norm-tol <e>         optional norm diagnostic threshold\n"
      "                         ref-h uses only H=1-budget\n"
      "  --label <s>            experiment label\n"
      "  --out <file>           append JSONL output\n\n"
      "Retired control/mode/epsilon/RMS/proposal/predictor selectors fail.\n"
      "Exit codes: 0 success; 2 config/unsupported; 3 accuracy_failed;\n"
      "execution failures abort MPI (42).\n");
}

bool parse_args(int argc, char** argv, Args& args, std::string& error) {
  bool explicit_profile = false, explicit_budget = false, explicit_codec = false;
  auto fail = [&](const std::string& message) { error = message; return false; };
  // 严格数值解析(与 CLI 共用 core/cli_values):完整消费 + 范围;浮点另查
  // 有限性。未检 strtoull/strtod 会把 "abc" 静默变 0、"-1" 变巨值,都是
  // 基准静默误配置,故所有数值选项统一走这里,失败报选项名。
  auto unsigned_value = [&](const std::string& flag, const std::string& value,
                            auto& field) -> bool {
    if (compqsim::cli_parse::try_parse_unsigned_as(value, field)) return true;
    error = "invalid unsigned value for " + flag + ": '" + value + "'";
    return false;
  };
  auto finite_value = [&](const std::string& flag, const std::string& value,
                          double& field) -> bool {
    if (compqsim::cli_parse::try_parse_finite_number(value, field)) return true;
    error = "invalid finite number for " + flag + ": '" + value + "'";
    return false;
  };
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (compqsim::cli_parse::is_retired_compression_option(flag) ||
        flag == "--fidelity-search" || flag.rfind("--pfpl-dither", 0) == 0 ||
        flag.rfind("--fidelity-rms-", 0) == 0 || flag == "--fidelity-gate-budget" ||
        flag == "--fidelity-plane-tolerances")
      return fail("retired compression option '" + flag + "'; use --fidelity-profile and --fidelity-budget");
    if (i + 1 >= argc) return fail("missing value for " + flag);
    const std::string value = argv[++i];
    if (flag == "--qasm") args.qasm = value;
    else if (flag == "--meta") args.meta = value;
    else if (flag == "--codec") {
      if (explicit_codec) return fail("repeated --codec");
      explicit_codec = true;
      if (value != "native")
        return fail("unknown --codec '" + value + "'");
      args.codec = value;
    } else if (flag == "--fidelity-profile") {
      if (explicit_profile) return fail("repeated --fidelity-profile");
      explicit_profile = true;
      if (value != "triangle-aos" && value != "triangle-soa" &&
          value != "rss-aos" && value != "rss-soa")
        return fail("unknown --fidelity-profile '" + value + "'");
      args.fidelity_profile = value;
    } else if (flag == "--fidelity-budget") {
      if (explicit_budget) return fail("repeated --fidelity-budget");
      explicit_budget = true;
      if (!finite_value(flag, value, args.fidelity_budget)) return false;
    } else if (flag == "--block-qubits") {
      if (!unsigned_value(flag, value, args.block_qubits)) return false;
    } else if (flag == "--group-qubits") {
      if (!unsigned_value(flag, value, args.group_qubits)) return false;
    } else if (flag == "--device") {
      long long device = 0;
      if (!compqsim::cli_parse::try_parse_signed(value, device) ||
          device < std::numeric_limits<int>::min() ||
          device > std::numeric_limits<int>::max())
        return fail("invalid device id for --device: '" + value + "'");
      args.device_id = static_cast<int>(device);
    } else if (flag == "--device-budget-mb") {
      if (!unsigned_value(flag, value, args.device_budget_mb)) return false;
    } else if (flag == "--host-budget-mb") {
      if (!unsigned_value(flag, value, args.host_budget_mb)) return false;
    } else if (flag == "--window-budget-mb") {
      if (!unsigned_value(flag, value, args.window_budget_mb)) return false;
    } else if (flag == "--aggregate-blocks") {
      if (!unsigned_value(flag, value, args.aggregate_blocks)) return false;
    } else if (flag == "--aggregate-bytes") {
      if (!unsigned_value(flag, value, args.aggregate_bytes)) return false;
    } else if (flag == "--warmup") {
      if (!unsigned_value(flag, value, args.warmup)) return false;
    } else if (flag == "--repeats") {
      if (!unsigned_value(flag, value, args.repeats)) return false;
    } else if (flag == "--queries") {
      if (!unsigned_value(flag, value, args.queries)) return false;
    } else if (flag == "--verify") args.verify = value;
    else if (flag == "--state-file") args.state_file = value;
    else if (flag == "--state-format") args.state_format = value;
    else if (flag == "--fidelity-min") {
      if (!finite_value(flag, value, args.fidelity_min)) return false;
    } else if (flag == "--norm-tol") {
      if (!finite_value(flag, value, args.norm_tol)) return false;
    }
    else if (flag == "--label") args.label = value;
    else if (flag == "--out") args.out = value;
    else return fail("unknown option '" + flag + "'");
  }
  if (args.qasm.empty()) return fail("--qasm is required");
  if (!(args.fidelity_budget >= 0.0 && args.fidelity_budget < 1.0) ||
      (args.fidelity_budget > 0.0 && !(args.fidelity_target() < 1.0)))
    return fail("--fidelity-budget must be in [0,1); a positive budget must give representable H below 1");
  if (!(args.fidelity_min >= 0.0 && args.fidelity_min <= 1.0))
    return fail("--fidelity-min must be in [0,1]");
  if (!(args.norm_tol >= 0.0))
    return fail("--norm-tol must be >= 0");
  if (!compqsim::cli_parse::fidelity_profile_from_name(
          args.fidelity_profile, args.fidelity_strategy, args.fidelity_layout))
    return fail("unknown --fidelity-profile '" + args.fidelity_profile + "'");
  try { make_options(args).validate(); }
  catch (const std::invalid_argument& e) { return fail(e.what()); }
  if (args.verify != "none" && args.verify != "ref" && args.verify != "ref-h" &&
      args.verify != "analytic:ghz" && args.verify != "analytic:w")
    return fail("unknown --verify '" + args.verify + "'; H requires a reference or analytic verifier");
  if (args.repeats < 1) return fail("--repeats must be >= 1");
  if (args.state_format != "text" && args.state_format != "binary-fp64")
    return fail("--state-format must be text or binary-fp64");
  if (args.warmup > std::numeric_limits<unsigned>::max() - args.repeats)
    return fail("warmup + repeats overflow");
  return true;
}

