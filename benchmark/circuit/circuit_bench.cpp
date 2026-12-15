// 电路级端到端基准入口：实现见 circuit_bench_impl.hpp（测试目标直接
// 包含该头文件 exercise 内部 helper），本文件仅保留 main 编排。
#include "circuit_bench_impl.hpp"

int main(int argc, char** argv) {
  using namespace compqsim_bench;
  // Independent probe command: handled before any --qasm-requiring argument
  // validation, session initialization or backend linking, so the driver can
  // freeze the effective compression configuration without starting MPI/HIP.
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--print-compression-config") {
      const auto description =
          compqsim::compression::describe_compression_environment();
      if (!description.ok) {
        std::fprintf(stderr, "circuit_bench: %s\n", description.error.c_str());
        return 2;
      }
      std::puts(compression_config_json(description).c_str());
      return 0;
    }
  }
  Args args;
  std::string parse_error;
  if (!parse_args(argc, argv, args, parse_error)) {
    std::fprintf(stderr, "circuit_bench: %s\n\n", parse_error.c_str());
    print_usage();
    return 2;
  }
  force_backend_link();
  // env 配置在进程启动点一次捕获;全部记录嵌入同一份,不再记录时重读。
  const std::string compression_config =
      compression_config_json(compqsim::compression::describe_compression_environment());

  // ---- 会话初始化(单独计时,不计入 simulate)----
  int& argc_ref = argc;
  char**& argv_ref = argv;
  const auto t_session0 = std::chrono::steady_clock::now();
  compqsim::initialize_execution_session(argc_ref, argv_ref);
  const double session_init_ms = steady_ms_since(t_session0);
  const compqsim::ExecutionSessionInfo session = compqsim::execution_session_info();
  const int rank = session.rank;

  std::vector<std::pair<std::string, std::string>> meta;
  std::string qasm_sha;
  std::uint64_t qasm_bytes = 0;
  std::vector<std::byte> qasm_vec;
  std::vector<std::byte> ref_state_text;
  const bool uses_reference = args.verify == "ref" || args.verify == "ref-h";
  // Stream/file failures are local only in a single-rank session. Multi-rank
  // verification consumes the same reference bytes broadcast below.
  const bool stream_reference = uses_reference && args.state_format == "binary-fp64" &&
                                session.size == 1;

  // 统一失败出口:输入/解析/配置类错误各 rank 一致到达;rank 0 落盘记录。
  // 不能用于执行中途(此时可能已破坏集合对齐)—— 那类失败走 MPI_Abort。
  auto fail_uniform = [&](const std::string& status, const std::string& detail) -> int {
    if (rank == 0) {
      RecordCtx ctx{args, session, meta,       qasm_sha, qasm_bytes, nullptr, nullptr,
                    session_init_ms, 0.0,       0.0,      nullptr,   nullptr,  nullptr,
                    0,               0};
      ctx.compression_config = compression_config;
      const std::string json = build_record(ctx, status, detail);
      std::puts(json.c_str());
      std::fflush(stdout);
      if (!args.out.empty()) {
        append_record(args, json);
      }
    }
    compqsim::finalize_execution_session();
    return 2;
  };

  // ---- 输入获取:rank 0 读盘,先广播成败握手(失败全体一致退出,
  // 不让其余 rank 悬挂在后续广播)。----
  {
    std::string input_error;
    if (rank == 0) {
      std::string err;
      if (!read_file_bytes(args.qasm, qasm_vec, err)) {
        input_error = args.qasm + ": " + err;
      } else {
        qasm_sha = Sha256::hex_of(qasm_vec);
        qasm_bytes = qasm_vec.size();
        std::vector<std::byte> meta_bytes;
        if (!args.meta.empty()) {
          if (!read_file_bytes(args.meta, meta_bytes, err)) {
            input_error = args.meta + ": " + err;
          } else {
            meta = parse_meta_text(std::string_view(
                reinterpret_cast<const char*>(meta_bytes.data()), meta_bytes.size()));
            // 冻结身份核对:meta 声明的 sha 与实际不一致 = 配置错误。
            if (const std::string* expect = meta_get(meta, "qasm_sha256");
                expect != nullptr && *expect != qasm_sha) {
              input_error =
                  "meta qasm_sha256 mismatch: meta=" + *expect + " actual=" + qasm_sha;
            }
          }
        }
        if (input_error.empty() && uses_reference) {
          if (args.state_file.empty()) {
            input_error = "--verify ref/ref-h requires --state-file";
          } else if (!stream_reference) {
            std::error_code file_error;
            const auto extent = std::filesystem::file_size(args.state_file, file_error);
            if (file_error) {
              input_error = args.state_file + ": cannot determine reference size";
            } else if (extent >
                       (std::uint64_t{args.state_format == "binary-fp64" ? 4u : 3u} << 30)) {
              input_error = "in-memory reference exceeds binary 4 GiB or text 3 GiB limit";
            } else if (session.size > 1 && extent >
                       std::uint64_t(std::numeric_limits<int>::max())) {
              input_error = "reference larger than MPI count limit requires one rank";
            } else if (!read_file_bytes(args.state_file, ref_state_text, err)) {
              input_error = args.state_file + ": " + err;
            }
          }
        }
      }
    }
    std::vector<std::byte> handshake(1);
    handshake[0] = static_cast<std::byte>(input_error.empty() ? 0 : 1);
    compqsim::communication::broadcast_bytes(handshake, 0);
    if (handshake[0] != static_cast<std::byte>(0)) {
      std::vector<std::byte> err_bytes;
      if (rank == 0) {
        err_bytes.resize(input_error.size());
        if (!input_error.empty()) {
          std::memcpy(err_bytes.data(), input_error.data(), input_error.size());
        }
      }
      compqsim::communication::broadcast_bytes(err_bytes, 0);
      const std::string msg(reinterpret_cast<const char*>(err_bytes.data()),
                            err_bytes.size());
      return fail_uniform("config_error", "input: " + msg);
    }
    const auto t_b0 = std::chrono::steady_clock::now();
    compqsim::communication::broadcast_bytes(qasm_vec, 0);
    // The frozen broadcast API has an int count. A singleton already owns
    // every reference byte; do not truncate a 4 GiB buffer through that API.
    if (uses_reference && session.size > 1) {
      compqsim::communication::broadcast_bytes(ref_state_text, 0);
    }
    const double broadcast_ms = steady_ms_since(t_b0);
    if (rank == 0) {
      std::fprintf(stderr,
                   "[circuit_bench] qasm=%s sha256=%s bytes=%llu broadcast=%.1fms\n",
                   args.qasm.c_str(), qasm_sha.c_str(),
                   static_cast<unsigned long long>(qasm_bytes), broadcast_ms);
    }

    // ---- 解析与静态校验(各 rank 对同一字节流独立进行,确定性一致)----
    compqsim::Circuit circuit;
    const auto t_p0 = std::chrono::steady_clock::now();
    try {
      circuit = compqsim::parse_qasm2(
          std::string_view(reinterpret_cast<const char*>(qasm_vec.data()), qasm_vec.size()),
          args.qasm);
      compqsim::validate_circuit(circuit);
    } catch (const compqsim::QasmError& e) {
      return fail_uniform(e.kind() == compqsim::QasmErrorKind::Unsupported ? "unsupported"
                                                                           : "config_error",
                          std::string("qasm: ") + e.what());
    } catch (const std::invalid_argument& e) {
      return fail_uniform("config_error", std::string("circuit: ") + e.what());
    }
    const double parse_ms = steady_ms_since(t_p0);
    const std::size_t n = circuit.num_qubits;
    // Keep the production plan defaults and the original budget double. The
    // runtime derives its ABS seed from the budget and circuit amplitudes.
    compqsim::Options options = make_options(args);
    compqsim::PlanConfig resolved;
    try {
      options.validate();
      resolved = compqsim::resolve_plan_config(options, n);
    } catch (const std::invalid_argument& e) {
      return fail_uniform("config_error", std::string("options: ") + e.what());
    }
    const std::size_t effective_b = resolved.block_qubits;
    const std::size_t effective_g = resolved.group_qubits;
    if (uses_reference && (n > 32 ||
        (n > 24 && (args.state_format != "binary-fp64" || session.size != 1)))) {
      return fail_uniform("config_error",
                          "full reference requires <=32q; above 24q use streamed binary-fp64 and one rank");
    }

    std::vector<std::complex<double>> reference;
    std::string reference_sha;
    const auto ref_parse_start = std::chrono::steady_clock::now();
    if (uses_reference) {
      try {
        if (stream_reference) {
          reference_sha = inspect_binary_reference(args.state_file, n);
        } else {
          reference = parse_reference(ref_state_text, n, args.state_format);
          reference_sha = Sha256::hex_of(ref_state_text);
        }
      } catch (const std::invalid_argument& e) {
        return fail_uniform("config_error", std::string("reference: ") + e.what());
      }
    }
    const double reference_parse_ms = uses_reference ? steady_ms_since(ref_parse_start) : 0.0;
    std::vector<std::byte>().swap(ref_state_text);
    auto verify_one = [&](compqsim::SimulationResult& result) {
      VerifyResult verification;
      if (uses_reference) {
        verification = stream_reference
            ? verify_ref_binary(result, n, args.state_file, reference_sha, args.fidelity_min, args.norm_tol,
                                args.verify == "ref-h", args.fidelity_target())
            : verify_ref(result, n, reference, args.fidelity_min, args.norm_tol,
                         args.verify == "ref-h", args.fidelity_target());
      } else if (args.verify == "analytic:ghz" || args.verify == "analytic:w") {
        verification = verify_analytic(result, n, args.verify == "analytic:ghz",
                                       args.fidelity_min, args.norm_tol);
      } else {
        verification.mode = "none";
        verification.passed = true;
      }
      if (args.verify != "none" && args.verify != "ref-h")
        enforce_h_target(verification, options.fidelity_target());
      return verification;
    };

    if (rank == 0) {
      std::fprintf(stderr,
                   "[circuit_bench] profile=%s n=%zu ops=%zu b=%zu g=%zu "
                   "budget=%s warmup=%u repeats=%u verify=%s\n",
                   args.fidelity_profile.c_str(), n, circuit.ops.size(), effective_b, effective_g,
                   fmt_g(args.fidelity_budget).c_str(), args.warmup, args.repeats, args.verify.c_str());
    }

    // ---- 计时循环:新鲜初态;barrier 对齐;每轮墙钟取全局 max。----
    std::vector<RepRecord> reps;
    std::vector<RunDiag> run_diags;
    compqsim::RunStats last_stats;
    bool have_stats = false;
    VerifyResult verify_result;
    QueryTimings query_timings;
    bool accuracy_ok = true;
    std::string accuracy_failures;
    const unsigned total_runs = args.warmup + args.repeats;
    for (unsigned r = 0; r < total_runs; ++r) {
      compqsim::communication::session_barrier();  // 全体对齐后起表
      const compqsim::memory::DeviceMeters m0 =
          compqsim::memory::MemoryManager::instance().device_meters(-1);
      const auto t0 = std::chrono::steady_clock::now();
      compqsim::SimulationResult result;
      try {
        result = compqsim::simulate(circuit, options);
      } catch (const compqsim::UniformConfigError& error) {
        // Coordinated startup/config failures (e.g. context memory demand
        // above the configured budget) reach every rank identically and can
        // use the uniform failure exit instead of terminating the process.
        return fail_uniform("config_error", std::string("simulate: ") + error.what());
      }
      const double local_wall = steady_ms_since(t0);
      double wall = local_wall;
      compqsim::communication::allreduce_max_f64_span(&wall, 1);
      const compqsim::memory::DeviceMeters m1 =
          compqsim::memory::MemoryManager::instance().device_meters(-1);
      const bool collected = result.stats().performance_collected;
      const bool is_last = (r + 1 == total_runs);
      // Snapshot native work before queries. Everything below is outside the
      // simulate() timer and cannot affect its compression decisions.
      const compqsim::RunStats native_stats = result.stats();
      const compqsim::StorageSummary storage = result.storage_summary();
      if (is_last && args.queries > 0)
        query_timings = time_queries(result, n, effective_b, args.queries);
      const VerifyResult verification = verify_one(result);
      if (r >= args.warmup) {
        RepRecord rec;
        rec.wall_ms = wall;
        rec.has_stats = collected;
        rec.storage = storage;
        rec.codec_stats = native_stats;
        rec.verification = verification;
        if (verification.evaluated && !verification.passed) {
          accuracy_ok = false;
          if (!accuracy_failures.empty()) accuracy_failures += "; ";
          accuracy_failures += "rep " + std::to_string(r - args.warmup) + ": " + verification.fail_reason;
        }
        if (collected) {
          rec.host_submit_ms = result.stats().host_submit_ms;
          rec.device_ms = result.stats().device_ms;
          rec.init_ms = result.stats().init_wall_ms;
          rec.execute_ms = result.stats().execute_wall_ms;
        }
        reps.push_back(rec);
      }
      {
        RunDiag diag;
        diag.warmup = r < args.warmup;
        diag.wall_ms = local_wall;
        diag.oom_events = m1.oom_events - m0.oom_events;
        diag.oom_recovered = m1.oom_recovered - m0.oom_recovered;
        diag.oom_spilled = m1.oom_spilled - m0.oom_spilled;
        diag.device_spills = m1.device_spills - m0.device_spills;
        diag.device_spilled_bytes = m1.device_spilled_bytes - m0.device_spilled_bytes;
        diag.device_pool_allocs = m1.device_pool_allocs - m0.device_pool_allocs;
        diag.device_reuse_hits = m1.device_reuse_hits - m0.device_reuse_hits;
        diag.device_retained_now_bytes = m1.device_retained_now_bytes;
        diag.device_retained_watermark_bytes = m1.device_retained_peak_bytes;
        run_diags.push_back(diag);
      }
      if (is_last) {
        last_stats = native_stats;
        verify_result = verification;
        have_stats = true;
      }
      // 每轮 result 在循环尾析构，位于 simulate 计时区间之外。
      if (rank == 0) {
        std::fprintf(stderr, "[circuit_bench] run %u/%u%s wall=%.1fms%s\n", r + 1, total_runs,
                     r < args.warmup ? " (warmup)" : "", wall, collected ? "" : " [stats off]");
        if (verification.evaluated) {
          const double g = verification.overlap_abs;
          std::fprintf(stderr, "[circuit_bench] verification=%s H=%s%s\n",
                       verification.passed ? "PASS" : "FAIL",
                       g >= 0.0 ? fmt_g(1.0 - std::abs(g * g - 1.0)).c_str() : "unavailable",
                       verification.fail_reason.empty() ? "" : (" " + verification.fail_reason).c_str());
        }
      }
    }

    // ---- 每 rank 本地诊断(独立文件;<out>.rank<r>,全体 rank 各写一行;
    // 与 rank0 主记录的全局归约值分工,见 RunDiag 注释)。----
    if (!args.out.empty()) {
      std::string diag = "{";
      diag += "\"label\":" + json_quoted(args.label);
      diag += ",\"fidelity_profile\":" + json_quoted(args.fidelity_profile);
      diag += ",\"rank\":" + std::to_string(session.rank);
      diag += ",\"local_rank\":" + std::to_string(session.local_rank);
      diag += ",\"runs\":[";
      for (std::size_t i = 0; i < run_diags.size(); ++i) {
        const RunDiag& d = run_diags[i];
        diag += std::string(i > 0 ? "," : "") + "{\"i\":" + std::to_string(i) +
                ",\"warmup\":" + (d.warmup ? "true" : "false") +
                ",\"local_wall_ms\":" + fmt_g(d.wall_ms) +
                ",\"oom_events\":" + std::to_string(d.oom_events) +
                ",\"oom_recovered\":" + std::to_string(d.oom_recovered) +
                ",\"oom_spilled\":" + std::to_string(d.oom_spilled) +
                ",\"device_spills\":" + std::to_string(d.device_spills) +
                ",\"device_spilled_bytes\":" + std::to_string(d.device_spilled_bytes) +
                ",\"device_pool_allocs\":" + std::to_string(d.device_pool_allocs) +
                ",\"device_reuse_hits\":" + std::to_string(d.device_reuse_hits) +
                ",\"device_retained_now_bytes\":" +
                std::to_string(d.device_retained_now_bytes) +
                ",\"device_retained_watermark_bytes\":" +
                std::to_string(d.device_retained_watermark_bytes) + "}";
      }
      diag += "]}";
      const std::string path = args.out + ".rank" + std::to_string(session.rank);
      if (std::FILE* f = std::fopen(path.c_str(), "a")) {
        std::fputs(diag.c_str(), f);
        std::fputc('\n', f);
        std::fclose(f);
      } else {
        std::fprintf(stderr,
                     "[circuit_bench] rank %d: cannot open rank diag %s (skipped)\n",
                     session.rank, path.c_str());
      }
    }

    // Every timed repetition participates in the final status, not only the last.
    if (!accuracy_ok) {
      verify_result.passed = false;
      verify_result.fail_reason = accuracy_failures;
    }
    const std::string status = accuracy_ok ? "success" : "accuracy_failed";
    if (rank == 0) {
      RecordCtx ctx{args,
                    session,
                    meta,
                    qasm_sha,
                    qasm_bytes,
                    &circuit,
                    &reps,
                    session_init_ms,
                    parse_ms,
                    broadcast_ms,
                    args.queries > 0 ? &query_timings : nullptr,
                    args.verify == "none" ? nullptr : &verify_result,
                    have_stats ? &last_stats : nullptr,
                    effective_b,
                    effective_g,
                    reference_sha,
                    reference_parse_ms};
      ctx.compression_config = compression_config;
      const std::string json = build_record(ctx, status, verify_result.fail_reason);
      std::puts(json.c_str());
      std::fflush(stdout);
      if (!args.out.empty()) {
        append_record(args, json);
      }
      const double median = [&] {
        std::vector<double> walls;
        for (const RepRecord& r : reps) {
          walls.push_back(r.wall_ms);
        }
        std::sort(walls.begin(), walls.end());
        return walls.empty() ? 0.0 : (walls.size() % 2 == 1
                                          ? walls[walls.size() / 2]
                                          : 0.5 * (walls[walls.size() / 2 - 1] +
                                                   walls[walls.size() / 2]));
      }();
      std::fprintf(stderr,
                   "[circuit_bench] DONE status=%s median=%.1fms reps=%zu verify=%s "
                   "norm=%s fidelity=%s\n",
                   status.c_str(), median, reps.size(), args.verify.c_str(),
                   verify_result.norm >= 0.0 ? fmt_g(verify_result.norm).c_str() : "-",
                   verify_result.fidelity >= 0.0 ? fmt_g(verify_result.fidelity).c_str() : "-");
    }

    compqsim::finalize_execution_session();
    return accuracy_ok ? 0 : 3;
  }
}
