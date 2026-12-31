// 分节片段:验证/存储/配置等 JSONL 分节拼装、整行记录与文件落盘、运行驱动。
// 由 circuit_bench_impl.hpp 按序包含,不可独立包含。
// ---------------------------------------------------------------------------
// JSONL 记录(单对象;分节拼装)。
std::string verification_json(const VerifyResult& v) {
  return json_section([&](JsonFields& f) {
      f.str("mode", v.mode);
      f.boolean("ran", v.ran);
      f.boolean("evaluated", v.evaluated);
      f.boolean("passed", v.passed);
      if (!v.fail_reason.empty()) {
        f.str("fail_reason", v.fail_reason);
      }
      f.num("wall_ms", v.wall_ms);
      if (v.mode == "ref-h") {
        f.str("criterion", "H only; no normalized fidelity or norm threshold");
        if (v.norm >= 0.0 && std::isfinite(v.norm)) f.num("norm", v.norm);
        else f.null("norm");
        if (v.ref_norm >= 0.0 && std::isfinite(v.ref_norm)) f.num("ref_norm", v.ref_norm);
        else f.null("ref_norm");
        if (v.overlap_abs >= 0.0 && std::isfinite(v.overlap_abs)) {
          f.num("overlap_abs", v.overlap_abs);
          f.num("phase", v.phase);
        } else {
          f.null("overlap_abs");
          f.null("phase");
        }
        if (v.overlap_abs >= 0.0 && std::isfinite(v.overlap_abs))
          f.num("H", 1.0 - std::abs(v.overlap_abs * v.overlap_abs - 1.0));
        else f.null("H");
        return;
      }
      if (v.norm >= 0.0) {
        f.num("norm", v.norm);
      } else {
        f.null("norm");
      }
      if (v.fidelity >= 0.0) {
        f.num("fidelity", v.fidelity);
        f.num("F", v.fidelity);
        f.num("G", v.overlap_abs);
        f.num("H", 1.0 - std::abs(v.overlap_abs * v.overlap_abs - 1.0));
        f.num("l2_phase_aligned", v.l2_phase_aligned);
        f.num("overlap_abs", v.overlap_abs);
        f.num("phase", v.phase);
        f.num("ref_norm", v.ref_norm);
      } else {
        f.null("fidelity");
        f.null("F");
        f.null("G");
        f.null("H");
      }
  });
}

std::string storage_json(const compqsim::StorageSummary& s) {
  return json_section([&](JsonFields& f) {
    f.u64("raw_state_bytes", s.raw_state_bytes);
    f.u64("payload_bytes", s.payload_bytes);
    f.u64("serialized_state_bytes", s.serialized_state_bytes);
    f.u64("state_metadata_bytes", s.state_metadata_bytes);
    f.num("reconstruction_gain", s.reconstruction_gain);
    f.u64("block_count", s.block_count);
    f.u64("raw_blocks", s.raw_blocks);
    f.u64("zero_blocks", s.zero_blocks);
    f.u64("generic_blocks", s.generic_blocks);
    f.u64("template_blocks", s.template_blocks);
    f.u64("real_blocks", s.real_blocks);
    f.u64("alias_blocks", s.alias_blocks);
    f.str("scope", "final complete state; block envelopes plus payload plus global state metadata; no message framing or capacity");
  });
}

std::string codec_work_json(const compqsim::RunStats& st) {
  return json_section([&](JsonFields& f) {
    f.u64("encode_rounds", st.encode_round_error_bounds.size());
    f.u64("native_compress_calls", st.native_compress_calls);
    f.u64("native_planes_attempted", st.native_planes);
    f.u64("native_batched_encode_streams", st.native_batched_encode_streams);
    f.u64("native_batched_reload_streams", st.native_batched_reload_streams);
    f.u64("native_batched_scan_blocks", st.native_batched_scan_blocks);
    f.u64("native_batched_quality_blocks", st.native_batched_quality_blocks);
    f.u64("aliases_committed", st.aliases_committed);
    f.u64("transfer_payload_bytes", st.transfer_payload_bytes);
    f.u64("group_qubit_limit", st.group_qubit_limit);
    f.u64("alias_owner_cache_hits", st.alias_owner_cache_hits);
    f.u64("native_batch_capacity_blocks", st.native_batch_capacity_blocks);
    f.u64("native_max_submitted_batch_blocks", st.native_max_submitted_batch_blocks);
    f.u64("attempted_groups", st.attempted_groups);
    f.u64("abs_rejections", st.abs_rejections);
    std::uint64_t exact = 0;
    std::uint64_t exact_fallback = 0;
    for (const auto& trial : st.compression_trials) {
      exact += trial.exact;
      exact_fallback += trial.exact_fallback;
    }
    // 成功运行的 trials 只含已接受阶段(拒绝走协议失败中止,无从记录);
    // 故不伪造 rejected_trials:候选包级拒绝计 abs_rejections(上方),
    // 证书不可构造转精确在此按真实事件(exact_fallback 标记)计数。
    f.u64("exact_fallback_trials", exact_fallback);
    f.u64("accepted_exact_trials", exact);
    f.num("compress_ms", st.codec_compress_ms);
    f.num("validation_ms", st.codec_validation_ms);
    f.num("decode_ms", st.codec_decode_ms);
    f.num("prepare_ms", st.codec_prepare_ms);
  });
}

double stage_compression_ratio_mean(const compqsim::RunStats& stats) {
  if (stats.stage_storage.empty()) return std::numeric_limits<double>::quiet_NaN();
  long double reciprocal_sum = 0;
  for (const auto& stage : stats.stage_storage) {
    if (stage.raw_bytes == 0 || stage.stored_bytes == 0)
      return std::numeric_limits<double>::quiet_NaN();
    reciprocal_sum += static_cast<long double>(stage.stored_bytes) / stage.raw_bytes;
  }
  return static_cast<double>(stats.stage_storage.size() / reciprocal_sum);
}

void stage_storage_fields(JsonFields& fields, const compqsim::RunStats& stats) {
  std::string stages = "[";
  for (std::size_t i = 0; i < stats.stage_storage.size(); ++i) {
    if (i) stages += ',';
    const auto& stage = stats.stage_storage[i];
    stages += json_section([&](JsonFields& item) {
      item.u64("stage", stage.stage);
      item.u64("raw_bytes", stage.raw_bytes);
      item.u64("stored_bytes", stage.stored_bytes);
      if (stage.raw_bytes && stage.stored_bytes)
        item.num("compression_ratio", static_cast<double>(stage.raw_bytes) / stage.stored_bytes);
      else item.null("compression_ratio");
    });
  }
  stages += ']';
  fields.raw("stage_storage", stages);
  fields.str("stage_compression_ratio_mean_method", "harmonic");
  const double mean = stage_compression_ratio_mean(stats);
  if (std::isfinite(mean)) fields.num("stage_compression_ratio_mean", mean);
  else fields.null("stage_compression_ratio_mean");
}

std::string compression_trials_json(const compqsim::RunStats& st) {
  std::string trials = "[";
  for (std::size_t i = 0; i < st.compression_trials.size(); ++i) {
    if (i) trials += ",";
    const auto& trial = st.compression_trials[i];
    trials += json_section([&](JsonFields& t) {
      t.u64("stage", trial.stage);
      t.boolean("exact", trial.exact);
      t.boolean("exact_fallback", trial.exact_fallback);
      t.num("tau", trial.tau);
      t.num("relative_l2", trial.relative_l2);
      t.num("angle", trial.angle);
      t.num("log_norm", trial.log_norm);
      t.boolean("norm_gain_active", trial.norm_gain_active);
      t.num("input_reconstruction_gain", trial.input_reconstruction_gain);
      t.num("cumulative_log_norm_lower", trial.cumulative_log_norm_lower);
      t.num("cumulative_log_norm_upper", trial.cumulative_log_norm_upper);
      t.num("reconstruction_gain", trial.reconstruction_gain);
      t.u64("state_metadata_bytes", trial.state_metadata_bytes);
      t.num("unscaled_angle", trial.unscaled_angle);
      t.num("unscaled_log_norm", trial.unscaled_log_norm);
      t.num("unscaled_relative_l2", trial.unscaled_relative_l2);
      t.num("norm_gain_alpha_roundoff", trial.norm_gain_alpha_roundoff);
      t.num("norm_gain_log_norm_lower", trial.norm_gain_log_norm_lower);
      t.num("norm_gain_log_norm_upper", trial.norm_gain_log_norm_upper);
      t.num("norm_gain_relative_l2_upper", trial.norm_gain_relative_l2_upper);
      t.num("certificate_lower", trial.certificate_lower);
      t.num("certificate_upper", trial.certificate_upper);
      t.u64("raw_bytes", trial.raw_bytes);
      t.u64("stored_bytes", trial.stored_bytes);
      t.u64("native_compress_calls", trial.native_compress_calls);
      t.u64("native_planes", trial.native_planes);
      t.u64("native_encode_streams", trial.native_encode_streams);
      t.num("gate_log_norm_ratio", trial.gate_log_norm_ratio);
      t.num("codec_log_norm_ratio", trial.codec_log_norm_ratio);
      t.num("wall_ms", trial.wall_ms);
      t.num("compression_ms", trial.compression_ms);
      t.num("validation_ms", trial.validation_ms);
    });
  }
  trials += "]";
  return trials;
}

struct RecordCtx {
  const Args& args;
  const compqsim::ExecutionSessionInfo& session;
  const std::vector<std::pair<std::string, std::string>>& meta;
  std::string qasm_sha;
  std::uint64_t qasm_bytes = 0;
  const compqsim::Circuit* circuit = nullptr;
  const std::vector<RepRecord>* reps = nullptr;
  double session_init_ms = 0.0;
  double parse_ms = 0.0;
  double broadcast_ms = 0.0;
  const QueryTimings* queries = nullptr;
  const VerifyResult* verify = nullptr;
  const compqsim::RunStats* last_stats = nullptr;
  std::size_t effective_b = 0;
  std::size_t effective_g = 0;
  std::string reference_sha;
  double reference_parse_ms = 0.0;
  // 进程启动时从单一 env 捕获生成的 compression_config JSON(main 填入);
  // 记录生成不再重读 env,避免长跑中 env 变化使记录与启动摘要不一致。
  std::string compression_config;
};

std::string build_config_section(const RecordCtx& ctx) {
  return json_section([&](JsonFields& f) {
    f.str("fidelity_profile", ctx.args.fidelity_profile);
    f.str("codec", ctx.args.codec);
    f.num("fidelity_budget", ctx.args.fidelity_budget);
    f.num("fidelity_target", ctx.args.fidelity_target());
    f.str("fidelity_accumulation", ctx.args.fidelity_strategy == compqsim::FidelityStrategy::kRss
        ? "rss_empirical" : "triangle");
    f.str("fidelity_layout", ctx.args.fidelity_layout == compqsim::FidelityLayout::kInterleaved
        ? "interleaved" : "planar");
    f.str("workspace_layout",
          compqsim::workspace_layout_for_options(make_options(ctx.args)) ==
                  compqsim::WorkspaceLayout::kSoA
              ? "soa"
              : "aos");
    f.u64("block_qubits", ctx.effective_b);
    f.u64("group_qubits", ctx.effective_g);
    f.boolean("group_limit_varied", ctx.reps && std::any_of(
        ctx.reps->begin(), ctx.reps->end(), [&](const RepRecord& rep) {
          return rep.codec_stats.group_qubit_limit != ctx.effective_g;
        }));
    f.u64("requested_block_qubits", ctx.args.block_qubits);
    f.u64("requested_group_qubits", ctx.args.group_qubits);
    f.raw("compression_config", ctx.compression_config);
    f.i64("device_id", static_cast<std::int64_t>(ctx.args.device_id));
    f.u64("device_memory_budget_mb", ctx.args.device_budget_mb);
    f.u64("host_memory_budget_mb", ctx.args.host_budget_mb);
    f.u64("window_host_budget_mb", ctx.args.window_budget_mb);
    f.u64("warmup", ctx.args.warmup);
    f.u64("repeats", ctx.args.repeats);
    f.u64("queries", ctx.args.queries);
    f.str("verify_mode", ctx.args.verify);
    if (ctx.args.verify == "ref-h") {
      f.null("fidelity_min");
      f.null("norm_tol");
    } else {
      f.num("fidelity_min", ctx.args.fidelity_min);
      f.num("norm_tol", ctx.args.norm_tol);
    }
  });
}

inline std::vector<double> sorted_wall_times(const std::vector<RepRecord>& reps) {
  std::vector<double> walls;
  walls.reserve(reps.size());
  for (const RepRecord& r : reps) walls.push_back(r.wall_ms);
  std::sort(walls.begin(), walls.end());
  return walls;
}

inline double median_of_sorted(const std::vector<double>& walls) {
  if (walls.empty()) return 0.0;
  const std::size_t N = walls.size();
  return N % 2 == 1 ? walls[N / 2] : 0.5 * (walls[N / 2 - 1] + walls[N / 2]);
}

std::string build_timing_section(const RecordCtx& ctx) {
  return json_section([&](JsonFields& f) {
    f.num("session_init_ms", ctx.session_init_ms);
    f.num("parse_ms", ctx.parse_ms);
    f.num("broadcast_ms", ctx.broadcast_ms);
    f.num("reference_parse_ms", ctx.reference_parse_ms);
    f.str("wall_scope", "simulate() including native initialization, execution and internal checks; all result queries excluded");
    if (ctx.reps != nullptr && !ctx.reps->empty()) {
      std::string reps_json = "[";
      for (std::size_t i = 0; i < ctx.reps->size(); ++i) {
        if (i > 0) {
          reps_json += ",";
        }
        reps_json += json_section([&](JsonFields& r) {
          r.u64("rep", i);
          r.num("wall_ms", (*ctx.reps)[i].wall_ms);
          r.raw("storage", storage_json((*ctx.reps)[i].storage));
          r.raw("verification", verification_json((*ctx.reps)[i].verification));
          r.raw("codec_work", codec_work_json((*ctx.reps)[i].codec_stats));
          r.raw("compression_trials", compression_trials_json((*ctx.reps)[i].codec_stats));
          stage_storage_fields(r, (*ctx.reps)[i].codec_stats);
          if ((*ctx.reps)[i].has_stats) {
            r.num("host_submit_ms", (*ctx.reps)[i].host_submit_ms);
            r.num("device_ms", (*ctx.reps)[i].device_ms);
            r.num("init_wall_ms", (*ctx.reps)[i].init_ms);
            r.num("execute_wall_ms", (*ctx.reps)[i].execute_ms);
          } else {
            r.null("host_submit_ms");
            r.null("device_ms");
            r.null("init_wall_ms");
            r.null("execute_wall_ms");
          }
        });
      }
      reps_json += "]";
      f.raw("reps", reps_json);
      const std::vector<double> walls = sorted_wall_times(*ctx.reps);
      const std::size_t N = walls.size();
      const double median = median_of_sorted(walls);
      // 近端秩四分位(整数索引,不插值;小样本口径稳定)。
      const double q1 = walls[(N - 1) / 4];
      const double q3 = walls[3 * (N - 1) / 4];
      f.num("wall_median_ms", median);
      f.num("wall_iqr_ms", q3 - q1);
      f.num("wall_min_ms", walls.front());
      f.num("wall_max_ms", walls.back());
    } else {
      f.null("reps");
      f.null("wall_median_ms");
      f.null("wall_iqr_ms");
    }
  });
}

std::string build_stats_section(const RecordCtx& ctx) {
  const compqsim::RunStats* st = ctx.last_stats;
  return json_section([&](JsonFields& f) {
      if (st != nullptr) {
        const bool collected = st->performance_collected;
        f.boolean("performance_collected", collected);
        f.u64("encode_rounds", st->encode_round_error_bounds.size());
        std::string rounds = "[";
        for (std::size_t i = 0; i < st->encode_round_error_bounds.size(); ++i) {
          if (i > 0) rounds += ",";
          rounds += fmt_g(st->encode_round_error_bounds[i]);
        }
        rounds += "]";
        f.raw("encode_round_error_bounds", rounds);
        f.u64("native_compress_calls", st->native_compress_calls);
        f.u64("native_planes", st->native_planes);
        f.u64("attempted_groups", st->attempted_groups);
        f.u64("abs_rejections", st->abs_rejections);
        f.num("codec_compress_ms", st->codec_compress_ms);
        f.num("codec_validation_ms", st->codec_validation_ms);
        f.num("codec_decode_ms", st->codec_decode_ms);
        f.num("codec_prepare_ms", st->codec_prepare_ms);
        f.raw("compression_trials", compression_trials_json(*st));
        stage_storage_fields(f, *st);
        if (collected) {
          f.u64("stages", st->stages);
          f.u64("groups", st->groups);
          f.u64("blocks_materialized", st->blocks_materialized);
          f.u64("blocks_encoded", st->blocks_encoded);
          f.u64("encode_calls_raw", st->encode_calls_raw);
          f.u64("encode_calls_lossy", st->encode_calls_lossy);
          f.u64("raw_fallbacks", st->raw_fallbacks);
          f.u64("bytes_h2d", st->bytes_h2d);
          f.u64("bytes_d2h", st->bytes_d2h);
          f.u64("host_peak_transient_bytes", st->host_peak_transient_bytes);
          f.str("host_peak_transient_definition",
                "v2 host-ledger peak: in-use reserved + external + set metadata, "
                "excl idle-retained and device-tier; sampled at host lease/external/install");
          f.u64("persistent_payload_bytes", st->persistent_payload_bytes);
          f.u64("persistent_reserved_bytes", st->persistent_reserved_bytes);
          f.u64("pool_idle_retained_bytes", st->pool_idle_retained_bytes);
          f.u64("device_resident_bytes", st->device_resident_bytes);
          f.u64("device_spill_count", st->device_spill_count);
          f.u64("oom_events", st->oom_events);
          f.u64("oom_recovered", st->oom_recovered);
          f.u64("oom_spilled", st->oom_spilled);
          f.u64("device_reuse_hits", st->device_reuse_hits);
          f.u64("device_pool_peak_bytes", st->device_pool_peak_bytes);
          f.u64("committed_rounded_bytes", st->committed_rounded_bytes);
          f.u64("committed_fragmentation_bytes", st->committed_fragmentation_bytes);
          f.u64("host_retiring_bytes", st->host_retiring_bytes);
          f.u64("host_idle_reclaimable_bytes", st->host_idle_reclaimable_bytes);
          f.u64("host_idle_reusable_only_bytes", st->host_idle_reusable_only_bytes);
          f.u64("device_idle_reclaimable_bytes", st->device_idle_reclaimable_bytes);
          f.u64("device_idle_reusable_only_bytes", st->device_idle_reusable_only_bytes);
          f.u64("device_idle_free_failed_bytes", st->device_idle_free_failed_bytes);
          f.u64("device_retiring_bytes", st->device_retiring_bytes);
          f.u64("host_returned_bytes", st->host_returned_bytes);
          f.u64("device_returned_bytes", st->device_returned_bytes);
          f.u64("host_peak_bytes", st->host_peak_bytes);
          f.u64("host_committed_peak_bytes", st->host_committed_peak_bytes);
          f.u64("async_overlap_polls", st->async_overlap_polls);
          // RCCL round/wave counts (profiling-only; max-reduced field).
          f.u64("comm_rounds", st->comm_rounds);
          f.u64("comm_waves", st->comm_waves);
          f.str("reduction",
                "sum(payload/reserved/idle/device/spill/oom/reuse/returned/polls, "
                "committed-snapshot classifications)"
                "+max(times/transient/host_peak/pool_peak/comm_rounds/comm_waves)");
        } else {
          f.null("stages");
          f.null("groups");
          f.null("blocks_materialized");
          f.null("blocks_encoded");
          f.null("encode_calls_raw");
          f.null("encode_calls_lossy");
          f.null("raw_fallbacks");
          f.null("bytes_h2d");
          f.null("bytes_d2h");
          f.null("host_peak_transient_bytes");
          f.null("persistent_payload_bytes");
          f.null("persistent_reserved_bytes");
          f.null("pool_idle_retained_bytes");
          f.null("device_resident_bytes");
          f.null("device_spill_count");
          f.null("oom_events");
          f.null("oom_recovered");
          f.null("oom_spilled");
          f.null("device_reuse_hits");
          f.null("device_pool_peak_bytes");
          f.null("committed_rounded_bytes");
          f.null("committed_fragmentation_bytes");
          f.null("host_retiring_bytes");
          f.null("host_idle_reclaimable_bytes");
          f.null("host_idle_reusable_only_bytes");
          f.null("device_idle_reclaimable_bytes");
          f.null("device_idle_reusable_only_bytes");
          f.null("device_idle_free_failed_bytes");
          f.null("device_retiring_bytes");
          f.null("host_returned_bytes");
          f.null("device_returned_bytes");
          f.null("host_peak_bytes");
          f.null("host_committed_peak_bytes");
          f.null("async_overlap_polls");
          f.null("comm_rounds");
          f.null("comm_waves");
          f.str("reduction", "unavailable: build without COMPQSIM_ENABLE_PROFILING");
        }
      } else {
        f.null("performance_collected");
      }
    });
}

std::string build_metrics_section(const RecordCtx& ctx) {
  return json_section([&](JsonFields& f) {
      if (ctx.circuit != nullptr) {
        const std::uint64_t raw_bytes = (std::uint64_t{1} << ctx.circuit->num_qubits) * 8;
        f.u64("raw_state_bytes", raw_bytes);
        const compqsim::StorageSummary* storage =
            ctx.reps && !ctx.reps->empty() ? &ctx.reps->back().storage : nullptr;
        if (storage && storage->serialized_state_bytes > 0) {
          f.u64("serialized_state_bytes", storage->serialized_state_bytes);
          f.num("serialized_ratio", static_cast<double>(storage->raw_state_bytes) /
                                     static_cast<double>(storage->serialized_state_bytes));
        } else {
          f.null("serialized_state_bytes");
          f.null("serialized_ratio");
        }
        if (storage && storage->payload_bytes > 0)
          f.num("payload_ratio", static_cast<double>(raw_bytes) / storage->payload_bytes);
        else f.null("payload_ratio");
        const bool ok = ctx.last_stats != nullptr && ctx.last_stats->performance_collected;
        if (ok) {
          const double amps_per_block = static_cast<double>(std::uint64_t{1} << ctx.effective_b);
          const double total_amps =
              static_cast<double>(std::uint64_t{1} << ctx.circuit->num_qubits);
          f.num("materialization_amplification",
                static_cast<double>(ctx.last_stats->blocks_materialized) * amps_per_block /
                    total_amps);
          f.num("raw_fallback_ratio",
                ctx.last_stats->blocks_encoded == 0
                    ? 0.0
                    : static_cast<double>(ctx.last_stats->raw_fallbacks) /
                          static_cast<double>(ctx.last_stats->blocks_encoded));
        } else {
          f.null("materialization_amplification");
          f.null("raw_fallback_ratio");
        }
      } else {
        f.null("raw_state_bytes");
      }
    });
}

std::string build_record(const RecordCtx& ctx, const std::string& status,
                         const std::string& fail_detail) {
  // 分节(key + JSON 对象),最终拼为单个 JSON 对象。
  std::vector<std::pair<std::string, std::string>> sections;
  auto add = [&sections](const char* key, std::string object_json) {
    sections.emplace_back(key, std::move(object_json));
  };
  add("run", json_section([&](JsonFields& f) {
    f.str("schema", "compqsim.circuit_bench.run/2");
    f.str("runner_version", COMPQSIM_VERSION);
    f.str("label", ctx.args.label);
    f.str("status", status);
    if (!fail_detail.empty()) {
      f.str("fail_detail", fail_detail);
    }
    f.str("timestamp_utc", utc_timestamp());
  }));
  add("session", json_section([&](JsonFields& f) {
    f.u64("ranks", static_cast<std::uint64_t>(ctx.session.size));
    f.u64("nodes", static_cast<std::uint64_t>(ctx.session.node_count));
    f.u64("rank", static_cast<std::uint64_t>(ctx.session.rank));
    f.u64("local_rank", static_cast<std::uint64_t>(ctx.session.local_rank));
    f.u64("local_size", static_cast<std::uint64_t>(ctx.session.local_size));
  }));
  add("source", json_section([&](JsonFields& f) {
    f.str("qasm_path", ctx.args.qasm);
    f.str("qasm_sha256", ctx.qasm_sha);
    f.u64("qasm_bytes", ctx.qasm_bytes);
    f.str("meta_path", ctx.args.meta);
    f.str("reference_path", ctx.args.state_file);
    f.str("reference_format", ctx.args.state_format);
    f.str("reference_sha256", ctx.reference_sha);
    f.str("reference_access", (ctx.args.verify == "ref" || ctx.args.verify == "ref-h")
        ? (ctx.args.state_format == "binary-fp64" && ctx.session.size == 1
            ? "streamed-binary-fp64" : "in-memory") : "none");
    std::string meta_json = "{";
    {
      JsonFields m(meta_json);
      for (const auto& kv : ctx.meta) {
        m.raw(kv.first, json_quoted(kv.second));
      }
    }
    meta_json += "}";
    f.raw("meta", meta_json);
  }));
  add("circuit", json_section([&](JsonFields& f) {
    if (ctx.circuit != nullptr) {
      f.u64("num_qubits", ctx.circuit->num_qubits);
      f.u64("num_ops", ctx.circuit->ops.size());
      f.u64("num_barriers", ctx.circuit->barriers.size());
      f.u64("num_clbits", ctx.circuit->num_clbits);
      f.num("global_phase", ctx.circuit->global_phase);
    } else {
      f.null("num_qubits");
      f.null("num_ops");
      f.null("num_barriers");
      f.null("num_clbits");
    }
  }));
  add("config", build_config_section(ctx));
  add("timing", build_timing_section(ctx));
  if (ctx.queries != nullptr && ctx.queries->ran) {
    add("queries", json_section([&](JsonFields& f) {
      f.u64("k", ctx.queries->k);
      f.num("cold_ms", ctx.queries->cold_ms);
      f.num("warm_ms", ctx.queries->warm_ms);
      f.num("batch_ms", ctx.queries->batch_ms);
    }));
  }
  if (ctx.verify != nullptr) add("verification", verification_json(*ctx.verify));
  if (ctx.reps != nullptr && !ctx.reps->empty())
    add("storage", storage_json(ctx.reps->back().storage));

  add("stats", build_stats_section(ctx));
  add("metrics", build_metrics_section(ctx));
std::string json = "{";
  for (std::size_t i = 0; i < sections.size(); ++i) {
    if (i > 0) {
      json += ",";
    }
    json += json_quoted(sections[i].first) + ":" + sections[i].second;
  }
  json += "}";
  return json;
}

void append_record(const Args& args, const std::string& json) {
  std::FILE* out = std::fopen(args.out.c_str(), "a");
  if (out == nullptr) {
    std::fprintf(stderr, "circuit_bench: cannot open --out %s (record to stdout only)\n",
                 args.out.c_str());
    return;
  }
  std::fputs(json.c_str(), out);
  std::fputc('\n', out);
  std::fclose(out);
}

bool read_file_bytes(const std::string& path, std::vector<std::byte>& bytes,
                     std::string& error) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (f == nullptr) {
    error = "cannot open file";
    return false;
  }
  char buf[65536];
  std::size_t got = 0;
  while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    const auto* raw = reinterpret_cast<const std::byte*>(buf);
    bytes.insert(bytes.end(), raw, raw + got);
  }
  const bool io_error = std::ferror(f) != 0;
  std::fclose(f);
  if (io_error) {
    error = "read error";
    return false;
  }
  if (bytes.empty()) {
    error = "empty file";
    return false;
  }
  return true;
}

