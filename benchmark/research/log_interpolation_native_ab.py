#!/usr/bin/env python3
"""Paired linear/log ABS interpolation, both uncapped, on five frozen cases."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil

import square_sum_native_ab as b
import quantizer_fix_native_ab as q
import firstcap_native_ab as f

ROOT = b.ROOT
CASES = f.CASES


def identity(path, logarithmic, dependency):
    path = path.resolve()
    cache = path.parent / "CMakeCache.txt"
    cfg = q.cache_values(cache)
    for key in ("COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM",
                "COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH",
                "COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA"):
        b.require(cfg.get(key) == "ON", f"expected {key}=ON")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP", "0") == "0",
              "log comparison requires uncapped first growth")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION", "OFF") ==
              ("ON" if logarithmic else "OFF"), "interpolation cache mismatch")
    b.require(Path(cfg["COMPQSIM_HIPPFPL_SOURCE_DIR"]).resolve() == Path(dependency["path"]),
              "quantizer dependency mismatch")
    return dict(original_path=str(path), original_cache=str(cache), sha256=b.sha(path),
                cache_sha256=b.sha(cache), interpolation="log_abs" if logarithmic else "linear_abs")


def feedback_trace(trials, logarithmic):
    first = [t for t in trials if t.get("dynamic_first_growth")]
    b.require(len(first) == 1, "exactly one first actual growth expected")
    feedback = []
    for t in trials:
        b.require(not t.get("dynamic_first_growth_capped", False), "unexpected first-growth cap")
        a, p, weight = t["dynamic_a"], t["dynamic_p"], t["dynamic_lambda_proposal"]
        expected = None
        if a > 0 and p > 0:
            if p <= a or weight == 1:
                expected = p
            elif weight == 0:
                expected = a
            elif logarithmic:
                # Product of powers supplies an independent evaluation of the
                # production log/exp formula over this finite native domain.
                expected = (a ** (1 - weight)) * (p ** weight)
                expected = min(p, max(a, expected))
            else:
                expected = a + weight * (p - a)
            if t["attempt"] == 0 and t["dynamic_model_valid"]:
                b.require(math.isclose(t["factor"], expected, rel_tol=2e-12, abs_tol=1e-14),
                          "first-attempt factor differs from declared interpolation")
        feedback.append(dict(stage=t["stage"], attempt=t["attempt"], accepted=t["accepted"],
            factor=t["factor"], absolute_bound=t["absolute_bound"], a=a, p=p,
            growth_ratio=t["factor"] / a if a > 0 else None, expected_first_factor=expected,
            first_growth=t.get("dynamic_first_growth", False),
            lambda_proposal=weight, lambda_before=t["dynamic_lambda_before"],
            lambda_after=t["dynamic_lambda_after"], mismatch=t["dynamic_mismatch"],
            predicted_energy=t["dynamic_predicted_energy"], observed_energy=t["dynamic_observed_energy"],
            predicted_log_norm=t["dynamic_predicted_log_norm"], observed_log_norm=t["log_norm"],
            model_valid=t["dynamic_model_valid"], stored_bytes=t["stored_bytes"], wall_ms=t["wall_ms"]))
    return dict(first_growth_ratio=first[0]["factor"] / first[0]["dynamic_a"],
                feedback_last_repeat=feedback)


def report(rows):
    by = {(r["case"], r["label"]): r for r in rows}
    comparisons = []
    for name in CASES:
        a, c = by.get((name, "linear")), by.get((name, "log"))
        if a is None or c is None:
            continue
        comparisons.append(dict(case=name, stages=a["stages"],
            linear_ratio=a["compression_ratio"], log_ratio=c["compression_ratio"],
            packet_change_pct=100 * (c["serialized_bytes_mean"] / a["serialized_bytes_mean"] - 1),
            linear_ms=a["median_wall_ms"], log_ms=c["median_wall_ms"],
            time_change_pct=100 * (c["median_wall_ms"] / a["median_wall_ms"] - 1),
            linear_H_min=a["H_min"], log_H_min=c["H_min"],
            both_H_pass=a["status"] == c["status"] == "success",
            linear_rejections=[s["codec_work"]["rejected_trials"] for s in a["samples"]],
            log_rejections=[s["codec_work"]["rejected_trials"] for s in c["samples"]],
            linear_first_growth_ratio=a["first_growth_ratio"],
            log_first_growth_ratio=c["first_growth_ratio"]))
    return dict(schema="compqsim.dynamic-log-native-ab/1", points=len(rows),
        formal_samples=sum(len(r["samples"]) for r in rows),
        H_failed_points=sum(r["status"] != "success" for r in rows), rows=rows,
        comparisons=comparisons,
        timing_scope="native simulate median of three, external FP64-reference H excluded",
        packet_scope="complete serialized final FP32 AoS state including metadata",
        trace_scope="trial feedback from last formal repeat only",
        limitation="five selected circuits; no probability or universal improvement claim")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--linear", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--dependency", type=Path, default=Path("/workspace/hipPFPL-quantizer-fix"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    b.require(not out.exists(), "new output directory required")
    b.require(0 < args.timeout <= 600, "timeout must be in (0,600]")
    cases, banks = f.cases_and_banks()
    dep = q.dependency_identity(args.dependency)
    b.require(dep["revision"] != q.OLD_REVISION, "fixed quantizer dependency required")
    runners = dict(linear=identity(args.linear, False, dep), log=identity(args.log, True, dep))
    b.require(runners["linear"]["sha256"] != runners["log"]["sha256"], "identical binaries")
    out.mkdir(parents=True)
    for label, info in runners.items():
        dest = out / "binaries" / label
        dest.mkdir(parents=True)
        for key, filename in (("original_path", "compqsim_circuit_bench"), ("original_cache", "CMakeCache.txt")):
            shutil.copy2(info[key], dest / filename)
        info["path"] = str(dest / "compqsim_circuit_bench")
        info["cache_path"] = str(dest / "CMakeCache.txt")
    sources = ("CMakeLists.txt", "cmake/hippfpl.cmake", "src/compression/dynamic_lambda.hpp",
        "src/compression/error_control.cpp", "src/runtime/window_driver.cpp",
        "src/backend/hip/planar_codec.hip", "include/compqsim/result.hpp",
        "benchmark/circuit/circuit_bench.cpp", "tests/unit/dynamic_lambda_research_tests.cpp",
        "benchmark/research/square_sum_native_ab.py", "benchmark/research/quantizer_fix_native_ab.py",
        "benchmark/research/firstcap_native_ab.py", "benchmark/research/log_interpolation_native_ab.py")
    b.save(out / "manifest.json", dict(cases=cases, case_banks=banks, runners=runners,
        dependency=dep, git_head=q.git(ROOT, "rev-parse", "HEAD"), created_utc=b.utc(),
        physical_gpu=2, cpu_affinity=list(range(152, 160)), warmup=1, repeats=3,
        expected_points=10, expected_formal_samples=30, order="alternate binary order by case",
        changed_variable="only ABS growth interpolation coordinate, linear versus logarithmic",
        first_growth_cap=0, source_sha256={p: b.sha(ROOT / p) for p in sources}))
    if args.plan_only:
        print(json.dumps(dict(status="PLANNED", points=10, formal_samples=30)), flush=True)
        return
    os.environ.update(ROCR_VISIBLE_DEVICES="2", HIP_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", HSA_FORCE_FINE_GRAIN_PCIE="1")
    os.environ["LD_LIBRARY_PATH"] = ":".join([
        "/opt/dtk-26.04/hip/lib", "/opt/dtk-26.04/lib", "/opt/dtk-26.04/.hyhal/hydm/lib",
        "/opt/mpi/lib", "/workspace/CompQSim/third-party/hipSZ/install/lib"])
    os.sched_setaffinity(0, set(range(152, 160)))
    rows, current = [], None
    try:
        for i, c in enumerate(cases):
            order = ("linear", "log") if i % 2 == 0 else ("log", "linear")
            for label in order:
                current = dict(case=c["case"], label=label)
                print(json.dumps(dict(status="RUN", **current)), flush=True)
                info = runners[label]
                b.require(b.sha(info["path"]) == info["sha256"], "binary changed")
                b.require(b.sha(info["cache_path"]) == info["cache_sha256"], "cache changed")
                dest = out / "runs" / c["case"] / label
                dest.mkdir(parents=True)
                output = dest / "runner.jsonl"
                cmd = b.command_for(c, info["path"], label, output)
                b.save(dest / "command.json", cmd)
                rc, timeout, seconds, stdout, _ = b.run_process(cmd, args.timeout, dest / "run")
                b.require(not timeout, "benchmark timed out")
                rec = b.read_runner_record(output, stdout)
                cfg = rec["config"]
                b.require(cfg.get("research_fidelity_parameter_search") == "budget_local_bracket",
                          "budget search identity mismatch")
                b.require(cfg.get("research_fidelity_dynamic_lambda") == "mismatch_ema_v1",
                          "dynamic policy identity mismatch")
                b.require(cfg.get("research_fidelity_first_growth_cap") == 0, "unexpected first-growth cap")
                b.require(cfg.get("research_fidelity_interpolation") == info["interpolation"],
                          "interpolation config label mismatch")
                row = b.validate_result(rec, c, "square_sum", rc)
                row.update(label=label, return_code=rc, process_wall_seconds=seconds,
                           **feedback_trace(row["all_trials_last_repeat"], label == "log"))
                b.save(dest / "validated.json", row)
                rows.append(row)
                result = report(rows)
                b.save(out / "summary.json", result)
                b.save(out / "comparison.json", {k: v for k, v in result.items() if k != "rows"})
                print(json.dumps({k: row[k] for k in ("case", "label", "status", "compression_ratio",
                                  "median_wall_ms", "H_min", "first_growth_ratio")}), flush=True)
    except BaseException as e:
        b.save(out / "failure.json", dict(active=current, completed_points=len(rows), error=repr(e)))
        raise
    b.require(len(rows) == 10, "incomplete matrix")
    b.save(out / "completion.json", dict(status="COMPLETE", points=10, formal_samples=30,
        H_failed_points=sum(r["status"] != "success" for r in rows), finished_utc=b.utc()))


if __name__ == "__main__":
    main()
