#!/usr/bin/env python3
"""Five fixed cases: dynamic lambda with unlimited or 3x first growth only."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil

import square_sum_native_ab as b
import quantizer_fix_native_ab as q

ROOT = b.ROOT
CASES = (
    "qaoa_regular3_n24_p2_s29",
    "qft_exact_forward_product_seed11_n24",
    "vqe_scaling_vqe_su2_n24_r3_s29",
    "vqe_scaling_vqe_real_amp_n24_r3_s29",
    "qft_approx_forward_max_distance_6_ghz_n24",
)


def cases_and_banks():
    bank, banks = {}, []
    for relative in ("build/research-growth-cap/expanded-01/manifest.json",
                     "build/research-square-sum/expanded-01/manifest.json"):
        path = ROOT / relative
        banks.append(dict(path=str(path), sha256=b.sha(path)))
        bank.update((c["case"], c) for c in json.loads(path.read_text())["cases"])
    cases = [bank[name] for name in CASES]
    for c in cases:
        b.require(c["qubits"] == 24 and c["family"] != "BV" and c["plan"]["stages"] > 1,
                  "circuit scope changed")
        for key in ("qasm", "reference", "sidecar"):
            b.require(b.sha(c[key]) == c[key + "_sha256"], f"{key} hash mismatch")
        b.require(Path(c["reference"]).stat().st_size == 16 * (1 << 24), "reference size")
        b.require("qasm_sha256: " + c["qasm_sha256"] in
                  Path(c["sidecar"]).read_text().splitlines(), "sidecar identity")
    b.require(len({c["qasm_sha256"] for c in cases}) == 5, "duplicate circuits")
    return cases, banks


def identity(path, cap, dependency):
    path = path.resolve()
    cache = path.parent / "CMakeCache.txt"
    cfg = q.cache_values(cache)
    for key in ("COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM",
                "COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH",
                "COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA"):
        b.require(cfg.get(key) == "ON", f"expected {key}=ON")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP", "0") == str(cap),
              "first-growth cap mismatch")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION", "OFF") == "OFF",
              "firstcap comparison requires linear interpolation")
    b.require(Path(cfg["COMPQSIM_HIPPFPL_SOURCE_DIR"]).resolve() == Path(dependency["path"]),
              "quantizer dependency mismatch")
    return dict(original_path=str(path), original_cache=str(cache), sha256=b.sha(path),
                cache_sha256=b.sha(cache), first_growth_cap=cap)


def feedback_trace(trials, cap):
    first = [t for t in trials if t.get("dynamic_first_growth")]
    b.require(len(first) == 1, "exactly one first actual growth expected")
    b.require(first[0]["factor"] > first[0]["dynamic_a"], "first-growth flag on nongrowth")
    if cap:
        b.require(first[0]["factor"] <= cap * first[0]["dynamic_a"] * (1 + 1e-14),
                  "first actual growth exceeded cap")
    feedback = []
    for t in trials:
        first_flag = t.get("dynamic_first_growth", False)
        cap_flag = t.get("dynamic_first_growth_capped", False)
        b.require(not cap_flag or (cap == 3 and first_flag), "cap applied after first growth")
        a, p = t["dynamic_a"], t["dynamic_p"]
        uncapped = None
        if a > 0 and p > 0:
            uncapped = p if p <= a else a + t["dynamic_lambda_proposal"] * (p - a)
            if t["attempt"] == 0 and t["dynamic_model_valid"]:
                expected = min(uncapped, cap * a) if cap and first_flag else uncapped
                b.require(math.isclose(t["factor"], expected, rel_tol=2e-13, abs_tol=1e-14),
                          "first-attempt factor differs from first-only interpolation")
                b.require(cap_flag == bool(cap and first_flag and uncapped > cap * a),
                          "cap-hit flag mismatch")
        feedback.append(dict(stage=t["stage"], attempt=t["attempt"], accepted=t["accepted"],
            factor=t["factor"], absolute_bound=t["absolute_bound"], a=a, p=p,
            growth_ratio=t["factor"] / a if a > 0 else None, uncapped_factor=uncapped,
            first_growth=first_flag, first_growth_capped=cap_flag,
            lambda_proposal=t["dynamic_lambda_proposal"], lambda_before=t["dynamic_lambda_before"],
            lambda_after=t["dynamic_lambda_after"], mismatch=t["dynamic_mismatch"],
            predicted_energy=t["dynamic_predicted_energy"], observed_energy=t["dynamic_observed_energy"],
            predicted_log_norm=t["dynamic_predicted_log_norm"], observed_log_norm=t["log_norm"],
            model_valid=t["dynamic_model_valid"], stored_bytes=t["stored_bytes"], wall_ms=t["wall_ms"]))
    return dict(first_growth_ratio=first[0]["factor"] / first[0]["dynamic_a"],
                first_growth_capped=first[0]["dynamic_first_growth_capped"],
                feedback_last_repeat=feedback)


def report(rows):
    by = {(r["case"], r["label"]): r for r in rows}
    comparisons = []
    for name in CASES:
        a, c = by.get((name, "uncapped")), by.get((name, "firstcap3"))
        if a is None or c is None:
            continue
        comparisons.append(dict(case=name, stages=a["stages"],
            uncapped_ratio=a["compression_ratio"], firstcap_ratio=c["compression_ratio"],
            packet_change_pct=100 * (c["serialized_bytes_mean"] / a["serialized_bytes_mean"] - 1),
            uncapped_ms=a["median_wall_ms"], firstcap_ms=c["median_wall_ms"],
            time_change_pct=100 * (c["median_wall_ms"] / a["median_wall_ms"] - 1),
            uncapped_H_min=a["H_min"], firstcap_H_min=c["H_min"],
            both_H_pass=a["status"] == c["status"] == "success",
            uncapped_rejections=[s["codec_work"]["rejected_trials"] for s in a["samples"]],
            firstcap_rejections=[s["codec_work"]["rejected_trials"] for s in c["samples"]],
            uncapped_first_growth_ratio=a["first_growth_ratio"],
            firstcap_first_growth_ratio=c["first_growth_ratio"],
            firstcap_hit=c["first_growth_capped"]))
    return dict(schema="compqsim.dynamic-firstcap-native-ab/1", points=len(rows),
        formal_samples=sum(len(r["samples"]) for r in rows),
        H_failed_points=sum(r["status"] != "success" for r in rows), rows=rows,
        comparisons=comparisons,
        timing_scope="native simulate median of three, external FP64-reference H excluded",
        packet_scope="complete serialized final FP32 AoS state including metadata",
        trace_scope="trial feedback from last formal repeat only",
        limitation="five selected circuits; no probability or universal improvement claim")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--uncapped", type=Path, required=True)
    ap.add_argument("--firstcap", type=Path, required=True)
    ap.add_argument("--dependency", type=Path, default=Path("/workspace/hipPFPL-quantizer-fix"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    b.require(not out.exists(), "new output directory required")
    b.require(0 < args.timeout <= 600, "timeout must be in (0,600]")
    cases, banks = cases_and_banks()
    dep = q.dependency_identity(args.dependency)
    b.require(dep["revision"] != q.OLD_REVISION, "fixed quantizer dependency required")
    runners = dict(uncapped=identity(args.uncapped, 0, dep), firstcap3=identity(args.firstcap, 3, dep))
    b.require(runners["uncapped"]["sha256"] != runners["firstcap3"]["sha256"], "identical binaries")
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
        "benchmark/research/firstcap_native_ab.py")
    b.save(out / "manifest.json", dict(cases=cases, case_banks=banks, runners=runners,
        dependency=dep, git_head=q.git(ROOT, "rev-parse", "HEAD"), created_utc=b.utc(),
        physical_gpu=2, cpu_affinity=list(range(152, 160)), warmup=1, repeats=3,
        expected_points=10, expected_formal_samples=30, order="alternate binary order by case",
        changed_variable="only first actually tried upward dynamic proposal capped at 3x",
        source_sha256={p: b.sha(ROOT / p) for p in sources}))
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
            order = ("uncapped", "firstcap3") if i % 2 == 0 else ("firstcap3", "uncapped")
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
                b.require(cfg.get("research_fidelity_first_growth_cap") == info["first_growth_cap"],
                          "first-growth config label mismatch")
                b.require(cfg.get("research_fidelity_interpolation", "linear_abs") == "linear_abs",
                          "log interpolation mixed into firstcap comparison")
                row = b.validate_result(rec, c, "square_sum", rc)
                row.update(label=label, return_code=rc, process_wall_seconds=seconds,
                           **feedback_trace(row["all_trials_last_repeat"], info["first_growth_cap"]))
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
