#!/usr/bin/env python3
"""Frozen log-interpolation A/B for terminal-stage budget-scaled feedback.

Both arms use the same PQG2 codec, native planner, FP32 AoS, PFPLraw and
empirical RSS accumulation. The holdout is separate from the five development
cases; accuracy failures and regressions remain in the output without reruns.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys

import firstcap_native_ab as f
import log_interpolation_native_ab as log_ab
import quantizer_fix_native_ab as q
import square_sum_native_ab as b

ROOT = b.ROOT
PQG2_REVISION = "7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8"
FROZEN_BASELINE = ROOT / "build/research-log-interpolation/native-01/manifest.json"
HOLDOUT = ROOT / "build/research-dynamic-policy/holdout-selection.json"
HOLDOUT_SHA256 = "2a98c6fb12eaee826726589f913c28a028f02869adf8aea40e624bffe954bb61"
POLICIES = {"baseline": "mismatch_ema_v1", "candidate": "terminal_budget_feedback_v3"}
SOURCE_FILES = (
    "CMakeLists.txt", "cmake/hippfpl.cmake", "src/compression/dynamic_lambda.hpp",
    "src/compression/error_control.cpp", "src/runtime/window_driver.cpp",
    "src/backend/hip/planar_codec.hip", "include/compqsim/result.hpp",
    "benchmark/circuit/circuit_bench.cpp", "tests/unit/dynamic_lambda_research_tests.cpp",
    "benchmark/research/square_sum_native_ab.py", "benchmark/research/quantizer_fix_native_ab.py",
    "benchmark/research/firstcap_native_ab.py", "benchmark/research/log_interpolation_native_ab.py",
    "benchmark/research/terminal_budget_feedback_native_ab.py",
)


def selected_cases(suite):
    if suite == "development":
        cases, banks = f.cases_and_banks()
        b.require(tuple(c["case"] for c in cases) == tuple(f.CASES),
                  "development case order changed")
    else:
        b.require(b.sha(HOLDOUT) == HOLDOUT_SHA256, "frozen holdout selection changed")
        selection = json.loads(HOLDOUT.read_text())
        cases = selection["cases"]
        banks = [dict(path=str(HOLDOUT), sha256=HOLDOUT_SHA256)]
        b.require(len(cases) == 6, "holdout must contain six cases")
        b.require(not set(f.CASES).intersection(c["case"] for c in cases),
                  "holdout overlaps development cases")
    for case in cases:
        b.require(case["qubits"] == 24 and case["family"] != "BV" and
                  "bv" not in case["case"].lower(), "unauthorized scope")
        plan = case["plan"]
        b.require(plan["stages"] > 1 and plan["block_qubits"] == 16 and
                  plan["group_qubits"] == 22, "native multistage plan changed")
        for key in ("qasm", "reference", "sidecar"):
            b.require(b.sha(case[key]) == case[key + "_sha256"], key + " hash changed")
        b.require(Path(case["reference"]).stat().st_size == 16 * (1 << 24),
                  "FP64 reference size changed")
        if "reference_metadata" in case:
            b.require(case["reference_metadata"]["identity"]["qasm_sha256"] ==
                      case["qasm_sha256"], "reference QASM identity mismatch")
        b.require("qasm_sha256: " + case["qasm_sha256"] in
                  Path(case["sidecar"]).read_text().splitlines(), "sidecar QASM identity mismatch")
    b.require(len({c["qasm_sha256"] for c in cases}) == len(cases), "duplicate QASM case")
    return cases, banks


def runner_identity(path, label, dependency, frozen):
    info = log_ab.identity(path, True, dependency)
    cfg = q.cache_values(Path(info["original_cache"]))
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK", "OFF") ==
              ("ON" if label == "candidate" else "OFF"), "budget feedback cache mismatch")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK", "OFF") ==
              ("ON" if label == "candidate" else "OFF"), "terminal feedback cache mismatch")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP", "2") == "2",
              "unrelated growth setting changed")
    if label == "baseline":
        original = frozen["runners"]["log"]
        b.require(info["sha256"] == original["sha256"], "frozen log baseline changed")
        b.require(info["cache_sha256"] == original["cache_sha256"], "frozen baseline cache changed")
    info["policy"] = POLICIES[label]
    return info


def close(actual, expected, name):
    b.require(math.isfinite(actual) and math.isfinite(expected) and
              math.isclose(actual, expected, rel_tol=5e-11, abs_tol=2e-14), name)


def verify_feedback(trials, label, stages):
    first = [t for t in trials if t.get("dynamic_first_growth")]
    b.require(len(first) <= 1, "multiple first growth events")
    result = dict(first_growth_ratio=first[0]["factor"] / first[0]["dynamic_a"] if first else None,
                  feedback_last_repeat=[])
    previous = .25
    used_log_norm = used_angle_squared = 0.
    for trial in trials:
        feedback_active = label == "candidate" and trial["stage"] + 2 >= stages
        if label == "candidate":
            b.require(trial.get("dynamic_budget_feedback_active") is feedback_active,
                      "terminal feedback active outside final two native stages")
        b.require(not trial.get("dynamic_first_growth_capped", False), "unexpected first growth cap")
        a, p, weight = trial["dynamic_a"], trial["dynamic_p"], trial["dynamic_lambda_proposal"]
        expected_factor = None
        if a > 0 and p > 0:
            expected_factor = p if p <= a else min(p, max(a, a**(1 - weight) * p**weight))
            if trial["attempt"] == 0 and trial["dynamic_model_valid"]:
                close(trial["factor"], expected_factor, "first attempt log interpolation mismatch")
        row = dict(stage=trial["stage"], attempt=trial["attempt"], accepted=trial["accepted"],
            factor=trial["factor"], absolute_bound=trial["absolute_bound"], a=a, p=p,
            expected_first_factor=expected_factor,
            growth_ratio=trial["factor"] / a if a > 0 else None,
            first_growth=trial.get("dynamic_first_growth", False), lambda_proposal=weight,
            lambda_before=trial["dynamic_lambda_before"], lambda_after=trial["dynamic_lambda_after"],
            predicted_energy=trial["dynamic_predicted_energy"], observed_energy=trial["dynamic_observed_energy"],
            predicted_log_norm=trial["dynamic_predicted_log_norm"], observed_log_norm=trial["log_norm"],
            model_valid=trial["dynamic_model_valid"], stored_bytes=trial["stored_bytes"], wall_ms=trial["wall_ms"])
        row["budget_feedback_active"] = feedback_active
        if label == "candidate":
            delta = .99 * (1 - .999) * (trial["stage"] + 1) / stages
            lower_slack = used_log_norm + 2 * math.log(math.cos(math.sqrt(used_angle_squared))) - math.log1p(-delta)
            upper_slack = math.log1p(delta) - used_log_norm
            close(trial["dynamic_lower_slack"], lower_slack, "pretrial lower ledger slack mismatch")
            close(trial["dynamic_upper_slack"], upper_slack, "pretrial upper ledger slack mismatch")
        before, after = trial["dynamic_lambda_before"], trial["dynamic_lambda_after"]
        close(before, previous, "lambda state continuity failed")
        reason = trial["dynamic_update_reason"]
        if reason in (1, 2):
            b.require(trial["dynamic_model_valid"], "valid update lacks model")
            c, prediction = trial["dynamic_observed_energy"], trial["dynamic_predicted_energy"]
            predicted_log = trial["dynamic_predicted_log_norm"]
            observed_log = trial["log_norm"]
            b.require(c > 0 and prediction > 0, "feedback energy must be positive")
            if not feedback_active:
                em = abs(c - prediction) / max(c, prediction, 1e-30)
                nm = abs(observed_log - predicted_log) / max(
                    abs(observed_log), abs(predicted_log), c, prediction, 1e-30)
                mismatch = max(em, nm)
                close(trial["dynamic_mismatch"], mismatch, "old mismatch formula changed")
                target = 1 / (1 + 4 * mismatch)
                updated = .5 * before + .5 * target
                expected = updated if trial["accepted"] else min(updated, .5 * before)
            else:
                energy_error = .5 * abs(math.log(c) - math.log(prediction))
                close(trial["dynamic_energy_log_error"], energy_error,
                      "energy log response formula mismatch")
                residual = observed_log - predicted_log
                slack = trial["dynamic_upper_slack"] if residual >= 0 else trial["dynamic_lower_slack"]
                b.require(slack > 0 and math.isfinite(slack), "invalid norm budget slack")
                norm_error = abs(residual) / slack
                close(trial["dynamic_norm_budget_error"], min(sys.float_info.max, norm_error),
                      "norm residual/budget formula mismatch")
                target = math.exp(-energy_error) / (1 + norm_error)
                expected = target if trial["accepted"] else min(before, target)
                row.update(energy_log_error=energy_error,
                           norm_budget_error=min(sys.float_info.max, norm_error),
                           norm_residual=residual, feedback_target=target,
                           lower_slack=trial["dynamic_lower_slack"],
                           upper_slack=trial["dynamic_upper_slack"])
            floor = 0. if feedback_active else .05
            close(after, min(1., max(floor, expected)), "lambda update formula mismatch")
            b.require(reason == (1 if trial["accepted"] else 2), "update acceptance reason mismatch")
        elif reason == 3:
            expected = before * .5 if feedback_active else max(.05, before * .5)
            close(after, expected, "invalid-model fallback changed")
        else:
            b.require(reason == 0, "unknown update reason")
            close(after, before, "unmodeled initial update changed lambda")
        previous = after
        if trial["accepted"]:
            used_log_norm += trial["log_norm"]
            used_angle_squared += trial["angle"]**2
        result["feedback_last_repeat"].append(row)
    return result


def report(rows, cases, suite):
    by = {(r["case"], r["label"]): r for r in rows}
    comparisons = []
    for case in cases:
        name = case["case"]
        old, new = by.get((name, "baseline")), by.get((name, "candidate"))
        if old is None or new is None:
            continue
        comparisons.append(dict(case=name, stages=old["stages"],
            baseline_ratio=old["compression_ratio"], candidate_ratio=new["compression_ratio"],
            baseline_bytes=old["serialized_bytes_mean"], candidate_bytes=new["serialized_bytes_mean"],
            packet_change_pct=100 * (new["serialized_bytes_mean"] / old["serialized_bytes_mean"] - 1),
            baseline_ms=old["median_wall_ms"], candidate_ms=new["median_wall_ms"],
            time_change_pct=100 * (new["median_wall_ms"] / old["median_wall_ms"] - 1),
            baseline_H_min=old["H_min"], candidate_H_min=new["H_min"],
            both_H_pass=old["status"] == new["status"] == "success",
            baseline_rejections=[s["codec_work"]["rejected_trials"] for s in old["samples"]],
            candidate_rejections=[s["codec_work"]["rejected_trials"] for s in new["samples"]],
            baseline_first_growth_ratio=old["first_growth_ratio"],
            candidate_first_growth_ratio=new["first_growth_ratio"]))
    return dict(schema="compqsim.terminal-budget-feedback-native-ab/1", suite=suite,
        points=len(rows), formal_samples=sum(len(r["samples"]) for r in rows),
        H_failed_points=sum(r["status"] != "success" for r in rows),
        rows=rows, comparisons=comparisons,
        timing_scope="native simulate median of three; external full FP64-reference raw H excluded",
        packet_scope="complete serialized final FP32 AoS state including metadata",
        trace_scope="trial feedback from last formal repeat only",
        limitation="empirical RSS and dynamic policy; no probability or universal improvement claim")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=("development", "holdout"), required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    out = args.out.resolve()
    b.require(not out.exists(), "new output directory required; prior evidence is retained")
    b.require(0 < args.timeout <= 600, "timeout must be in (0,600]")
    cases, banks = selected_cases(args.suite)
    dependency = q.dependency_identity(Path("/workspace/hipPFPL-quantizer-fix"))
    b.require(dependency["revision"] == PQG2_REVISION, "both arms require frozen PQG2")
    frozen = json.loads(FROZEN_BASELINE.read_text())
    b.require(frozen["dependency"]["revision"] == PQG2_REVISION, "baseline was not PQG2")
    runners = {label: runner_identity(path, label, dependency, frozen)
               for label, path in (("baseline", args.baseline), ("candidate", args.candidate))}
    b.require(runners["baseline"]["sha256"] != runners["candidate"]["sha256"], "identical runners")
    out.mkdir(parents=True)
    for label, info in runners.items():
        dest = out / "binaries" / label
        dest.mkdir(parents=True)
        for key, filename in (("original_path", "compqsim_circuit_bench"),
                              ("original_cache", "CMakeCache.txt")):
            shutil.copy2(info[key], dest / filename)
        info["path"] = str(dest / "compqsim_circuit_bench")
        info["cache_path"] = str(dest / "CMakeCache.txt")
        b.require(b.sha(info["path"]) == info["sha256"], "binary copy changed")
        b.require(b.sha(info["cache_path"]) == info["cache_sha256"], "cache copy changed")
    source_sha256 = {p: b.sha(ROOT / p) for p in SOURCE_FILES}
    expected_points = 2 * len(cases)
    b.save(out / "manifest.json", dict(schema="compqsim.terminal-budget-feedback-native-ab/1",
        suite=args.suite, created_utc=b.utc(), cases=cases, case_banks=banks,
        runners=runners, dependency=dependency, physical_gpu=2,
        cpu_affinity=list(range(152, 160)), warmup=1, repeats=3,
        expected_points=expected_points, expected_formal_samples=3 * expected_points,
        order="paired same-card arms, reverse order on odd case indices",
        git_head=q.git(ROOT, "rev-parse", "HEAD"), source_sha256=source_sha256,
        baseline_source_sha256=frozen["source_sha256"],
        baseline_manifest_sha256=b.sha(FROZEN_BASELINE),
        holdout_selection_sha256=HOLDOUT_SHA256 if args.suite == "holdout" else None,
        changed_variable="budget-scaled lambda feedback only in final two native stages; both use log ABS interpolation and PQG2",
        policy=dict(initial_lambda=.25,
                    activation="actual stage + 2 >= native total stages; all retries use the actual stage",
                    ordinary_stages="unchanged mismatch_ema_v1 including 0.05 floor",
                    terminal_valid_feedback_range=[0., 1.],
                    energy_error="0.5*abs(log(observed_energy)-log(predicted_energy))",
                    norm_error="abs(observed_log_norm-predicted_log_norm)/directional_budget_slack",
                    target="exp(-energy_error)/(1+norm_error)",
                    accepted="target", rejected="min(previous_lambda,target)",
                    invalid="active terminal feedback halves lambda without floor; inactive/baseline keeps legacy 0.05 floor"),
        holdout_scope="held out from new-policy tuning; previously measured in RSS experiments",
        status="PLANNED"))
    print(json.dumps(dict(status="PLANNED", suite=args.suite,
                          points=expected_points, formal_samples=3 * expected_points)), flush=True)
    if args.plan_only:
        return
    os.environ.update(ROCR_VISIBLE_DEVICES="2", HIP_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", HSA_FORCE_FINE_GRAIN_PCIE="1")
    os.environ["LD_LIBRARY_PATH"] = ":".join([
        "/opt/dtk-26.04/hip/lib", "/opt/dtk-26.04/lib", "/opt/dtk-26.04/.hyhal/hydm/lib",
        "/opt/mpi/lib", "/workspace/CompQSim/third-party/hipSZ/install/lib"])
    os.sched_setaffinity(0, set(range(152, 160)))
    rows, current = [], None
    try:
        for index, case in enumerate(cases):
            order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
            for label in order:
                current = dict(case=case["case"], label=label)
                info = runners[label]
                b.require(b.sha(info["path"]) == info["sha256"], "binary changed")
                b.require(b.sha(info["cache_path"]) == info["cache_sha256"], "cache changed")
                b.require(all(b.sha(ROOT / p) == digest for p, digest in source_sha256.items()),
                          "source changed after freeze")
                print(json.dumps(dict(status="RUN", **current)), flush=True)
                dest = out / "runs" / case["case"] / label
                dest.mkdir(parents=True)
                output = dest / "runner.jsonl"
                command = b.command_for(case, info["path"], label, output)
                b.save(dest / "command.json", command)
                rc, timeout, seconds, stdout, _ = b.run_process(command, args.timeout, dest / "run")
                b.require(not timeout, "benchmark timed out")
                record = b.read_runner_record(output, stdout)
                b.require(record is not None, "runner record missing")
                cfg = record["config"]
                b.require(cfg.get("research_fidelity_parameter_search") == "budget_local_bracket",
                          "budget search identity mismatch")
                b.require(cfg.get("research_fidelity_dynamic_lambda") == POLICIES[label],
                          "dynamic policy identity mismatch")
                b.require(cfg.get("research_fidelity_first_growth_cap") == 0, "first growth cap changed")
                b.require(cfg.get("research_fidelity_interpolation") == "log_abs",
                          "interpolation identity mismatch")
                row = b.validate_result(record, case, "square_sum", rc)
                row.update(label=label, policy=POLICIES[label], return_code=rc,
                           process_wall_seconds=seconds,
                           **verify_feedback(row["all_trials_last_repeat"], label, case["plan"]["stages"]))
                b.save(dest / "validated.json", row)
                rows.append(row)
                result = report(rows, cases, args.suite)
                b.save(out / "summary.json", result)
                b.save(out / "comparison.json", {k: v for k, v in result.items() if k != "rows"})
                print(json.dumps({k: row[k] for k in ("case", "label", "status",
                    "compression_ratio", "median_wall_ms", "H_min", "first_growth_ratio")}), flush=True)
    except BaseException as error:
        b.save(out / "failure.json", dict(active=current, completed_points=len(rows), error=repr(error)))
        raise
    b.require(len(rows) == expected_points, "incomplete matrix")
    b.save(out / "completion.json", dict(status="COMPLETE", suite=args.suite,
        points=len(rows), formal_samples=3 * len(rows),
        H_failed_points=sum(r["status"] != "success" for r in rows), finished_utc=b.utc()))


if __name__ == "__main__":
    main()
