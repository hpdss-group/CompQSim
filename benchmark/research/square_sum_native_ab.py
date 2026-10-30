#!/usr/bin/env python3
"""Small native-planner PFPLraw A/B: triangle versus experimental square sum.

No reference generation, planner overrides, codec changes or GPU management.
The candidate is explicitly an empirical model with no fidelity guarantee.
Each point has one warmup and three formal repetitions; binary order alternates
between circuits. H failures are retained as complete results, never retried.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "build/adaptive-aos-calibrated"
sys.path.insert(0, str(ROOT / "benchmark/circuit/scripts"))
from corpus_bench import run_process, utc  # noqa: E402
from sweep import read_runner_record  # noqa: E402

CASES = (
    "qaoa_regular3_n24_p2_s29",
    "vqe_scaling_vqe_su2_n24_r3_s29",
    "vqe_scaling_vqe_real_amp_n24_r3_s29",
)
RSS_LABEL = "square_sum_research_no_guarantee"
ABS_INITIAL = .001 * 2**-12


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def selected_cases():
    selection = json.loads((OLD / "selection.json").read_text())
    jobs = {item["case"]: item for item in selection["jobs"]}
    refs = {item["case"]: item for item in selection["references"]}
    result = []
    for name in CASES:
        job, reference = jobs[name], refs[name]
        plan = reference["metadata"]["plan"]
        require(job["qubits"] == 24 and job["family"] != "BV" and
                "bv" not in name.lower(), "unauthorized circuit scope")
        require(plan["stages"] > 1 and plan["block_qubits"] == 16 and
                plan["group_qubits"] == 22, "reference has no native multistage plan")
        require(plan["num_ops"] == job["gates"], "reference operation count mismatch")
        require(sha(job["absolute_qasm"]) == job["qasm_sha256"], "QASM hash mismatch")
        require(reference["metadata"]["identity"]["qasm_sha256"] == job["qasm_sha256"],
                "reference identity mismatch")
        require(Path(reference["path"]).stat().st_size == 16 * (1 << 24) and
                sha(reference["path"]) == reference["sha256"], "reference bytes/hash mismatch")
        require(Path(reference["sidecar"]).is_file(), "reference sidecar missing")
        result.append(dict(case=name, family=job["family"], qubits=24,
                           qasm=job["absolute_qasm"], qasm_sha256=job["qasm_sha256"],
                           reference=reference["path"], reference_sha256=reference["sha256"],
                           reference_metadata=reference["metadata"],
                           sidecar=reference["sidecar"], sidecar_sha256=sha(reference["sidecar"]),
                           plan=plan))
    return result


def runner_identity(path, variant, frozen):
    path = Path(path).resolve()
    require(path.is_file(), f"missing runner: {path}")
    checksum = sha(path)
    cache_path = path.parent / "CMakeCache.txt"
    cache = cache_path.read_text()
    enabled = "COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM:BOOL=ON" in cache
    if variant == "triangle":
        require(checksum == frozen["runner_sha256"], "frozen baseline binary was changed")
        require(not enabled, "baseline cache enables square-sum research")
    else:
        require(enabled, "candidate build does not enable square-sum research")
        require(checksum != frozen["runner_sha256"], "candidate and baseline binaries are identical")
    return dict(path=str(path), sha256=checksum, cache_sha256=sha(cache_path),
                accumulation=variant, research_square_sum=enabled)


def command_for(case, runner, variant, output):
    return ["/opt/mpi/bin/mpirun", "-np", "1", "--allow-run-as-root", "--bind-to", "none",
            runner, "--qasm", case["qasm"], "--meta", case["sidecar"],
            "--mode", "blocked", "--codec", "pfpl_raw", "--error-control", "fidelity",
            "--warmup", "1", "--repeats", "3", "--verify", "ref-h", "--h-min", ".999",
            "--state-format", "binary-fp64", "--state-file", case["reference"],
            "--label", case["case"] + "." + variant, "--out", str(output),
            "--fidelity-target", ".999", "--fidelity-search", "baseline",
            "--fidelity-proposal", "abs", "--fidelity-layout", "interleaved",
            "--fidelity-predictor", "calibrated", "--fidelity-abs-bound", repr(ABS_INITIAL)]


def accepted_trace(trials, stages, variant):
    chosen = [trial for trial in trials if trial["accepted"]]
    require([t["stage"] for t in chosen] == list(range(stages)), "accepted stages differ from native plan")
    a = a2 = log_norm = 0.
    result = []
    for trial in chosen:
        a += trial["angle"]
        a2 += trial["angle"]**2
        log_norm += trial["log_norm"]
        effective = a if variant == "triangle" else math.sqrt(a2)
        upper = math.exp(log_norm)
        lower = upper * math.cos(effective)**2
        # The runtime overwrites accepted ledger fields after commit. These
        # are empirical model bounds in the square-sum arm, not a certificate.
        require(math.isclose(trial["certificate_lower"], lower, rel_tol=2e-12, abs_tol=2e-14),
                "accepted lower ledger does not match selected accumulation")
        require(math.isclose(trial["certificate_upper"], upper, rel_tol=2e-12, abs_tol=2e-14),
                "accepted norm ledger does not match measured increments")
        result.append(dict(stage=trial["stage"], attempt=trial["attempt"], exact=trial["exact"],
                           alpha=trial["angle"], sum_alpha=a, sum_alpha_squared=a2,
                           effective_angle=effective, cumulative_log_norm=log_norm,
                           absolute_bound=trial["absolute_bound"], factor=trial["factor"],
                           ledger_lower=lower, ledger_upper=upper,
                           ledger_kind=("conservative compression model" if variant == "triangle"
                                        else "empirical square-sum model; no guarantee")))
    return result


def validate_result(record, case, variant, rc):
    require(record is not None, "runner record missing")
    require(rc in (0, 3), f"unexpected runner return code {rc}")
    require(record["run"]["status"] in ("success", "accuracy_failed"), "unexpected runner status")
    cfg = record["config"]
    expected = dict(mode="blocked", codec="pfpl_raw", error_control="fidelity",
                    fidelity_target=.999, fidelity_search="baseline", fidelity_proposal="abs",
                    fidelity_layout="interleaved", fidelity_predictor="calibrated",
                    fidelity_abs_error_bound=ABS_INITIAL, warmup=1, repeats=3,
                    verify_mode="ref-h", h_min=.999, requested_block_qubits=0,
                    requested_group_qubits=0, block_qubits=16, group_qubits=22)
    require(all(cfg[key] == value for key, value in expected.items()), "runner configuration changed")
    if variant == "square_sum":
        require(cfg.get("fidelity_accumulation") == RSS_LABEL, "candidate accumulation label missing")
    else:
        require(cfg.get("fidelity_accumulation", "triangle") == "triangle", "baseline is not triangle")
    require(record["source"]["qasm_sha256"] == case["qasm_sha256"] and
            record["source"]["reference_sha256"] == case["reference_sha256"], "runner source identity changed")
    require(record["circuit"]["num_qubits"] == 24, "runner precision/scope changed")
    reps = record["timing"]["reps"]
    require(len(reps) == 3, "three formal repeats required")
    samples = []
    for rep in reps:
        st, ver = rep["storage"], rep["verification"]
        require(st["raw_state_bytes"] == 8 * (1 << 24) and st["block_count"] == 256,
                "expected FP32 complex full state and native blocks")
        require(st["planar_blocks"] == 0 and st["interleaved_blocks"] +
                st["raw_blocks"] + st["zero_blocks"] == 256, "expected AoS block accounting")
        require(st["serialized_state_bytes"] == st["payload_bytes"] + 21*256 +
                8*st["interleaved_blocks"], "serialized packet accounting mismatch")
        require(ver["mode"] == "ref-h" and ver["ran"] and ver["evaluated"] and
                math.isfinite(ver["H"]), "H was not evaluated against full reference")
        samples.append(dict(rep=rep["rep"], wall_ms=rep["wall_ms"], H=ver["H"],
                            H_pass=ver["H"] >= .999, stored_bytes=st["serialized_state_bytes"],
                            compression_ratio=st["raw_state_bytes"]/st["serialized_state_bytes"],
                            codec_work=rep["codec_work"]))
    accuracy_ok = all(s["H_pass"] for s in samples)
    require((rc == 0) == accuracy_ok, "exit code and saved H outcome disagree")
    trace = accepted_trace(record["stats"]["compression_trials"], case["plan"]["stages"], variant)
    times = [s["wall_ms"] for s in samples]
    quartiles = statistics.quantiles(times, n=4, method="inclusive")
    return dict(case=case["case"], family=case["family"], variant=variant,
                status="success" if accuracy_ok else "accuracy_failed", stages=case["plan"]["stages"],
                samples=samples, median_wall_ms=statistics.median(times),
                wall_iqr_ms=quartiles[2]-quartiles[0],
                H_min=min(s["H"] for s in samples),
                serialized_bytes_mean=statistics.mean(s["stored_bytes"] for s in samples),
                compression_ratio=(8*(1 << 24))/statistics.mean(s["stored_bytes"] for s in samples),
                accepted_trace_last_repeat=trace,
                all_trials_last_repeat=record["stats"]["compression_trials"])


def make_summary(rows):
    by_key = {(row["case"], row["variant"]): row for row in rows}
    comparisons = []
    for case in CASES:
        a, b = by_key.get((case, "triangle")), by_key.get((case, "square_sum"))
        if a is None or b is None:
            continue
        comparisons.append(dict(case=case, stages=a["stages"],
            both_H_pass=a["status"] == b["status"] == "success",
            baseline_ratio=a["compression_ratio"], square_sum_ratio=b["compression_ratio"],
            packet_change_pct=100*(b["serialized_bytes_mean"]/a["serialized_bytes_mean"]-1),
            time_change_pct=100*(b["median_wall_ms"]/a["median_wall_ms"]-1),
            baseline_ms=a["median_wall_ms"], square_sum_ms=b["median_wall_ms"],
            baseline_H_min=a["H_min"], square_sum_H_min=b["H_min"]))
    return dict(schema="compqsim.square-sum-native-ab/1", points=len(rows),
                formal_samples=sum(len(r["samples"]) for r in rows),
                H_failed_points=sum(r["status"] == "accuracy_failed" for r in rows),
                rows=rows, comparisons=comparisons,
                guarantee="NONE for square-sum; external H evaluates the empirical outcome",
                timing_scope="native simulate() including initialization/execution/internal validation; external queries and FP64 reference verification excluded",
                packet_scope="complete final state including 21-byte block envelopes and native 8-byte ABS fields",
                trace_scope="compression trial details are from the last formal repeat only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "build/dtk-hip-release/compqsim_circuit_bench")
    parser.add_argument("--candidate", type=Path, default=ROOT / "build/dtk-hip-squaresum-research/compqsim_circuit_bench")
    parser.add_argument("--out", type=Path, default=ROOT / "build/research-square-sum/native-01")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    require(0 < args.timeout <= 600, "timeout must lie in (0,600]")
    require(not args.out.exists(), "choose a new output directory; prior attempts are retained")
    cases = selected_cases()
    frozen = json.loads((OLD / "manifest.json").read_text())
    runners = {"triangle": runner_identity(args.baseline, "triangle", frozen)}
    if args.candidate.is_file() or not args.plan_only:
        runners["square_sum"] = runner_identity(args.candidate, "square_sum", frozen)
    else:
        runners["square_sum"] = dict(path=str(args.candidate.resolve()), status="NOT_BUILT")
    sources = [ROOT / p for p in ("CMakeLists.txt", "src/compression/error_control.cpp",
               "src/runtime/window_driver.cpp", "benchmark/circuit/circuit_bench.cpp")]
    sources.append(Path(__file__).resolve())
    manifest = dict(schema="compqsim.square-sum-native-ab/1", created_utc=utc(),
                    cases=cases, runners=runners, physical_gpu=2, cpu_affinity=list(range(152,160)),
                    warmup=1, repeats=3, expected_points=6, expected_formal_samples=18,
                    order="each circuit has a binary pair; A/B order reverses on odd circuit indices",
                    original_selection_sha256=sha(OLD / "selection.json"),
                    original_baseline_manifest_sha256=sha(OLD / "manifest.json"),
                    source_sha256={str(Path(p).resolve().relative_to(ROOT)): sha(p) for p in sources},
                    git_head=subprocess.check_output(["git", "-c", f"safe.directory={ROOT}",
                        "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    mathematical_guarantee="square sum is an empirical model; no probability certificate claimed",
                    planner="native automatic; no block/group/checkpoint overrides",
                    reference="reused independently generated full FP64 files; QASM/hash/size verified",
                    status="PLANNED")
    args.out.mkdir(parents=True)
    save(args.out / "manifest.json", manifest)
    print(json.dumps(dict(status="PLANNED", cases=[(c["case"],c["plan"]["stages"]) for c in cases],
                          points=6, formal_samples=18)), flush=True)
    if args.plan_only:
        return
    os.environ.update(ROCR_VISIBLE_DEVICES="2", HIP_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1",
                      HSA_FORCE_FINE_GRAIN_PCIE="1")
    os.environ["LD_LIBRARY_PATH"] = ":".join(["/opt/dtk-26.04/hip/lib", "/opt/dtk-26.04/lib",
        "/opt/dtk-26.04/.hyhal/hydm/lib", "/opt/mpi/lib",
        "/workspace/CompQSim/third-party/hipSZ/install/lib"])
    os.sched_setaffinity(0, set(range(152,160)))
    rows = []
    current = None
    try:
        for index, case in enumerate(cases):
            order = ["triangle", "square_sum"] if index % 2 == 0 else ["square_sum", "triangle"]
            for variant in order:
                current = dict(case=case["case"], variant=variant)
                identity = runners[variant]
                require(sha(identity["path"]) == identity["sha256"], "runner changed during matrix")
                run_dir = args.out / "runs" / (case["case"] + "." + variant)
                run_dir.mkdir(parents=True)
                output = run_dir / "runner.jsonl"
                command = command_for(case, identity["path"], variant, output)
                print(json.dumps(dict(status="RUN", **current)), flush=True)
                rc, timeout, duration, stdout, _ = run_process(command, args.timeout, run_dir / "run")
                require(not timeout, "native benchmark timed out")
                record = read_runner_record(output, stdout)
                row = validate_result(record, case, variant, rc)
                row.update(return_code=rc, process_wall_seconds=duration)
                save(run_dir / "validated.json", row)
                rows.append(row)
                save(args.out / "summary.json", make_summary(rows))
                print(json.dumps({k:row[k] for k in ("case","variant","status","compression_ratio",
                                                     "median_wall_ms","H_min")}), flush=True)
    except BaseException as error:
        save(args.out / "failure.json", dict(status="FAIL", active=current, completed_points=len(rows),
                                             exception=type(error).__name__, message=str(error)))
        raise
    require(len(rows) == 6, "incomplete paired matrix")
    save(args.out / "completion.json", dict(status="COMPLETE", finished_utc=utc(), points=6,
        formal_samples=18, H_failed_points=sum(r["status"] == "accuracy_failed" for r in rows),
        baseline_binary_unchanged=sha(args.baseline) == frozen["runner_sha256"]))


if __name__ == "__main__":
    main()
