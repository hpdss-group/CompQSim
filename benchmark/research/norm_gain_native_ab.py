#!/usr/bin/env python3
"""Small paired test of terminal FP32 norm compensation on rejection only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import firstcap_native_ab as f
import log_interpolation_native_ab as log_ab
import norm_gain_audit as audit
import quantizer_fix_native_ab as q
import square_sum_native_ab as b

ROOT = b.ROOT
REVISION = "7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8"
SOURCES = (
    "CMakeLists.txt", "cmake/hippfpl.cmake", "include/compqsim/result.hpp",
    "src/compression/error_control.cpp", "src/compression/dynamic_lambda.hpp",
    "src/compression/norm_gain.hpp", "src/runtime/window_driver.cpp",
    "src/runtime/distributed_result.cpp", "src/state/compressed_state.hpp",
    "src/state/compressed_state.cpp", "src/backend/hip/planar_codec.hip",
    "benchmark/circuit/circuit_bench.cpp", "benchmark/research/norm_gain_native_ab.py",
    "benchmark/research/norm_gain_audit.py", "benchmark/research/square_sum_native_ab.py",
    "benchmark/research/firstcap_native_ab.py", "benchmark/research/log_interpolation_native_ab.py",
    "benchmark/research/quantizer_fix_native_ab.py", "tests/unit/norm_gain_research_tests.cpp",
    "tests/unit/state_gain_tests.cpp", "tests/hip/result_gain_tests.cpp",
)


def identity(path, label, dependency):
    info = log_ab.identity(path, True, dependency)
    cfg = q.cache_values(Path(info["original_cache"]))
    for flag in ("BUDGET_FEEDBACK", "TERMINAL_FEEDBACK"):
        b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_" + flag) == "ON", flag + " changed")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_TERMINAL_NORM_GAIN") ==
              ("ON" if label == "candidate" else "OFF"), "norm gain switch mismatch")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP") == "2", "growth cap changed")
    snapshot = path.parent / "source-snapshots/sha256.json"
    info["build_sources"] = json.loads(snapshot.read_text())
    return info


def report(rows, cases, pairs):
    indexed = {(r["case"], r["label"]): r for r in rows}
    comparisons = []
    for c in cases:
        old, new = (indexed.get((c["case"], label)) for label in ("baseline", "candidate"))
        if old is None or new is None:
            continue
        comparisons.append(dict(case=c["case"], stages=old["stages"],
            baseline_ratio=old["compression_ratio"], candidate_ratio=new["compression_ratio"],
            baseline_bytes=old["serialized_bytes_mean"], candidate_bytes=new["serialized_bytes_mean"],
            packet_change_pct=100*(new["serialized_bytes_mean"]/old["serialized_bytes_mean"]-1),
            baseline_ms=old["median_wall_ms"], candidate_ms=new["median_wall_ms"],
            time_change_pct=100*(new["median_wall_ms"]/old["median_wall_ms"]-1),
            baseline_verification_ms=old["median_verification_ms"],
            candidate_verification_ms=new["median_verification_ms"],
            baseline_H_min=old["H_min"], candidate_H_min=new["H_min"],
            baseline_rejections=[s["codec_work"]["rejected_trials"] for s in old["samples"]],
            candidate_rejections=[s["codec_work"]["rejected_trials"] for s in new["samples"]],
            both_H_pass=old["status"] == new["status"] == "success"))
    return dict(schema="compqsim.terminal-norm-gain/1", points=len(rows),
        formal_samples=sum(len(r["samples"]) for r in rows),
        H_failed_points=sum(r["status"] != "success" for r in rows),
        rows=rows, comparisons=comparisons, pair_audits=pairs,
        timing_scope="simulate median of three; result reads and full FP64 raw-H verification separately timed",
        verification_scope="includes query/decode/FP32 gain and CPU reference overlap; not isolated gain cost",
        packet_scope="complete final FP32 AoS blocks plus four bytes global gain metadata when nonidentity",
        limitation="final-stage only; empirical RSS model; no general fidelity guarantee")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", choices=("ghz", "remaining", "all"), required=True)
    ap.add_argument("--timeout", type=float, default=180)
    args = ap.parse_args()
    b.require(not args.out.exists(), "new output directory required")
    b.require(0 < args.timeout <= 600, "bounded timeout required")
    all_cases, banks = f.cases_and_banks()
    cases = [c for c in all_cases if args.suite == "all" or
             ("ghz" in c["case"]) == (args.suite == "ghz")]
    dep = q.dependency_identity(Path("/workspace/hipPFPL-quantizer-fix"))
    b.require(dep["revision"] == REVISION, "PQG2 dependency changed")
    runners = {label: identity(path.resolve(), label, dep) for label, path in
               (("baseline", args.baseline), ("candidate", args.candidate))}
    b.require(runners["baseline"]["sha256"] != runners["candidate"]["sha256"], "identical binaries")
    sources = {name: b.sha(ROOT/name) for name in SOURCES}
    for info in runners.values():
        b.require(all(sources.get(name) == digest for name, digest in info["build_sources"].items()),
                  "build source snapshot mismatch")
    args.out.mkdir(parents=True)
    for label, info in runners.items():
        dest = args.out/"binaries"/label
        dest.mkdir(parents=True)
        shutil.copy2(info["original_path"], dest/"compqsim_circuit_bench")
        shutil.copy2(info["original_cache"], dest/"CMakeCache.txt")
        info["path"] = str((dest/"compqsim_circuit_bench").resolve())
    b.save(args.out/"manifest.json", dict(cases=cases, case_banks=banks, runners=runners,
        dependency=dep, source_sha256=sources, git_head=q.git(ROOT,"rev-parse","HEAD"),
        created_utc=b.utc(), physical_gpu=2, cpu_affinity=list(range(152,160)),
        warmup=1, repeats=3, expected_points=2*len(cases), expected_formal_samples=6*len(cases),
        changed_variable="rescue rejected terminal candidates with real FP32 gain only when both corrected endpoints pass; same v3 feedback and PQG2",
        order="paired same-card, reversed on odd cases", planner="native automatic"))
    os.environ.update(ROCR_VISIBLE_DEVICES="2", HIP_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", HSA_FORCE_FINE_GRAIN_PCIE="1")
    os.environ["LD_LIBRARY_PATH"] = ":".join(["/opt/dtk-26.04/hip/lib", "/opt/dtk-26.04/lib",
        "/opt/dtk-26.04/.hyhal/hydm/lib", "/opt/mpi/lib",
        "/workspace/CompQSim/third-party/hipSZ/install/lib"])
    os.sched_setaffinity(0, set(range(152,160)))
    rows, pairs, records, current = [], [], {}, None
    try:
        for i, case in enumerate(cases):
            for label in (("baseline","candidate") if i%2 == 0 else ("candidate","baseline")):
                current = dict(case=case["case"], label=label)
                print(json.dumps(dict(status="RUN", **current)), flush=True)
                info = runners[label]
                b.require(b.sha(info["path"]) == info["sha256"], "binary changed")
                b.require(all(b.sha(ROOT/p) == v for p,v in sources.items()), "source changed")
                dest = args.out/"runs"/case["case"]/label
                dest.mkdir(parents=True)
                output = dest/"runner.jsonl"
                cmd = b.command_for(case, info["path"], label, output)
                b.save(dest/"command.json", cmd)
                rc, timeout, seconds, stdout, _ = b.run_process(cmd,args.timeout,dest/"run")
                b.require(not timeout and rc in (0,3), "timeout or infrastructure failure")
                record = b.read_runner_record(output,stdout)
                row = audit.audit_record(record,label,case)
                b.require((rc == 0) == (row["status"] == "success"), "H and exit code disagree")
                row.update(return_code=rc, process_wall_seconds=seconds)
                b.save(dest/"validated.json",row)
                rows.append(row)
                records[(case["case"],label)] = record
                if all((case["case"], k) in records for k in ("baseline","candidate")):
                    pairs.append(audit.audit_pair(records[(case["case"],"baseline")],
                                                   records[(case["case"],"candidate")],case))
                summary = report(rows,cases,pairs)
                b.save(args.out/"summary.json",summary)
                print(json.dumps({k:row[k] for k in ("case","label","status","compression_ratio",
                    "median_wall_ms","median_verification_ms","H_min")}),flush=True)
    except BaseException as error:
        b.save(args.out/"failure.json",dict(active=current,completed_points=len(rows),error=repr(error)))
        raise
    b.save(args.out/"completion.json",dict(status="COMPLETE",points=len(rows),formal_samples=3*len(rows),
        H_failed_points=sum(r["status"] != "success" for r in rows),finished_utc=b.utc()))


if __name__ == "__main__":
    main()
