#!/usr/bin/env python3
"""Four-case native-planner old/new FP32 quantizer comparison.

The triangle and empirical RSS arms retain cap2, native segmentation, FP32
AoS, PFPLraw, full FP64-reference raw H, one warmup and three formal repeats.
No build, reference generation, hardware management or parameter search.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import square_sum_native_ab as b

ROOT = b.ROOT
OLD = ROOT / "build/research-growth-cap/native-01"
OLD_REVISION = "b8e1945a68d82666786e8af181a060dc2a3d6159"
CASES = (
    "qft_approx_forward_max_distance_6_ghz_n24",
    "qft_exact_inverse_ghz_n24",
    "qaoa_regular3_n24_p2_s29",
    "vqe_scaling_vqe_su2_n24_r3_s29",
)
ARMS = ("triangle.old", "triangle.new", "square_sum.old", "square_sum.new")


def git(path, *args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={path}", "-C", str(path), *args],
        text=True,
    ).strip()


def cache_values(path):
    result = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith(("#", "//")) and "=" in line:
            key, value = line.split("=", 1)
            result[key.split(":", 1)[0]] = value
    return result


def selected_cases():
    bank = {}
    manifests = []
    for relative in ("build/research-growth-cap/expanded-01/manifest.json",
                     "build/research-square-sum/expanded-01/manifest.json"):
        path = ROOT / relative
        manifests.append(dict(path=str(path), sha256=b.sha(path)))
        for case in json.loads(path.read_text())["cases"]:
            if case["case"] in bank:
                b.require(bank[case["case"]]["qasm_sha256"] == case["qasm_sha256"],
                          "conflicting case banks")
            bank[case["case"]] = case
    cases = [bank[name] for name in CASES]
    for case in cases:
        b.require(case["qubits"] == 24 and case["family"] != "BV", "scope changed")
        b.require(case["plan"]["stages"] > 1 and case["plan"]["block_qubits"] == 16
                  and case["plan"]["group_qubits"] == 22, "native multistage plan changed")
        for key in ("qasm", "reference", "sidecar"):
            b.require(b.sha(case[key]) == case[key + "_sha256"], f"{key} hash changed")
        b.require(Path(case["reference"]).stat().st_size == 16 * (1 << 24),
                  "FP64 reference size changed")
        b.require("qasm_sha256: " + case["qasm_sha256"] in
                  Path(case["sidecar"]).read_text().splitlines(), "sidecar QASM identity mismatch")
        if "reference_metadata" in case:
            b.require(case["reference_metadata"]["identity"]["qasm_sha256"] ==
                      case["qasm_sha256"], "reference QASM identity mismatch")
    b.require(len({case["qasm_sha256"] for case in cases}) == len(CASES),
              "duplicate QASM case")
    return cases, manifests


def dependency_identity(path):
    path = path.resolve()
    revision = git(path, "rev-parse", "HEAD")
    status = git(path, "status", "--porcelain", "--untracked-files=all", "--",
                 "src", "include", "codecs", "makefile")
    b.require(not status, f"native dependency must be committed and clean: {path}")
    return dict(path=str(path), revision=revision, native_status=status)


def runner_identity(path, accumulation, codec_version, dependency, frozen):
    path = path.resolve()
    b.require(path.is_file(), f"runner missing: {path}")
    cache = path.parent / "CMakeCache.txt"
    cfg = cache_values(cache)
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM", "OFF") ==
              ("ON" if accumulation == "square_sum" else "OFF"), "accumulation cache mismatch")
    b.require(cfg.get("COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP", "2") == "2",
              "growth cap must remain 2")
    for switch in ("COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH",
                   "COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA"):
        b.require(cfg.get(switch, "OFF") == "OFF", f"unexpected {switch}")
    b.require(Path(cfg["COMPQSIM_HIPPFPL_SOURCE_DIR"]).resolve() == Path(dependency["path"]),
              "dependency source differs from build cache")
    checksum = b.sha(path)
    old_identity = frozen["runners"][accumulation + ".cap2"]
    if codec_version == "old":
        b.require(checksum == old_identity["sha256"], "frozen old runner changed")
        b.require(b.sha(cache) == old_identity["cache_sha256"], "frozen old cache changed")
        b.require(dependency["revision"] == OLD_REVISION, "old dependency revision changed")
    else:
        b.require(checksum != old_identity["sha256"], "new runner equals old runner")
        b.require(dependency["revision"] != OLD_REVISION, "new dependency has no committed fix")
    return dict(original_path=str(path), original_cache=str(cache), sha256=checksum,
                cache_sha256=b.sha(cache), accumulation=accumulation,
                codec_version=codec_version, dependency=dependency)


def summary(rows):
    by_key = {(row["case"], row["label"]): row for row in rows}
    comparisons = []
    for name in CASES:
        for accumulation in ("triangle", "square_sum"):
            old = by_key.get((name, accumulation + ".old"))
            new = by_key.get((name, accumulation + ".new"))
            if old is None or new is None:
                continue
            comparisons.append(dict(
                case=name, accumulation=accumulation, stages=old["stages"],
                old_ratio=old["compression_ratio"], new_ratio=new["compression_ratio"],
                old_bytes=old["serialized_bytes_mean"], new_bytes=new["serialized_bytes_mean"],
                packet_change_pct=100 * (new["serialized_bytes_mean"] /
                                         old["serialized_bytes_mean"] - 1),
                old_ms=old["median_wall_ms"], new_ms=new["median_wall_ms"],
                time_change_pct=100 * (new["median_wall_ms"] / old["median_wall_ms"] - 1),
                old_H_min=old["H_min"], new_H_min=new["H_min"],
                both_H_pass=old["status"] == new["status"] == "success",
                old_rejections=[s["codec_work"]["rejected_trials"] for s in old["samples"]],
                new_rejections=[s["codec_work"]["rejected_trials"] for s in new["samples"]],
                old_exact=[s["codec_work"]["accepted_exact_trials"] for s in old["samples"]],
                new_exact=[s["codec_work"]["accepted_exact_trials"] for s in new["samples"]],
            ))
    return dict(schema="compqsim.quantizer-fix-native-ab/1", points=len(rows),
                formal_samples=sum(len(row["samples"]) for row in rows),
                H_failed_points=sum(row["status"] != "success" for row in rows),
                rows=rows, comparisons=comparisons,
                timing_scope="native simulate median of three; external full-reference H excluded",
                packet_scope="complete serialized final FP32 complex state, including metadata",
                limitation="four selected circuits; square sum remains an empirical model")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-triangle", type=Path, required=True)
    parser.add_argument("--new-square-sum", type=Path, required=True)
    parser.add_argument("--new-dependency", type=Path,
                        default=Path("/workspace/hipPFPL-quantizer-fix"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    b.require(not out.exists(), "new output directory required; prior evidence is retained")
    b.require(0 < args.timeout <= 600, "timeout must be in (0,600]")
    cases, banks = selected_cases()
    frozen_path = OLD / "manifest.json"
    frozen = json.loads(frozen_path.read_text())
    deps = dict(old=dependency_identity(Path("/workspace/hipPFPL-dcu")),
                new=dependency_identity(args.new_dependency))
    candidates = {"triangle": args.new_triangle, "square_sum": args.new_square_sum}
    runners = {}
    for accumulation in ("triangle", "square_sum"):
        for version in ("old", "new"):
            path = (OLD / "binaries" / (accumulation + ".cap2") / "compqsim_circuit_bench"
                    if version == "old" else candidates[accumulation])
            runners[accumulation + "." + version] = runner_identity(
                path, accumulation, version, deps[version], frozen)
    out.mkdir(parents=True)
    for label, identity in runners.items():
        dest = out / "binaries" / label
        dest.mkdir(parents=True)
        for src, filename in ((identity["original_path"], "compqsim_circuit_bench"),
                              (identity["original_cache"], "CMakeCache.txt")):
            shutil.copy2(src, dest / filename)
        identity["path"] = str(dest / "compqsim_circuit_bench")
        identity["cache_path"] = str(dest / "CMakeCache.txt")
        b.require(b.sha(identity["path"]) == identity["sha256"], "runner copy changed")
    sources = ("CMakeLists.txt", "cmake/hippfpl.cmake", "src/compression/error_control.cpp",
               "src/runtime/window_driver.cpp", "src/backend/hip/planar_codec.hip",
               "benchmark/circuit/circuit_bench.cpp", "benchmark/research/square_sum_native_ab.py",
               "benchmark/research/quantizer_fix_native_ab.py")
    manifest = dict(schema="compqsim.quantizer-fix-native-ab/1", created_utc=b.utc(),
        cases=cases, runners=runners, dependencies=deps, case_banks=banks,
        frozen_manifest_sha256=b.sha(frozen_path), physical_gpu=2,
        cpu_affinity=list(range(152, 160)), warmup=1, repeats=3,
        expected_points=16, expected_formal_samples=48,
        order="four arms rotate by case index", planner="native automatic, no overrides",
        git_head=git(ROOT, "rev-parse", "HEAD"),
        source_sha256={p: b.sha(ROOT / p) for p in sources}, status="PLANNED")
    b.save(out / "manifest.json", manifest)
    print(json.dumps(dict(status="PLANNED", points=16, formal_samples=48)), flush=True)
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
            order = ARMS[index % 4:] + ARMS[:index % 4]
            for label in order:
                accumulation, version = label.split(".")
                current = dict(case=case["case"], label=label)
                print(json.dumps(dict(status="RUN", **current)), flush=True)
                info = runners[label]
                b.require(b.sha(info["path"]) == info["sha256"], "runner changed")
                b.require(b.sha(info["cache_path"]) == info["cache_sha256"], "cache changed")
                dest = out / "runs" / case["case"] / label
                dest.mkdir(parents=True)
                output = dest / "runner.jsonl"
                cmd = b.command_for(case, info["path"], label, output)
                b.save(dest / "command.json", cmd)
                rc, timeout, seconds, stdout, _ = b.run_process(cmd, args.timeout, dest / "run")
                b.require(not timeout, "native benchmark timed out")
                record = b.read_runner_record(output, stdout)
                cfg = record["config"]
                b.require(cfg.get("research_fidelity_growth_cap", 2) == 2, "growth cap changed")
                b.require(cfg.get("research_fidelity_parameter_search", "fixed_growth_cap") ==
                          "fixed_growth_cap", "unexpected budget search")
                b.require(cfg.get("research_fidelity_dynamic_lambda", "off") == "off",
                          "unexpected dynamic lambda")
                row = b.validate_result(record, case, accumulation, rc)
                row.update(label=label, quantizer=version, return_code=rc,
                           process_wall_seconds=seconds)
                rows.append(row)
                b.save(dest / "validated.json", row)
                report = summary(rows)
                b.save(out / "summary.json", report)
                b.save(out / "comparison.json", {k: v for k, v in report.items() if k != "rows"})
                print(json.dumps({k: row[k] for k in ("case", "label", "status",
                                  "compression_ratio", "median_wall_ms", "H_min")}), flush=True)
    except BaseException as error:
        b.save(out / "failure.json", dict(active=current, completed_points=len(rows), error=repr(error)))
        raise
    b.require(len(rows) == 16, "incomplete native matrix")
    b.save(out / "completion.json", dict(status="COMPLETE", points=16, formal_samples=48,
        H_failed_points=sum(row["status"] != "success" for row in rows), finished_utc=b.utc()))


if __name__ == "__main__":
    main()
