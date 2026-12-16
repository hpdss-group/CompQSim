#!/usr/bin/env python3
"""20-qubit multicard acceptance experiment (plan v4 section 6.3).

Runs the reviewer synth.qasm input at b=16/g=18 across np x strategy x repeats
with COMPQSIM_NORM_AUDIT=1, verifies the FP64 reference against the committed
SHA256SUMS, records H/F/norm/phase/CR and the per-stage norm decomposition, and
applies the section 1.2 acceptance rules.

The acceptance protocol is pinned to the synth input (b=16/g=18,
EXPECTED_STAGES=12): --qasm/--ref-info/--hashes only locate files; the
geometry and stage count do not follow the input.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from _bench_common import last_json_record, sha256_file

ROOT = Path(__file__).resolve().parents[3]
CORPUS = ROOT / "tests/data/qasm/corpus/multicard"
# Plan stage count for the pinned synth geometry (n=20, b=16, g=18), fixed by
# the acceptance protocol: planner changes must update this deliberately.
EXPECTED_STAGES = 12




def find_binary(name: str, explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"missing binary: {path}")
        return path
    for directory in ("build/hip-release", "build/dtk-hip-release",
                      "build/hip-debug", "build/dtk-hip-debug"):
        path = ROOT / directory / name
        if path.exists():
            return path
    raise SystemExit(f"cannot find {name}; build the HIP targets first")


def read_hashes(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        result[name.strip()] = digest
    return result


def parse_record(jsonl: Path, stdout: str) -> dict:
    candidates = []
    if jsonl.exists():
        candidates.extend(reversed(jsonl.read_text().splitlines()))
    candidates.extend(reversed(stdout.splitlines()))
    record = last_json_record(candidates, ("run", "timing"))
    if record is None:
        raise RuntimeError("benchmark produced no JSON record")
    return record


def gate_tolerance(gate_count: int) -> float:
    # Mirrors tests/support/fp32_tolerance.hpp (independent FP32 execution
    # budget, fixed before observing this experiment's results).
    return 1e-5 if gate_count <= 32 else 1e-4


def profile_config(profile: str) -> dict:
    soa = profile.endswith("-soa")
    return {
        "codec": "native",
        "fidelity_profile": profile,
        "fidelity_accumulation": "rss_empirical" if profile.startswith("rss-") else "triangle",
        "fidelity_layout": "planar" if soa else "interleaved",
        "workspace_layout": "soa" if soa else "aos",
    }


def runner_identity_errors(record: dict, np: int, profile: str,
                           block_qubits: int, group_qubits: int,
                           budget: float) -> list[str]:
    errors = []
    session = record.get("session") or {}
    if type(session.get("ranks")) is not int or session.get("ranks") != np:
        errors.append(f"session.ranks={session.get('ranks')!r}, expected {np}")
    config = record.get("config") or {}
    expected = profile_config(profile)
    expected.update({
        "block_qubits": block_qubits,
        "group_qubits": group_qubits,
        "fidelity_budget": budget,
        "fidelity_target": 1.0 - budget,
        "verify_mode": "ref",
    })
    for key, value in expected.items():
        if config.get(key) != value:
            errors.append(f"config.{key}={config.get(key)!r}, expected {value!r}")
    return errors


def inspect_rep(rep: dict, profile: str, budget: float, ops: int) -> dict:
    verification = rep.get("verification", {})
    trials = rep.get("compression_trials", [])
    codec_work = rep.get("codec_work", {})
    storage = rep.get("storage", {})
    def num(value):
        return value if finite_number(value) else float("nan")
    def finite_number(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))
    gates = [num(t.get("gate_log_norm_ratio")) for t in trials]
    codecs = [num(t.get("codec_log_norm_ratio")) for t in trials]
    angles = [num(t.get("angle")) for t in trials]
    log_norms = [num(t.get("log_norm")) for t in trials]
    errors = [num(t.get("relative_l2")) for t in trials]
    sum_gate = sum(gates)
    sum_codec = sum(codecs)
    norm = verification.get("norm")
    identity = None
    identity_error = None
    if isinstance(norm, (int, float)) and norm > 0:
        identity = math.log(norm * norm)
        identity_error = abs((sum_gate + sum_codec) - identity)
    verification_values = [verification.get(k) for k in ("H", "F", "norm", "phase")]
    stage_storage = rep.get("stage_storage", [])
    lossy_trials = [t for t in trials if t.get("exact") is False]
    checks = {
        # A degenerate all-exact run also yields good H/F; require exactly
        # EXPECTED_STAGES accepted trials (contiguous from stage 0, agreeing
        # with stage_storage), real native compression work, and stored
        # bytes below Raw.
        "trial_count": ([t.get("stage") for t in trials]
                        == list(range(EXPECTED_STAGES))
                        and [t.get("stage") for t in stage_storage]
                        == list(range(EXPECTED_STAGES))),
        # Every reported metric must be a finite number under both profiles
        # (RSS keeps its precision gate on H only, but NaN is never accepted).
        "finite_verification": all(finite_number(v)
                                   for v in verification_values),
        "verification_ranges": (
            finite_number(verification.get("H"))
            and 0.0 <= verification["H"] <= 1.0
            and finite_number(verification.get("F"))
            and 0.0 <= verification["F"] <= 1.0
            and finite_number(norm) and norm > 0.0),
        # The bench must actually have executed and passed reference
        # verification; a finite H alone does not prove verification ran.
        "verification": (verification.get("mode") == "ref"
                         and verification.get("ran") is True
                         and verification.get("evaluated") is True
                         and verification.get("passed") is True),
        # The final norm ratio must stay near 1 (the H gate bounds it only
        # loosely); a scaled-state bug must not pass on H/F alone.
        "final_norm": (finite_number(norm) and abs(norm - 1.0) <= 0.01),
        "native_compress_calls": (type(codec_work.get("native_compress_calls")) is int
                                  and codec_work["native_compress_calls"] > 0),
        # At least half the stages must be genuinely lossy, and none may be
        # an exact fallback (envelope-not-constructible): one-of-twelve
        # lossy stages does not demonstrate the compression path.
        "lossy_trials": (bool(trials)
                         and len(lossy_trials) >= (len(trials) + 1) // 2
                         and not any(t.get("exact_fallback") for t in trials)),
        # Each lossy stage must retain native encoded streams in its final
        # committed result (encoder calls alone can be discarded).
        "native_retained_streams": (bool(lossy_trials)
                                    and all(type(t.get("native_planes")) is int
                                            and t["native_planes"] > 0
                                            for t in lossy_trials)),
        "lossy_storage": (finite_number(storage.get("serialized_state_bytes"))
                          and finite_number(storage.get("raw_state_bytes"))
                          and storage["serialized_state_bytes"] < storage["raw_state_bytes"]),
        "reconstruction_error": (all(math.isfinite(v) and v >= 0.0 for v in errors)
                                 and any(errors[i] > 0.0
                                         for i, t in enumerate(trials)
                                         if t.get("exact") is False)),
        "finite_metrics": all(math.isfinite(v) for v in
                              (sum_gate, sum_codec, *angles, *log_norms, *errors)),
    }
    h = verification.get("H")
    if not finite_number(h) or not (0.0 <= h <= 1.0):
        checks["h_gate"] = False
    else:
        checks["h_gate"] = h >= 1.0 - budget
    # Norm reconstruction must respect each stage's own certificate interval.
    stage_certificates = True
    expected_input_gain = 1.0
    for trial in trials:
        log_norm = trial.get("log_norm")
        if not finite_number(log_norm):
            stage_certificates = False
            break
        input_gain = trial.get("input_reconstruction_gain")
        gain_active = trial.get("norm_gain_active")
        if type(gain_active) is not bool:
            stage_certificates = False
            break
        reconstructed_gain = trial.get("reconstruction_gain")
        if (not finite_number(input_gain) or input_gain != expected_input_gain
                or not finite_number(reconstructed_gain) or reconstructed_gain <= 0.0):
            stage_certificates = False
            break
        expected_input_gain = reconstructed_gain
        if gain_active:
            lower = trial.get("norm_gain_log_norm_lower")
            upper = trial.get("norm_gain_log_norm_upper")
            unscaled_log_norm = trial.get("unscaled_log_norm")
            if not (finite_number(lower) and finite_number(upper)
                    and finite_number(unscaled_log_norm)
                    and lower <= log_norm <= upper):
                stage_certificates = False
                break
            reconstructed_center = unscaled_log_norm + 2.0 * math.log(reconstructed_gain)
            if not (finite_number(reconstructed_center)
                    and lower <= reconstructed_center <= upper):
                stage_certificates = False
                break
        elif reconstructed_gain != 1.0:
            # An enabled gain is recorded in reconstruction_gain; masking the
            # flag to false must not bypass the gain certificate.
            stage_certificates = False
            break
        lower = trial.get("certificate_lower")
        upper = trial.get("certificate_upper")
        if not (finite_number(lower) and finite_number(upper)
                and 0.0 <= lower <= upper):
            stage_certificates = False
            break
    checks["stage_norm_certificate"] = stage_certificates
    identity_tolerance = 1e-6
    checks["norm_identity"] = (identity_error is not None and
                               identity_error <= identity_tolerance)
    tau = gate_tolerance(ops)
    phase = verification.get("phase", 0.0)
    # The synth circuit has no analytic phase target: the overlap phase is a
    # recorded metric. Dedicated analytic phase circuits carry the phase gate.
    checks["phase"] = finite_number(phase)
    sum_angle = sum(angles)
    f = verification.get("F")
    model_triangle = math.cos(sum_angle + math.acos(1.0 - tau)) ** 2
    angles_rss = [abs(a) for a in angles]
    model_rss = math.cos(math.hypot(*angles_rss)) ** 2 if angles_rss else 1.0
    if profile.startswith("triangle"):
        checks["triangle_fidelity"] = finite_number(f) and f >= model_triangle
    else:
        # RSS only hard-gates H; F must still be finite (checked above) and
        # the model deviation is reported.
        checks["triangle_fidelity"] = finite_number(f)
    return {
        "H": h,
        "F": f,
        "norm": norm,
        "phase": phase,
        "l2_phase_aligned": verification.get("l2_phase_aligned"),
        "sum_angle": sum_angle,
        "triangle_model_fidelity": model_triangle,
        "rss_model_fidelity": model_rss,
        "rss_model_deviation": (f - model_rss)
            if isinstance(f, (int, float)) and math.isfinite(f) else None,
        "gate_log_norm_ratio": sum_gate,
        "codec_log_norm_ratio": sum_codec,
        "norm_identity_log": identity,
        "norm_identity_error": identity_error,
        "compression_ratio": rep.get("stage_compression_ratio_mean"),
        "aliases_committed": codec_work.get("aliases_committed", 0),
        "aliases_cross_rank_committed": codec_work.get("aliases_cross_rank_committed", 0),
        "stages": len(trials),
        "checks": checks,
        "passed": all(checks.values()),
    }


def summarize(values: list[float]) -> dict:
    finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    if not finite:
        return {"min": None, "mean": None, "max": None}
    return {"min": min(finite), "mean": sum(finite) / len(finite), "max": max(finite)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qasm", default=str(CORPUS / "synth.qasm"))
    parser.add_argument("--ref-info", default=str(CORPUS / "synth.ref-info"))
    parser.add_argument("--hashes", default=str(CORPUS / "SHA256SUMS"))
    parser.add_argument("--reference", default="")
    parser.add_argument("--np", default="1,2,4")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--profiles", default="triangle-aos,rss-aos")
    parser.add_argument("--budget", type=float, default=0.001)
    parser.add_argument("--bench", default="")
    parser.add_argument("--reference-export", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    qasm = Path(args.qasm).resolve()
    ref_info = json.loads(Path(args.ref_info).read_text())
    hashes = read_hashes(Path(args.hashes))
    if sha256_file(qasm) != hashes.get(qasm.name):
        raise SystemExit(f"SHA256 mismatch for {qasm}")
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.out) if args.out else ROOT / "exp/results" / f"multicard-{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    reference = Path(args.reference) if args.reference else out_dir / "synth.ref"
    if not reference.exists():
        exporter = find_binary("compqsim_reference_export", args.reference_export)
        command = [str(exporter), "--qasm", str(qasm), "--out", str(reference)]
        run = subprocess.run(command, capture_output=True, text=True)
        if run.returncode != 0:
            raise SystemExit(f"reference export failed: {run.stderr.strip()}")
    if sha256_file(reference) != hashes.get("synth.ref"):
        raise SystemExit(f"SHA256 mismatch for generated reference {reference}")

    bench = find_binary("compqsim_circuit_bench", args.bench)
    block_qubits = int(ref_info.get("block_qubits", 16))
    # The FP64 reference is independent of the execution grouping; the
    # acceptance protocol fixes the 12-stage b=16/g=18 geometry.
    group_qubits = 18
    ops = int(ref_info.get("num_ops", 0))
    if block_qubits != 16:
        raise SystemExit("acceptance expects synth block_qubits=16")
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    ranks = [int(v) for v in args.np.split(",") if v.strip()]
    if not profiles:
        raise SystemExit("acceptance requires at least one profile")
    if not ranks:
        raise SystemExit("acceptance requires at least one rank in --np")
    if args.repeats <= 0:
        raise SystemExit("acceptance requires positive --repeats")

    records = []
    metrics_rows = []
    reported_pairs = set()
    overall_ok = True
    expected_pairs = {(np, profile) for np in ranks for profile in profiles}
    for np in ranks:
        for profile in profiles:
            label = f"multicard-np{np}-{profile}"
            jsonl = out_dir / f"{label}.jsonl"
            log_base = out_dir / label
            command = [
                "bash", str(ROOT / "tests/mpi/run_mpi.sh"), str(np), str(bench),
                "--qasm", str(qasm),
                "--fidelity-profile", profile,
                "--block-qubits", str(block_qubits),
                "--group-qubits", str(group_qubits),
                "--fidelity-budget", repr(args.budget),
                "--warmup", "0", "--repeats", str(args.repeats),
                "--verify", "ref", "--fidelity-min", "0", "--norm-tol", "1e9",
                "--state-file", str(reference), "--state-format", "binary-fp64",
                "--label", label, "--out", str(jsonl),
            ]
            env = dict(os.environ)
            env["COMPQSIM_NORM_AUDIT"] = "1"
            env["COMPQSIM_MPI_TIMEOUT"] = str(args.timeout)
            # The bench appends to --out; remove any stale record so the
            # parse below can only see this invocation's output.
            jsonl.unlink(missing_ok=True)
            started = time.time()
            run = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                 text=True, timeout=args.timeout + 300)
            wall = time.time() - started
            log_base.with_suffix(".stdout").write_text(run.stdout)
            log_base.with_suffix(".stderr").write_text(run.stderr)
            if run.returncode != 0:
                overall_ok = False
                records.append({"np": np, "profile": profile, "status": "failed",
                                "returncode": run.returncode, "wall_s": wall,
                                "stderr_tail": run.stderr[-2000:]})
                continue
            record = parse_record(jsonl, run.stdout)
            identity_errors = runner_identity_errors(
                record, np, profile, block_qubits, group_qubits, args.budget)
            identity_ok = not identity_errors
            reported_pairs.add((
                (record.get("session") or {}).get("ranks"),
                (record.get("config") or {}).get("fidelity_profile")))
            raw_reps = record.get("timing", {}).get("reps", [])
            # ref-info "stages" counts reference-export spans, not plan
            # stages; the fixed acceptance geometry plans EXPECTED_STAGES.
            reps = [inspect_rep(rep, profile, args.budget, ops)
                    for rep in raw_reps]
            passed = (identity_ok
                      and record.get("run", {}).get("status") == "success"
                      and len(raw_reps) == args.repeats and bool(reps)
                      and all(rep["passed"] for rep in reps))
            if not passed:
                overall_ok = False
            aggregate = {
                "status": record.get("run", {}).get("status"),
                "passed": passed,
                "identity_ok": identity_ok,
                "identity_errors": identity_errors,
                "repeats": len(reps),
                "repeats_ok": len(raw_reps) == args.repeats,
                "aliases_committed": summarize(
                    [float(r["aliases_committed"]) for r in reps]),
                "aliases_cross_rank_committed": summarize(
                    [float(r["aliases_cross_rank_committed"]) for r in reps]),
                "H": summarize([r["H"] for r in reps]),
                "F": summarize([r["F"] for r in reps]),
                "norm": summarize([r["norm"] for r in reps]),
                "phase": summarize([r["phase"] for r in reps]),
                "sum_angle": summarize([r["sum_angle"] for r in reps]),
                "norm_identity_error_max": max(
                    (r["norm_identity_error"] for r in reps
                     if r["norm_identity_error"] is not None), default=None),
                "rss_model_deviation": summarize(
                    [r["rss_model_deviation"] for r in reps
                     if r["rss_model_deviation"] is not None]),
                "compression_ratio": summarize(
                    [r["compression_ratio"] for r in reps
                     if r["compression_ratio"] is not None]),
                "stages": sorted({r["stages"] for r in reps}),
                "failed_checks": sorted({
                    name for r in reps for name, ok in r["checks"].items() if not ok
                }),
            }
            for index, rep in enumerate(reps):
                metrics_rows.append({
                    "np": np, "profile": profile, "rep": index,
                    **{k: rep[k] for k in ("H", "F", "norm", "phase",
                                           "sum_angle", "gate_log_norm_ratio",
                                           "codec_log_norm_ratio",
                                           "norm_identity_error",
                                           "compression_ratio", "passed")},
                })
            records.append({"np": np, "profile": profile, "wall_s": wall,
                            "command": command, "aggregate": aggregate,
                            "log": str(log_base)})
            print(f"[np={np} {profile}] passed={passed} "
                  f"H={aggregate['H']['min']} F={aggregate['F']['min']} "
                  f"CR={aggregate['compression_ratio']['mean']} "
                  f"identity_err={aggregate['norm_identity_error_max']}")

    seen_pairs = {(record.get("np"), record.get("profile")) for record in records}
    if (seen_pairs != expected_pairs or reported_pairs != expected_pairs
            or len(records) != len(expected_pairs)):
        overall_ok = False

    summary = {
        "schema": "compqsim.multicard_acceptance/1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "inputs": {
            "qasm_sha256": sha256_file(qasm),
            "reference_sha256": sha256_file(reference),
            "repeats": args.repeats,
            "budget": args.budget,
            "np": ranks,
            "profiles": profiles,
            "block_qubits": block_qubits,
            "group_qubits": group_qubits,
        },
        "gate_tolerance_tau": gate_tolerance(ops),
        "passed": overall_ok,
        "records": records,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    with (out_dir / "metrics.csv").open("w", newline="") as stream:
        if metrics_rows:
            writer = csv.DictWriter(stream, fieldnames=list(metrics_rows[0].keys()))
            writer.writeheader()
            writer.writerows(metrics_rows)
    print(f"acceptance {'PASS' if overall_ok else 'FAIL'}: {out_dir}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
