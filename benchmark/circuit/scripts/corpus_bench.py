#!/usr/bin/env python3
"""Frozen-corpus, native-planner benchmark. Writes machine-readable evidence only."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import signal
import statistics
import subprocess
import sys
import time

from _bench_common import last_json_record, sha256_file


def read_runner_record(out_json: Path, stdout_text: str) -> dict | None:
    """优先读 runner 落盘记录;否则从 stdout 提取(UCX 等可能污染 stdout,
    只取以 '{' 开头且可解析的行,取最后一条)。"""
    if out_json.exists():
        try:
            lines = [l for l in out_json.read_text().splitlines() if l.strip()]
            return json.loads(lines[-1])
        except Exception:
            pass
    return last_json_record(reversed(stdout_text.splitlines()), ("run",))

def classify(rc: int, stderr_text: str, runner_record: dict | None,
             timed_out: bool) -> tuple:
    """返回 (status, failure_reason)。"""
    if timed_out:
        return "timeout", "wall-clock timeout exceeded"
    if runner_record is not None:
        status = runner_record.get("run", {}).get("status")
        if status == "success":
            return "success", ""
        if status == "accuracy_failed":
            return "accuracy_failed", runner_record.get("verification", {}).get(
                "fail_reason", "")
        if status:  # config_error / unsupported
            return status, runner_record.get("run", {}).get("fail_detail", "")
    m = re.findall(r"unrecoverable execution failure: (.*)", stderr_text)
    reason = m[-1].strip() if m else ""
    if "host memory budget" in stderr_text:
        return "host_budget", reason or "host memory budget exceeded"
    low = stderr_text.lower()
    if ("device memory budget" in stderr_text or "out of memory" in low
            or "outofmemory" in low.replace(" ", "") or "oom" in low.split()):
        return "device_budget", reason or "device memory/OOM"
    if rc == 0:
        return "success", ""
    if rc == 2:
        return "config_error", reason or "runner exit 2"
    if rc == 3:
        return "accuracy_failed", reason
    return "runtime_error", reason or f"mpirun exit {rc}"

ROOT = Path(__file__).resolve().parents[3]
PROFILES = ("triangle-aos", "rss-aos")
CODEC = "native"
ARCHIVED_PROFILES = ("triangle-aos", "triangle-soa", "rss-aos", "rss-soa")
ARCHIVED_CODECS = ("pfpl_raw", "pcodec")
GOOD_STATUSES = {"success", "accuracy_failed"}
OUTCOME_RETURN_CODES = {"success": 0, "accuracy_failed": 3}


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def git_identity():
    def command(*args):
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={ROOT}", *args], cwd=ROOT, text=True).strip()
    return {"commit": command("rev-parse", "HEAD"),
            "branch": command("branch", "--show-current"),
            "status": command("status", "--porcelain"),
            "tracked_diff_sha256": hashlib.sha256(
                command("diff", "HEAD", "--binary").encode()).hexdigest()}


def configurations():
    return [{"id": profile} for profile in PROFILES]


def selection_jobs(path):
    selection = json.loads(Path(path).read_text())
    dataset = Path(selection["dataset_root"]).resolve()
    flags_file = dataset / "source_quality_flags.csv"
    flags = set()
    if flags_file.exists():
        with flags_file.open(newline="") as stream:
            flags = {row["case"] for row in csv.DictReader(stream)}
    jobs = []
    seen = set()
    for source in selection["jobs"]:
        job = dict(source)
        if job["case"] in seen or job.get("is_alias"):
            raise ValueError("duplicate or alias circuit in selection")
        seen.add(job["case"])
        if job["qubits"] != 20 or job["family"] not in ("QAOA", "QFT", "BV", "VQE"):
            raise ValueError("this protocol only admits the four 20-qubit families")
        if job.get("global_phase", 0.0) != 0.0:
            raise ValueError("QASM sidecar global phase requires explicit adaptation")
        qasm = (dataset / job["qasm_path"]).resolve()
        if not qasm.is_relative_to(dataset) or sha256_file(qasm) != job["qasm_sha256"]:
            raise ValueError(f"QASM path/hash mismatch: {job['case']}")
        metadata = qasm.parent / "metadata.json"
        job["metadata_sha256"] = sha256_file(metadata)
        job["absolute_qasm"] = str(qasm)
        job["source_quality_flagged"] = job["case"] in flags
        job["view"] = ("source_quality_flagged" if job["case"] in flags else
                       "unoptimized" if job["parameter_status"] == "unoptimized_seeded" else
                       "primary" if job.get("primary_application_eligible") else "other")
        jobs.append(job)
    if len(jobs) != selection["count"]:
        raise ValueError("selection count mismatch")
    return selection, jobs


def pilot_jobs(jobs):
    chosen = []
    for family in ("QAOA", "QFT", "BV"):
        candidates = [j for j in jobs if j["family"] == family]
        chosen.append(sorted(candidates, key=lambda j: (j["gates"], j["case"]))[len(candidates)//2])
    for domain in ("physics", "chemistry"):
        candidates = [j for j in jobs if j["family"] == "VQE" and j["domain"] == domain
                      and not j["source_quality_flagged"]]
        chosen.append(max(candidates, key=lambda j: (j["gates"], j["case"])))
    candidates = [j for j in jobs if j["family"] == "VQE" and j["view"] == "unoptimized"]
    chosen.append(max(candidates, key=lambda j: (j["gates"], j["case"])))
    return chosen


def run_process(command, timeout, log_base):
    """Terminate only this newly created process group on timeout/interruption."""
    log_base.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(log_base.with_suffix(".command.json"), {"argv": command, "started_utc": utc()})
    started = time.monotonic()
    with log_base.with_suffix(".stdout").open("w") as out, \
            log_base.with_suffix(".stderr").open("w") as err:
        proc = subprocess.Popen(command, stdout=out, stderr=err, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
            rc, timed_out = proc.returncode, False
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            rc, timed_out = 124, True
    return (rc, timed_out, time.monotonic() - started,
            log_base.with_suffix(".stdout").read_text(),
            log_base.with_suffix(".stderr").read_text())


def unique_attempt(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(1, 10000):
        target = directory / f"attempt-{index:04d}"
        try:
            target.mkdir()
            return target
        except FileExistsError:
            continue
    raise RuntimeError("too many attempts")


def preflight(job, args):
    destination = Path(args.results) / "plans" / f"{job['case']}.json"
    identity = {"qasm_sha256": job["qasm_sha256"],
                "exporter_sha256": sha256_file(args.reference_exporter)}
    if destination.exists():
        saved = json.loads(destination.read_text())
        if saved["identity"] != identity:
            raise ValueError("preflight identity changed; use a new result directory")
        return saved["plan"]
    attempt = unique_attempt(Path(args.results) / "preflight-logs" / job["case"])
    command = [str(Path(args.reference_exporter).resolve()), "--qasm", job["absolute_qasm"],
               "--plan-only"]
    rc, timed_out, duration, stdout, stderr = run_process(command, args.reference_timeout, attempt / "plan")
    if rc:
        raise RuntimeError(f"preflight failed {job['case']}: rc={rc} {stderr[-500:]}")
    plan = json.loads(stdout)
    if plan["num_qubits"] != job["qubits"] or plan["num_ops"] != job["gates"]:
        raise ValueError(f"parsed circuit identity mismatch: {job['case']}")
    if plan["global_phase"] != job.get("global_phase", 0.0):
        raise ValueError("parsed global phase mismatch")
    atomic_json(destination, {"identity": identity, "plan": plan,
                              "command": command, "duration_s": duration})
    return plan


def ensure_reference(job, args):
    plan = preflight(job, args)
    directory = Path(args.reference_dir or (Path(args.results) / "references"))
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / f"{job['case']}.f64"
    metadata = directory / f"{job['case']}.json"
    identity = {"qasm_sha256": job["qasm_sha256"],
                "exporter_sha256": sha256_file(args.reference_exporter),
                "format": "binary-fp64-le-interleaved", "amplitudes": 1 << job["qubits"]}
    if metadata.exists():
        saved = json.loads(metadata.read_text())
        if (saved["identity"] != identity or not binary.is_file() or
                binary.stat().st_size != 16 * (1 << job["qubits"]) or
                sha256_file(binary) != saved["sha256"]):
            raise ValueError(f"reference identity/hash mismatch: {job['case']}")
        return binary, saved
    if binary.exists() or binary.with_suffix(binary.suffix + ".partial").exists():
        raise ValueError(f"unverified reference artifact retained: {binary}")
    attempt = unique_attempt(Path(args.results) / "reference-logs" / job["case"])
    command = [str(Path(args.reference_exporter).resolve()), "--qasm", job["absolute_qasm"],
               "--out", str(binary)]
    rc, timed_out, duration, stdout, stderr = run_process(command, args.reference_timeout, attempt / "reference")
    if rc:
        raise RuntimeError(f"reference failed {job['case']}: rc={rc} {stderr[-500:]}")
    stats = json.loads(stdout)
    if stats["reference_bytes"] != 16 * (1 << job["qubits"]):
        raise ValueError("reference byte count mismatch")
    saved = {"identity": identity, "sha256": sha256_file(binary), "stats": stats,
             "duration_s": duration, "command": command, "plan": plan}
    atomic_json(metadata, saved)
    return binary, saved


def benchmark_command(job, config, args, reference, output, meta):
    command = [args.mpirun, "-np", "1"]
    if os.geteuid() == 0:
        command.append("--allow-run-as-root")
    command.extend(args.mpirun_arg)
    command += [str(Path(args.runner).resolve()), "--qasm", job["absolute_qasm"],
                "--meta", str(meta), "--fidelity-profile", config["id"], "--codec", CODEC,
                "--fidelity-budget", repr(args.fidelity_budget), "--warmup", str(args.warmup),
                "--repeats", str(args.repeats), "--verify", "ref-h",
                "--state-format", "binary-fp64", "--state-file", str(reference),
                "--label", f"{job['case']}.{config['id']}", "--out", str(output)]
    return command


def classify_outcome(rc, stderr, runner_record, timed_out):
    # A printed success record cannot hide a crash during teardown/MPI finalize.
    if not timed_out and rc not in (0, 3):
        status, reason = classify(rc, stderr, None, False)
        return status, reason or f"process exited {rc}"
    return classify(rc, stderr, runner_record, timed_out)


def runner_compression_config(args):
    """读取 runner 探针的结构化输出;不经 mpirun,不启动 MPI/HIP 会话。"""
    command = [str(Path(args.runner).resolve()), "--print-compression-config"]
    proc = subprocess.run(command, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise ValueError(f"runner compression-config probe failed rc={proc.returncode}: "
                         f"{proc.stderr.strip()[-500:]}")
    description = last_json_record(reversed(proc.stdout.splitlines()), ("entries",))
    if description is None:
        raise ValueError("runner compression-config probe emitted no structured description")
    if not description.get("ok"):
        raise ValueError(f"runner compression configuration is invalid: "
                         f"{description.get('error', '')}")
    return description


def validate_config(record, config, args, plan, compression_config=None):
    actual = record["config"]
    if compression_config is not None and actual.get("compression_config") != compression_config:
        raise ValueError("runner compression configuration differs from the frozen run identity "
                         "(missing or changed effective compression switches)")
    expected = {"codec": CODEC, "fidelity_profile": config["id"], "fidelity_budget": args.fidelity_budget,
                "fidelity_target": 1.0 - args.fidelity_budget,
                "fidelity_accumulation": "rss_empirical" if config["id"].startswith("rss-") else "triangle",
                "fidelity_layout": "planar" if config["id"].endswith("-soa") else "interleaved",
                "workspace_layout": "soa" if config["id"].endswith("-soa") else "aos",
                "block_qubits": plan["block_qubits"], "group_qubits": plan["group_qubits"],
                "requested_block_qubits": 0, "requested_group_qubits": 0,
                "aggregate_blocks": 256, "aggregate_bytes": 16 << 20,
                "device_memory_budget_mb": 0, "host_memory_budget_mb": 0,
                "window_host_budget_mb": 0, "warmup": args.warmup, "repeats": args.repeats,
                "queries": 0, "verify_mode": "ref-h", "fidelity_min": None, "norm_tol": None}
    for key, value in expected.items():
        if actual[key] != value:
            raise ValueError(f"runner changed requested/native configuration: {key}={actual[key]!r}, expected {value!r}")
    if record["session"]["ranks"] != 1:
        raise ValueError("single-card protocol unexpectedly used multiple ranks")


def extract_samples(record, expected_repeats, qubits, h_min, expected_stages=None):
    reps = record.get("timing", {}).get("reps", [])
    if len(reps) != expected_repeats:
        raise ValueError("runner did not emit all timed repeats")
    result = []
    def is_number(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    for index, rep in enumerate(reps):
        store, quality = rep["storage"], rep["verification"]
        if (quality.get("mode") != "ref-h" or quality.get("ran") is not True
                or quality.get("evaluated") is not True
                or type(quality.get("passed")) is not bool):
            raise ValueError("complete H-only verification was not executed")
        # Runtime records the exact initial seed first, then one entry per
        # committed planner stage. The seed is not a post-gate stage.
        if expected_stages is not None and rep["codec_work"]["encode_rounds"] != expected_stages + 1:
            raise ValueError("execution changed native planner stage count")
        raw, stored, payload = (store["raw_state_bytes"], store["serialized_state_bytes"],
                                store["payload_bytes"])
        if any(type(value) is not int for value in (raw, stored, payload)):
            raise ValueError("non-integer FP32 final storage accounting")
        wall, h = rep["wall_ms"], quality["H"]
        if raw != 8 * (1 << qubits) or not (0 <= payload < stored):
            raise ValueError("invalid FP32 final storage accounting")
        # Runner H = 1 - |overlap^2 - 1| is mathematically at most 1 and may
        # be finite and negative for an unnormalised state; preserve that
        # value (the threshold check below marks it accuracy_failed).
        if not (is_number(wall) and is_number(h)) or wall <= 0 or h > 1.0:
            raise ValueError("nonfinite, out-of-range or nonpositive timing/quality value")
        passed = quality["passed"]
        if passed != (h >= h_min):
            raise ValueError("H-only result disagrees with declared quality threshold")
        result.append({"rep": index, "wall_ms": wall, "H": h, "quality_eligible": passed,
                       "raw_state_bytes": raw, "stored_bytes": stored, "payload_bytes": payload,
                       "storage_fraction": stored / raw, "compression_ratio": raw / stored,
                       "storage": store})
    return result


def validate_runner_samples(runner_record, job, config_id, plan, reference_sha256,
                            repeats, fidelity_budget, warmup, compression_config):
    """Validate a completed runner record and recompute its samples from the
    raw reps. Shared by fresh runs, resume and independent summarization so
    all three paths apply exactly the same checks: frozen runner config,
    both source hashes, rep count, stage count and the H verdict."""
    if runner_record is None:
        raise ValueError("runner emitted no structured result")
    validate_config(runner_record, {"id": config_id},
                    argparse.Namespace(fidelity_budget=fidelity_budget,
                                       warmup=warmup, repeats=repeats),
                    plan, compression_config)
    if runner_record["source"]["qasm_sha256"] != job["qasm_sha256"]:
        raise ValueError("runner input hash mismatch")
    if runner_record["source"]["reference_sha256"] != reference_sha256:
        raise ValueError("runner reference hash mismatch")
    samples = extract_samples(runner_record, repeats, job["qubits"],
                              1.0 - fidelity_budget, expected_stages=plan["stages"])
    derived = "success" if all(sample["quality_eligible"] for sample in samples) else "accuracy_failed"
    if runner_record["run"]["status"] != derived:
        raise ValueError(f"runner status {runner_record['run']['status']!r} "
                         f"contradicts recomputed status {derived!r}")
    return samples


def validate_record(record, job, *, plan, reference_sha256, repeats, fidelity_budget,
                    warmup, compression_config, expected_config_id=None, path=None):
    """Validate one persisted native corpus record against its job, the frozen
    manifest identity and the reference metadata.

    Completed records (success/accuracy_failed) must carry a runner record
    whose raw reps recompute exactly the cached outer samples and whose
    derived status matches the outer status; any hash, stage-count, rep-count
    or cache mismatch makes the record invalid (ValueError naming the path).
    Other statuses are countable experiment failures: they must carry no
    samples, but their runner payload (if any) is not re-litigated, so a
    fatal/data_error record still summarizes as a failure instead of being
    conflated with a corrupt completed record. Returns the validated
    samples ([] for failures). The record file itself is never modified.
    """
    where = f"{path}: " if path else ""
    try:
        if record.get("schema") != "compqsim.corpus-point/2":
            raise ValueError("unexpected corpus record schema")
        if record.get("codec") != CODEC:
            raise ValueError("record codec is not the native corpus codec")
        if record.get("case") != job["case"]:
            raise ValueError(f"record case {record.get('case')!r} != job case {job['case']!r}")
        if "family" in job and record.get("family") != job["family"]:
            raise ValueError(f"record family {record.get('family')!r} != job family {job['family']!r}")
        config_id = record.get("config_id")
        if config_id not in PROFILES:
            raise ValueError(f"record config_id {config_id!r} is not a native profile")
        if expected_config_id is not None and config_id != expected_config_id:
            raise ValueError(f"record config_id {config_id!r} != expected {expected_config_id!r}")
        if record.get("qasm_sha256") != job["qasm_sha256"]:
            raise ValueError("record qasm hash differs from the selected job")
        if record.get("reference_sha256") != reference_sha256:
            raise ValueError("record reference hash differs from the reference metadata")
        status = record["status"]
        if status in GOOD_STATUSES:
            expected_rc = OUTCOME_RETURN_CODES[status]
            rc = record.get("rc")
            if type(rc) is not int or rc != expected_rc:
                raise ValueError(f"record status {status!r} requires return code "
                                 f"{expected_rc}, got {rc!r}")
            samples = validate_runner_samples(record.get("runner_record"), job, config_id,
                                              plan, reference_sha256, repeats,
                                              fidelity_budget, warmup, compression_config)
            if json.dumps(record.get("samples"), sort_keys=True) != json.dumps(samples, sort_keys=True):
                raise ValueError("cached samples differ from the raw runner reps")
            derived = "success" if all(s["quality_eligible"] for s in samples) else "accuracy_failed"
            if status != derived:
                raise ValueError(f"record status {status!r} contradicts recomputed status {derived!r}")
            return samples
        if record.get("samples", []) != []:
            raise ValueError("failed record must not carry samples")
        return []
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"{where}invalid record: missing or malformed field: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{where}{exc}") from exc


def load_run_manifest(results):
    """Read the frozen run manifest from a results directory (None if absent)."""
    path = Path(results) / "run_manifest.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: unreadable run manifest: {exc}") from exc
    if not isinstance(data.get("identity"), dict):
        raise ValueError(f"{path}: run manifest has no identity object")
    return data


def load_reference_metadata(case, results, reference_dir=None):
    """Read one case's reference metadata (identity must already exist on disk;
    summarization never regenerates references)."""
    directory = Path(reference_dir) if reference_dir else Path(results) / "references"
    path = directory / f"{case}.json"
    if not path.exists():
        raise ValueError(f"missing reference metadata for {case}")
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: unreadable reference metadata: {exc}") from exc
    if not data.get("sha256") or not isinstance(data.get("plan"), dict):
        raise ValueError(f"{path}: reference metadata lacks sha256/plan")
    return data


def hierarchical_weights(jobs):
    """Weights within one family/parameter-status/view; never weight by gates."""
    subfamilies = defaultdict(lambda: defaultdict(list))
    for job in jobs:
        subfamilies[job["subfamily"]][job["structural_stratum"]].append(job["case"])
    weights = {}
    for strata in subfamilies.values():
        for cases in strata.values():
            for case in cases:
                weights[case] = 1.0 / (len(subfamilies) * len(strata) * len(cases))
    return weights


def aggregate(items, jobs_by_case):
    if not items:
        return {}
    weights = hierarchical_weights([jobs_by_case[item["case"]] for item in items])
    return {"circuits": len(items),
            "compression_ratio": 1 / sum(weights[x["case"]] * x["storage_fraction_mean"] for x in items),
            "weighted_wall_median_ms": sum(weights[x["case"]] * x["wall_median_ms"] for x in items),
            "minimum_H": min(x["H_min"] for x in items)}


def summarize(args, jobs):
    root = Path(args.results)
    by_case = {j["case"]: j for j in jobs}
    records, sample_rows, detail = [], [], []
    codecs = set()
    seen_points = set()
    manifest = load_run_manifest(root)
    reference_cache = {}
    for path in sorted((root / "records").glob("*.json")):
        rec = json.loads(path.read_text())
        codec = rec.get("codec", "pfpl_raw")  # The original protocol fixed Raw implicitly.
        profiles = PROFILES if codec == CODEC else ARCHIVED_PROFILES
        if (rec.get("schema") != "compqsim.corpus-point/2" or rec.get("config_id") not in profiles
                or (codec != CODEC and codec not in ARCHIVED_CODECS)):
            raise ValueError("different corpus schema/profile/codec requires its matching archived summarizer")
        codecs.add(codec)
        if len(codecs) != 1:
            raise ValueError("mixed corpus codecs require separate result directories")
        rec["codec"] = codec
        if rec["case"] not in by_case:
            raise ValueError(f"{path}: record outside selected corpus")
        point = (rec["case"], rec["config_id"])
        if point in seen_points:
            raise ValueError(f"{path}: duplicate record for (case, config_id)={point}")
        seen_points.add(point)
        if codec == CODEC:
            # Native records are re-validated against the frozen manifest and
            # the case's reference metadata (read-only; files are preserved).
            # Archived codecs keep the legacy lightweight path above.
            if manifest is None:
                raise ValueError(f"{path}: native record without a run manifest in {root}")
            identity = manifest["identity"]
            try:
                repeats = identity["repeats"]
                fidelity_budget = identity["fidelity_budget"]
                warmup = identity["warmup"]
                compression_config = identity["compression_config"]
            except KeyError as exc:
                raise ValueError(f"{path}: run manifest identity lacks {exc}") from exc
            if rec["case"] not in reference_cache:
                try:
                    reference_cache[rec["case"]] = load_reference_metadata(
                        rec["case"], root, getattr(args, "reference_dir", None))
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
            ref_meta = reference_cache[rec["case"]]
            validate_record(rec, by_case[rec["case"]], plan=ref_meta["plan"],
                            reference_sha256=ref_meta["sha256"], repeats=repeats,
                            fidelity_budget=fidelity_budget, warmup=warmup,
                            compression_config=compression_config, path=path)
        if codec != CODEC and any(key in rec for key in
                                  ("runner_record", "qasm_sha256", "reference_sha256")):
            raise ValueError(f"{path}: native record cannot be relabeled as archived codec")
        records.append(rec)
        row = {key: rec.get(key) for key in ("case", "family", "config_id", "codec",
                                            "status", "failure_reason", "qasm_sha256", "duration_s")}
        job = by_case[rec["case"]]
        row.update(view=job["view"], parameter_status=job["parameter_status"],
                   subfamily=job["subfamily"], structural_stratum=job["structural_stratum"])
        samples = rec.get("samples", [])
        if samples:
            walls = sorted(x["wall_ms"] for x in samples)
            fraction = statistics.mean(x["storage_fraction"] for x in samples)
            row.update(wall_median_ms=statistics.median(walls),
                       wall_iqr_ms=walls[3*(len(walls)-1)//4] - walls[(len(walls)-1)//4],
                       stored_bytes_mean=statistics.mean(x["stored_bytes"] for x in samples),
                       storage_fraction_mean=fraction, compression_ratio=1/fraction,
                       H_min=min(x["H"] for x in samples),
                       H_max=max(x["H"] for x in samples),
                       quality_passes=sum(x["quality_eligible"] for x in samples),
                       repeats=len(samples), quality_eligible=all(x["quality_eligible"] for x in samples))
            for sample in samples:
                sample_rows.append({**{k: row[k] for k in ("case", "family", "config_id", "codec")},
                                    **{k: v for k, v in sample.items() if k != "storage"}})
        else:
            row["quality_eligible"] = False
        detail.append(row)
    lookup = {(x["case"], x["config_id"]): x for x in detail}
    groups = defaultdict(list)
    for job in jobs:
        groups[(job["family"], job["view"], job["parameter_status"])].append(job)
    summary_codec = next(iter(codecs), CODEC)
    profiles = PROFILES if summary_codec == CODEC else ARCHIVED_PROFILES
    expected = len(jobs)*len(profiles)
    summaries = []
    for key, members in sorted(groups.items()):
        cases = {j["case"] for j in members}
        for profile in profiles:
            rows = [lookup[(c, profile)] for c in cases if (c, profile) in lookup]
            measured = [r for r in rows if "storage_fraction_mean" in r]
            eligible = [r for r in measured if r["quality_eligible"]]
            summary = {"family": key[0], "view": key[1], "parameter_status": key[2],
                       "config_id": profile, "expected": len(members),
                       "recorded": len(rows), "measured": len(measured), "quality_eligible": len(eligible),
                       "missing": len(members)-len(rows),
                       "statuses": dict(Counter(r["status"] for r in rows)),
                       "all_measured": aggregate(measured, by_case),
                       "eligible_only": aggregate(eligible, by_case)}
            summaries.append(summary)
    atomic_json(root / "summary.json", {"schema": "compqsim.corpus-summary/2",
                "generated_utc": utc(), "codec": summary_codec, "expected_points": expected,
                "recorded_points": len(records), "statuses": dict(Counter(r["status"] for r in records)),
                "groups": summaries})
    for name, rows in (("per-run.csv", sample_rows), ("per-circuit.csv", detail)):
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (root / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps({"recorded": len(records), "expected": expected,
                      "statuses": dict(Counter(r["status"] for r in records))}), flush=True)


def freeze_manifest(args, selection, jobs):
    results = Path(args.results)
    identity = {"selection_sha256": sha256_file(args.selection),
                "runner_sha256": sha256_file(args.runner),
                "reference_exporter_sha256": sha256_file(args.reference_exporter),
                "driver_sha256": sha256_file(__file__),
                "native_planner_defaults": True, "final_state_only": True,
                "codec": CODEC,
                "compression_config": runner_compression_config(args),
                "warmup": args.warmup, "repeats": args.repeats, "fidelity_budget": args.fidelity_budget,
                "mpirun": str(Path(args.mpirun).resolve()), "mpirun_args": args.mpirun_arg,
                "env": {k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                        "OMP_NUM_THREADS", "LD_LIBRARY_PATH", "HSA_FORCE_FINE_GRAIN_PCIE")}}
    path = results / "run_manifest.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if "compression_config" not in saved.get("identity", {}):
            raise ValueError("saved run manifest has no compression configuration evidence; "
                             "resume requires a new result directory")
        if saved["identity"] != identity:
            raise ValueError("run identity differs; resume requires identical binaries and protocol")
        return saved
    saved = {"schema": "compqsim.corpus-run/2", "identity": identity,
             "started_utc": utc(), "git": git_identity(), "host": platform.platform(),
             "hostname": platform.node(), "dataset_id": selection["dataset_id"],
             "families": dict(Counter(j["family"] for j in jobs)), "configurations": configurations(),
             "expected_points": len(jobs)*len(PROFILES),
             "selection": [{k: j[k] for k in ("case", "family", "qasm_sha256", "metadata_sha256",
                                             "view", "parameter_status", "subfamily", "structural_stratum")}
                           for j in jobs]}
    atomic_json(path, saved)
    return saved


def run_matrix(args, selection, all_jobs, selected):
    manifest = freeze_manifest(args, selection, all_jobs)
    compression_config = manifest["identity"]["compression_config"]
    results = Path(args.results)
    for job in selected:
        reference, ref_meta = ensure_reference(job, args)
        plan = ref_meta["plan"]
        sidecar = results / "metadata" / f"{job['case']}.meta"
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_text(f"qasm_sha256: {job['qasm_sha256']}\nfamily: {job['family']}\ncase: {job['case']}\n")
        configs = configurations()
        random.Random(int(job["qasm_sha256"][:16], 16)).shuffle(configs)
        for config in configs:
            job_id = f"{job['case']}.{config['id']}"
            record_path = results / "records" / f"{job_id}.json"
            if record_path.exists():
                existing = json.loads(record_path.read_text())
                if existing["status"] not in GOOD_STATUSES:
                    raise RuntimeError(f"previous fatal result retained: {job_id}; investigate before proceeding")
                # Re-validate the saved record against the frozen identity:
                # historical records lack compression configuration evidence
                # and must not be silently resumed into a new experiment.
                try:
                    validate_record(existing, job, plan=plan,
                                    reference_sha256=ref_meta["sha256"],
                                    repeats=args.repeats,
                                    fidelity_budget=args.fidelity_budget,
                                    warmup=args.warmup,
                                    compression_config=compression_config,
                                    expected_config_id=config["id"], path=record_path)
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(
                        f"previous result cannot be verified against the frozen identity: "
                        f"{job_id}: {exc}; resume requires a new result directory") from exc
                print(f"RESUME {job_id}", flush=True)
                continue
            attempt = unique_attempt(results / "runs" / job_id)
            output = attempt / "runner.jsonl"
            command = benchmark_command(job, config, args, reference, output, sidecar)
            print(f"{utc()} RUN {job_id}", flush=True)
            rc, timed_out, duration, stdout, stderr = run_process(command, args.timeout, attempt / "run")
            runner_record = read_runner_record(output, stdout)
            status, reason = classify_outcome(rc, stderr, runner_record, timed_out)
            samples = []
            if status in GOOD_STATUSES:
                try:
                    samples = validate_runner_samples(
                        runner_record, job, config["id"], plan, ref_meta["sha256"],
                        args.repeats, args.fidelity_budget, args.warmup, compression_config)
                    status = "success" if all(s["quality_eligible"] for s in samples) else "accuracy_failed"
                except (KeyError, TypeError, ValueError) as exc:
                    status, reason = "data_error", str(exc)
            record = {"schema": "compqsim.corpus-point/2", "case": job["case"], "family": job["family"],
                      "config_id": config["id"], "codec": CODEC, "fidelity_budget": args.fidelity_budget,
                      "qasm_sha256": job["qasm_sha256"], "reference_sha256": ref_meta["sha256"],
                      "status": status, "failure_reason": reason, "rc": rc, "duration_s": duration,
                      "command": command, "plan": plan, "samples": samples,
                      "runner_record": runner_record, "finished_utc": utc()}
            try:
                validate_record(record, job, plan=plan, reference_sha256=ref_meta["sha256"],
                                repeats=args.repeats, fidelity_budget=args.fidelity_budget,
                                warmup=args.warmup, compression_config=compression_config,
                                expected_config_id=config["id"], path=record_path)
            except (KeyError, TypeError, ValueError) as exc:
                record["status"] = "data_error"
                record["failure_reason"] = str(exc)
                record["samples"] = []
            atomic_json(record_path, record)
            status = record["status"]
            reason = record["failure_reason"]
            print(f"DONE {job_id} {status} {duration:.3f}s", flush=True)
            if status not in GOOD_STATUSES:
                summarize(args, all_jobs)
                raise RuntimeError(f"fatal result saved; stopped matrix: {job_id}: {status}: {reason}")
        summarize(args, all_jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--results", required=True)
    parser.add_argument("--runner")
    parser.add_argument("--reference-exporter")
    parser.add_argument("--reference-dir")
    parser.add_argument("--action", choices=("preflight", "references", "run", "summarize"), default="run")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--only-case", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reference-workers", type=int, default=1)
    parser.add_argument("--reference-timeout", type=float, default=3600)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--fidelity-budget", type=float, default=.001)
    parser.add_argument("--mpirun", default="/opt/mpi/bin/mpirun")
    parser.add_argument("--mpirun-arg", action="append", default=[])
    args = parser.parse_args()
    if args.reference_workers < 1 or args.reference_workers > 8 or args.repeats < 1 or args.warmup < 0:
        parser.error("workers must be 1..8, repeats positive and warmup nonnegative")
    if (not math.isfinite(args.fidelity_budget) or not 0 <= args.fidelity_budget < 1 or
            (args.fidelity_budget > 0 and 1.0 - args.fidelity_budget == 1.0)):
        parser.error("--fidelity-budget must be zero or a finite value in (0,1) with representable H<1")
    selection, jobs = selection_jobs(args.selection)
    selected = pilot_jobs(jobs) if args.pilot else jobs
    if args.only_case:
        selected = [j for j in selected if j["case"] in args.only_case]
        if {j["case"] for j in selected} != set(args.only_case):
            parser.error("unknown or excluded --only-case")
    print(json.dumps({"action": args.action, "circuits": len(selected), "points": len(selected)*len(PROFILES),
                      "families": dict(Counter(j["family"] for j in selected)),
                      "configurations": configurations(), "codec": CODEC, "native_planner_defaults": True}), flush=True)
    if args.dry_run:
        print(json.dumps({"cases": [j["case"] for j in selected]}))
        return
    Path(args.results).mkdir(parents=True, exist_ok=True)
    if args.action == "summarize":
        summarize(args, jobs)
    elif args.action in ("preflight", "references"):
        if not args.reference_exporter:
            parser.error("--reference-exporter is required")
        action = preflight if args.action == "preflight" else ensure_reference
        # Keep at most the permitted worker count in flight. A failed reference
        # must not leave the remaining 225-case queue running after the error.
        remaining = iter(selected)
        with ThreadPoolExecutor(max_workers=args.reference_workers) as executor:
            pending = {}
            for _ in range(args.reference_workers):
                job = next(remaining, None)
                if job is not None:
                    pending[executor.submit(action, job, args)] = job["case"]
            completed = 0
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Check every completed task before scheduling replacements.
                for future in done:
                    future.result()
                for future in done:
                    case = pending.pop(future)
                    completed += 1
                    print(f"{args.action} {completed}/{len(selected)} {case}", flush=True)
                    job = next(remaining, None)
                    if job is not None:
                        pending[executor.submit(action, job, args)] = job["case"]
    else:
        if not args.runner or not args.reference_exporter:
            parser.error("--runner and --reference-exporter are required")
        run_matrix(args, selection, jobs, selected)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
