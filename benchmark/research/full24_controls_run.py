#!/usr/bin/env python3
"""Detached three-protocol benchmark with frozen inputs and persistent progress.

One worker owns each device; all protocols for a circuit run on that same card.
Only this job's freshly created process groups are terminated on timeouts.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import full24_controls_audit as audit

GIANT = "qasmb_vqe_n24"
IDS = ("original_abs", "initial_h", "current")


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def alive(pid):
    try:
        # A reparented zombie is finished even while the PID still exists.
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except FileNotFoundError:
        return False


def command(job, config, runner, dest):
    cmd = ["/opt/mpi/bin/mpirun", "-np", "1", "--allow-run-as-root", "--bind-to", "none",
        runner, "--qasm", job["qasm"], "--meta", job["sidecar"], "--mode", "blocked",
        "--codec", config["codec"], "--error-control", config["error_control"],
        "--warmup", "1", "--repeats", "3", "--verify", "ref-h", "--h-min", ".999",
        "--state-format", "binary-fp64", "--state-file", job["reference"],
        "--label", job["case"] + "." + config["id"], "--out", str(dest / "runner.jsonl")]
    if config["id"] == "original_abs":
        cmd += ["--epsilon", repr(audit.ABS_BOUND), "--hipsz-layout", "interleaved"]
    else:
        cmd += ["--fidelity-target", ".999", "--fidelity-layout", "interleaved",
                "--fidelity-search", "baseline"]
        if config["id"] == "initial_h":
            cmd += ["--fidelity-proposal", "rms", "--fidelity-predictor", "baseline"]
        else:
            cmd += ["--fidelity-proposal", "abs", "--fidelity-predictor", "calibrated",
                    "--fidelity-abs-bound", repr(audit.ABS_BOUND)]
    return cmd


def execute(cmd, dest, timeout):
    save(dest / "command.json", dict(argv=cmd, timeout_seconds=timeout, started_utc=utc()))
    start = time.monotonic()
    with (dest / "stdout.log").open("xb") as out, (dest / "stderr.log").open("xb") as err:
        process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                   start_new_session=True, close_fds=True)
        save(dest / "process.json", dict(pid=process.pid, session_id=process.pid))
        timed_out = False
        try:
            rc = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            rc = 124
    info = dict(return_code=rc, timed_out=timed_out, duration_s=time.monotonic()-start,
                finished_utc=utc())
    save(dest / "exit.json", info)
    record = None
    path = dest / "runner.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith("{"):
                record = json.loads(line)
    return info, record


def failure_row(job, config, reason, status):
    return dict(case=job["case"], family=job["family"], domain=job.get("domain"),
        parameter_status=job["parameter_status"], qasm_sha256=job["qasm_sha256"],
        config_id=config["id"], codec=config["codec"], error_control=config["error_control"],
        status=status, failure_reason=reason, samples=[], quality_eligible=False)


def worker(out, manifest, slot, single_case):
    cpus = manifest["workers"][slot]["cpus"]
    os.sched_setaffinity(0, set(cpus))
    os.environ.update(ROCR_VISIBLE_DEVICES=str(slot), HIP_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HSA_FORCE_FINE_GRAIN_PCIE="1")
    os.environ["LD_LIBRARY_PATH"] = manifest["runtime_library_path"]
    state_path = out / "workers" / f"gpu-{slot}.json"
    jobs = [j for j in manifest["jobs"] if j["case"] in manifest["workers"][slot]["cases"]]
    if single_case:
        jobs = [j for j in jobs if j["case"] == single_case]
        if len(jobs) != 1:
            raise ValueError("single-case selection is outside this worker")
    configs = {c["id"]: c for c in manifest["configs"]}
    pending = list(jobs)
    state = dict(pid=os.getpid(), physical_gpu=slot, cpus=cpus, state="WAITING_FOR_REFERENCE")
    save(state_path, dict(state, updated_utc=utc(), pending_cases=len(pending)))
    try:
        while pending:
            progressed = False
            for original in list(pending):
                name = original["case"]
                if all((out / "records" / f"{name}.{ident}.json").exists() for ident in IDS):
                    pending.remove(original)
                    continue
                preparation = "giant" if name == GIANT else "regular"
                ref_process = next(p for p in manifest["reference_processes"]
                                   if p["role"] == "reference-" + preparation)
                status_file = out / "preparation" / preparation / "status.json"
                ready = read(status_file) if status_file.exists() else None
                job = next((j for j in ready["cases"] if j["case"] == name), None) if ready else None
                if job is None or job["status"] not in ("READY", "FAILED"):
                    if alive(ref_process["pid"]):
                        continue
                    job = dict(original, status="FAILED", error="reference process exited before this case was ready")
                if job["status"] == "FAILED":
                    for config in configs.values():
                        dest = out / "records" / f"{name}.{config['id']}.json"
                        if not dest.exists():
                            save(dest, failure_row(job, config, job.get("error", "reference failed"), "reference_failed"))
                    pending.remove(original)
                    progressed = True
                    continue
                if job["qasm_sha256"] != original["qasm_sha256"]:
                    raise ValueError("reference preparation changed selected circuit")
                metadata = read(job["reference_metadata"])
                if sha(job["reference_metadata"]) != job["reference_metadata_sha256"]:
                    raise ValueError("reference metadata changed")
                metadata["path"] = job["reference"]
                ordinal = next(i for i,j in enumerate(manifest["jobs"]) if j["case"] == name)
                order = list(itertools.permutations(IDS))[ordinal % 6]
                for ident in order:
                    target = out / "records" / f"{name}.{ident}.json"
                    if target.exists():
                        continue
                    config = configs[ident]
                    runner = manifest["runners"][config["runner"]]
                    if sha(runner["path"]) != runner["sha256"]:
                        raise ValueError("frozen benchmark executable changed")
                    dest = out / "runs" / name / ident
                    dest.mkdir(parents=True, exist_ok=False)
                    save(dest / "input.json", dict(job=job, config=config, runner=runner))
                    state.update(state="RUNNING", case=name, config_id=ident)
                    save(state_path, dict(state, updated_utc=utc(), pending_cases=len(pending)))
                    print(json.dumps(dict(event="RUN", gpu=slot, case=name, config_id=ident)), flush=True)
                    cmd = command(job, config, runner["path"], dest)
                    timeout = manifest["giant_point_timeout_seconds"] if name == GIANT else manifest["point_timeout_seconds"]
                    info, record = execute(cmd, dest, timeout)
                    if record is None:
                        row = failure_row(job, config, "missing runner record; see retained stdout/stderr",
                                          "timeout" if info["timed_out"] else "runtime_error")
                    else:
                        row = audit.validate_record(record, job, job["plan"], config, metadata, info["return_code"])
                    row.update(physical_gpu=slot, process_wall_seconds=info["duration_s"],
                               return_code=info["return_code"], run_directory=str(dest))
                    save(target, row)
                    print(json.dumps(dict(event="RESULT", gpu=slot, case=name, config_id=ident,
                        status=row["status"], ratio=row.get("compression_ratio"),
                        ms=row.get("wall_median_ms"), H=row.get("H_min"),
                        error=row.get("failure_reason"))), flush=True)
                    if row["status"] == "data_error":
                        raise ValueError("audit mismatch; stop this worker and retain evidence: " + row["failure_reason"])
                pending.remove(original)
                progressed = True
            if pending and not progressed:
                state.update(state="WAITING_FOR_REFERENCE")
                save(state_path, dict(state, updated_utc=utc(), pending_cases=len(pending)))
                time.sleep(3)
        state.update(state="COMPLETE", pending_cases=0)
        save(state_path, dict(state, finished_utc=utc()))
        return 0
    except BaseException as error:
        save(state_path, dict(state, state="FAILED", error=repr(error), finished_utc=utc(), pending_cases=len(pending)))
        raise


def refresh(out, manifest, started):
    rows = [read(p) for p in sorted((out / "records").glob("*.json"))]
    summary = audit.summarize(rows, manifest["jobs"], manifest["configs"])
    summary["updated_utc"] = utc()
    save(out / "summary.json", summary)
    with (out / "per-circuit.csv.partial").open("w", newline="") as stream:
        columns = ("case", "family", "domain", "parameter_status", "config_id", "codec", "status",
                   "physical_gpu", "compression_ratio", "stored_bytes_mean", "wall_median_ms",
                   "verification_median_ms", "H_min", "H_max", "failure_reason")
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (out / "per-circuit.csv.partial").replace(out / "per-circuit.csv")
    workers = [read(p) for p in sorted((out / "workers").glob("*.json"))]
    refs = {}
    for name in ("regular", "giant"):
        path = out / "preparation" / name / "status.json"
        if path.exists():
            ref = read(path)
            relevant = [j for j in ref["cases"] if (j["case"] == GIANT) == (name == "giant")]
            refs[name] = dict(Counter(j["status"] for j in relevant))
    progress = dict(state="RUNNING", supervisor_pid=os.getpid(), updated_utc=utc(),
        elapsed_seconds=time.monotonic()-started, expected_circuits=88, expected_points=264,
        recorded_points=len(rows), formal_samples=summary["formal_samples"],
        measured_points=summary["measured_points"], statuses=summary["statuses"],
        references=refs, workers=workers, summary=str(out / "summary.json"))
    save(out / "progress.json", progress)
    return summary, progress


def supervise(out, manifest):
    with (out / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        children = []
        for slot in range(4):
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--out", str(out), "--worker", str(slot)]
            log = out / "logs" / f"gpu-{slot}.log"
            with log.open("ab") as stream:
                proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                        start_new_session=True, close_fds=True)
            children.append(proc)
        save(out / "worker-processes.json", [dict(gpu=i, pid=p.pid, session_id=p.pid) for i,p in enumerate(children)])
        previous = None
        while True:
            summary, progress = refresh(out, manifest, started)
            current = (progress["recorded_points"], json.dumps(progress["statuses"], sort_keys=True))
            if current != previous:
                print(json.dumps({k:progress[k] for k in ("updated_utc", "recorded_points", "measured_points",
                    "formal_samples", "statuses", "references")}), flush=True)
                previous = current
            if all(p.poll() is not None for p in children):
                complete = summary["all_points_measured"] and all(p.returncode == 0 for p in children)
                progress["state"] = "COMPLETE" if complete else "COMPLETE_WITH_ERRORS"
                progress["finished_utc"] = utc()
                progress["worker_return_codes"] = [p.returncode for p in children]
                save(out / "progress.json", progress)
                save(out / "completion.json", progress)
                return 0 if complete else 1
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--single-case")
    args = parser.parse_args()
    out = args.out.resolve()
    manifest = read(out / "manifest.json")
    if manifest["expected_points"] != 264 or len(manifest["jobs"]) != 88:
        raise ValueError("full corpus selection changed")
    for relative, digest in manifest["tooling_sha256"].items():
        if sha(out / relative) != digest:
            raise ValueError("frozen tool changed: " + relative)
    if args.worker is not None:
        return worker(out, manifest, args.worker, args.single_case)
    if args.single_case:
        raise ValueError("single-case requires a worker")
    return supervise(out, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
