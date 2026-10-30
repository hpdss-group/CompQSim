#!/usr/bin/env python3
"""Foreground three-protocol benchmark with frozen inputs and persistent progress.

One worker owns each device; all protocols for a circuit run on that same card.
The supervisor remains attached to its caller. Interrupts and timeouts stop
only the worker/benchmark children created by this invocation.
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

import full28_controls_audit as audit

IDS = ("original_abs", "initial_h", "current")
_STOP_SIGNAL = None


class StopRequested(Exception):
    pass


def request_stop(signum, _frame):
    global _STOP_SIGNAL
    _STOP_SIGNAL = signum


def check_stop():
    if _STOP_SIGNAL is not None:
        raise StopRequested(f"received signal {_STOP_SIGNAL}")


def interrupted_worker_state(out):
    """Signals alone do not say whether a user or a failed peer stopped us."""
    path = out / "worker-stop.json"
    if path.exists():
        reason = read(path)
        if os.getpid() in reason.get("worker_pids", []):
            state = "ABORTED_BY_SUPERVISOR" if reason.get("cause") in \
                ("peer_failure", "supervisor_error") else "INTERRUPTED_BY_SIGNAL"
            return dict(state=state, stop_reason=reason)
    return dict(state="INTERRUPTED_BY_SIGNAL", stop_signal=_STOP_SIGNAL)


def stop_child(process, *, group=False):
    """Bound cleanup to this invocation's Popen child (and its new group)."""
    if not group and process.poll() is not None:
        return
    if group:
        # An MPI launcher can exit before its ranks. Its new process group
        # still belongs to this invocation; leader exit alone is not cleanup.
        try:
            fields = Path(f"/proc/{process.pid}/stat").read_text().split(") ", 1)[1].split()
            if getattr(process, "owned_start_ticks", fields[19]) != fields[19]:
                raise RuntimeError("refusing a reused process-group leader PID")
        except FileNotFoundError:
            pass
    try:
        if group:
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=10 if group else 20)
    except subprocess.TimeoutExpired:
        if group:
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()
    if group:
        # The leader may already be gone while ranks handle SIGTERM. Allow
        # a bounded grace period, then remove remaining members of this group.
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(.1)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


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
        timed_out = interrupted = False
        try:
            process.owned_start_ticks = Path(f"/proc/{process.pid}/stat").read_text().split(") ", 1)[1].split()[19]
            save(dest / "process.json", dict(pid=process.pid, session_id=process.pid,
                                             start_ticks=process.owned_start_ticks))
            while process.poll() is None:
                check_stop()
                if time.monotonic() - start >= timeout:
                    timed_out = True
                    stop_child(process, group=True)
                    break
                time.sleep(.5)
            rc = 124 if timed_out else process.returncode
            if rc != 0 and not timed_out:
                stop_child(process, group=True)
        except StopRequested:
            interrupted = True
            stop_child(process, group=True)
            rc = 128 + (_STOP_SIGNAL or signal.SIGTERM)
        except BaseException:
            stop_child(process, group=True)
            raise
    info = dict(return_code=rc, timed_out=timed_out, interrupted=interrupted,
                duration_s=time.monotonic()-start,
                finished_utc=utc())
    save(dest / "exit.json", info)
    if interrupted:
        check_stop()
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


def mark_reference_consumed(out, case):
    """Allow the preparation process to release its newly generated reference.

    Existing cache files are never removed here. H failures remain measured;
    missing/runtime/bad-audit evidence does not authorize reference removal.
    """
    records = {}
    for ident in IDS:
        path = out / "records" / f"{case}.{ident}.json"
        if not path.exists():
            return
        row = read(path)
        if row["status"] not in ("success", "accuracy_failed") or len(row.get("samples", [])) != 3 or \
           row.get("trial_metadata", {}).get("checks", 0) <= 0:
            return
        records[ident] = dict(path=str(path), sha256=sha(path), status=row["status"])
    prep = read(out / "preparation" / "status.json")
    job = next(j for j in prep["cases"] if j["case"] == case)
    marker = out / "reference-consumed" / f"{case}.json"
    value = dict(
        schema="compqsim.full28-reference-consumed/1", case=case,
        reference=job["reference"], reference_sha256=job["reference_sha256"],
        reference_metadata_sha256=job["reference_metadata_sha256"], records=records,
        consumed_utc=utc())
    def validate_existing():
        saved = read(marker)
        if any(saved.get(k) != v for k,v in value.items() if k != "consumed_utc"):
            raise ValueError("reference consumption identity changed: " + case)
    if marker.exists():
        validate_existing()
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    temporary = marker.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    try:
        # Publish a complete marker once. Other workers can observe this case
        # finishing concurrently; replacing the marker would invalidate the
        # preparation process's retained marker hash after reference release.
        try:
            os.link(temporary, marker)
        except FileExistsError:
            validate_existing()
    finally:
        temporary.unlink()


def case_finished(out, case):
    return all((out / "records" / f"{case}.{ident}.json").exists() for ident in IDS)


def pilot_complete(out, manifest):
    case = manifest.get("pilot_case")
    if case is None:
        return True
    devices = set()
    for ident in IDS:
        path = out / "records" / f"{case}.{ident}.json"
        if not path.exists():
            return False
        row = read(path)
        if row.get("case") != case or row.get("config_id") != ident or \
           row.get("status") not in ("success", "accuracy_failed") or \
           [s.get("rep") for s in row.get("samples", [])] != [0, 1, 2] or \
           row.get("trial_metadata", {}).get("checks", 0) <= 0 or "physical_gpu" not in row:
            return False
        devices.add(row["physical_gpu"])
    return len(devices) == 1


def existing_device(out, case):
    devices = {read(path)["physical_gpu"] for ident in IDS
               if (path := out / "records" / f"{case}.{ident}.json").exists() and
               "physical_gpu" in read(path)}
    if len(devices) > 1:
        raise ValueError("existing protocols used different GPUs: " + case)
    return next(iter(devices), None)


def point_timeout(job, manifest):
    if job["case"] in manifest.get("long_cases", ("qasmb_vqe_uccsd_n28",)):
        return manifest.get("giant_point_timeout_seconds", manifest["point_timeout_seconds"])
    return manifest["point_timeout_seconds"]


def wait_device(out, manifest, state, state_path, case):
    """Two read-only idle observations before claiming a ready circuit."""
    if manifest["gpu_availability_policy"] == "shared":
        return not case_finished(out, case)
    good = samples = 0
    history = []
    telemetry = out / "device-preflight" / f"gpu-{state['physical_gpu']}.{case}.json"
    while True:
        check_stop()
        if case_finished(out, case):
            return False
        observation = dict(checked_utc=utc())
        try:
            cmd = [manifest.get("rocm_smi_path", "/opt/dtk/bin/rocm-smi"), "--showuse", "--json"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode != 0:
                raise ValueError(f"rocm-smi exited {result.returncode}: {result.stderr[-500:]}")
            record = json.loads(result.stdout)[f"card{state['physical_gpu']}"]
            raw = record.get("HCU use (%)", record.get("GPU use (%)"))
            usage = float(raw)
            if not 0 <= usage <= 100:
                raise ValueError("invalid utilization value")
            observation.update(utilization_percent=usage, idle=usage <= 5)
            good = good + 1 if usage <= 5 else 0
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
            observation.update(error=str(error), idle=False)
            good = 0
        samples += 1
        history.append(observation)
        history = history[-12:]
        save(telemetry, dict(case=case, physical_gpu=state["physical_gpu"],
             policy="wait_idle", consecutive_idle_samples=good, observations=samples,
             last_observations=history))
        state.update(state="WAITING_FOR_DEVICE", case=case, device_observation=observation)
        save(state_path, dict(state, updated_utc=utc()))
        if good >= 2:
            return True
        check_stop()
        time.sleep(5)


def worker(out, manifest, slot, single_case):
    cpus = manifest["workers"][slot]["cpus"]
    physical_gpu = manifest["workers"][slot].get("physical_gpu", slot)
    os.sched_setaffinity(0, set(cpus))
    os.environ.update(ROCR_VISIBLE_DEVICES=str(physical_gpu), HIP_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HSA_FORCE_FINE_GRAIN_PCIE="1")
    os.environ["LD_LIBRARY_PATH"] = manifest["runtime_library_path"]
    state_path = out / "workers" / f"gpu-{slot}.json"
    jobs = list(manifest["jobs"]) if manifest.get("dynamic_dispatch") else [
        j for j in manifest["jobs"] if j["case"] in manifest["workers"][slot]["cases"]]
    if single_case:
        jobs = [j for j in jobs if j["case"] == single_case]
        if len(jobs) != 1:
            raise ValueError("single-case selection is outside this worker")
    configs = {c["id"]: c for c in manifest["configs"]}
    pending = list(jobs)
    state = dict(pid=os.getpid(), physical_gpu=physical_gpu, cpus=cpus, state="WAITING_FOR_READY_CASE")
    save(state_path, dict(state, updated_utc=utc(), pending_cases=len(pending)))
    try:
        while pending:
            check_stop()
            progressed = False
            pilot_ready = pilot_complete(out, manifest)
            for original in list(pending):
                check_stop()
                name = original["case"]
                if not pilot_ready and name != manifest["pilot_case"]:
                    continue
                if case_finished(out, name):
                    mark_reference_consumed(out, name)
                    pending.remove(original)
                    progressed = True
                    continue
                prior_device = existing_device(out, name)
                if prior_device is not None and prior_device != physical_gpu:
                    continue
                ref_process = next(p for p in manifest["reference_processes"] if p["role"] == "reference")
                status_file = out / "preparation" / "status.json"
                ready = read(status_file) if status_file.exists() else None
                job = next((j for j in ready["cases"] if j["case"] == name), None) if ready else None
                if job is None or job["status"] not in ("READY", "FAILED"):
                    if alive(ref_process["pid"]):
                        continue
                    job = dict(original, status="FAILED", error="reference process exited before this case was ready")
                if job["status"] == "READY" and not wait_device(out, manifest, state, state_path, name):
                    continue
                with (out / "claims" / f"{name}.lock").open("a") as claim:
                    try:
                        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    # The ready case can finish on another card while this card
                    # waits to become idle. Recheck after taking its claim.
                    if case_finished(out, name):
                        mark_reference_consumed(out, name)
                        pending.remove(original)
                        progressed = True
                        continue
                    prior_device = existing_device(out, name)
                    if prior_device is not None and prior_device != physical_gpu:
                        continue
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
                        check_stop()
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
                        print(json.dumps(dict(event="RUN", gpu=physical_gpu, case=name, config_id=ident)), flush=True)
                        cmd = command(job, config, runner["path"], dest)
                        info, record = execute(cmd, dest, point_timeout(job, manifest))
                        if record is None:
                            row = failure_row(job, config, "missing runner record; see retained stdout/stderr",
                                              "timeout" if info["timed_out"] else "runtime_error")
                        else:
                            row = audit.validate_record(record, job, job["plan"], config, metadata, info["return_code"])
                        row.update(physical_gpu=physical_gpu, process_wall_seconds=info["duration_s"],
                                   return_code=info["return_code"], run_directory=str(dest))
                        save(target, row)
                        print(json.dumps(dict(event="RESULT", gpu=physical_gpu, case=name, config_id=ident,
                            status=row["status"], ratio=row.get("compression_ratio"),
                            ms=row.get("wall_median_ms"), H=row.get("H_min"),
                            error=row.get("failure_reason"))), flush=True)
                        if row["status"] not in ("success", "accuracy_failed"):
                            raise ValueError("unmeasured point; stop this worker and retain evidence: " + row["failure_reason"])
                    mark_reference_consumed(out, name)
                    pending.remove(original)
                    progressed = True
            if pending and not progressed:
                state.update(state="WAITING_FOR_READY_CASE" if pilot_ready else "WAITING_FOR_PILOT")
                save(state_path, dict(state, updated_utc=utc(), pending_cases=len(pending)))
                time.sleep(3)
        state.update(state="COMPLETE", pending_cases=0)
        save(state_path, dict(state, finished_utc=utc()))
        return 0
    except BaseException as error:
        final_state = dict(state)
        final_state.update(interrupted_worker_state(out) if isinstance(error, StopRequested)
                           else dict(state="FAILED"))
        final_state.update(error=repr(error), finished_utc=utc(), pending_cases=len(pending))
        save(state_path, final_state)
        raise


def refresh(out, manifest, started):
    rows = [read(p) for p in sorted((out / "records").glob("*.json"))]
    summary = audit.summarize(rows, manifest["jobs"], manifest["configs"])
    summary["updated_utc"] = utc()
    summary["gpu_availability_policy"] = manifest["gpu_availability_policy"]
    summary["device_assignment"] = "ready-case claim; all three protocols on one card" if \
        manifest.get("dynamic_dispatch") else "fixed circuit-to-card assignment"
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
    path = out / "preparation" / "status.json"
    if path.exists():
        refs = dict(Counter(j["status"] for j in read(path)["cases"]))
    progress = dict(state="RUNNING", supervisor_pid=os.getpid(), updated_utc=utc(),
        elapsed_seconds=time.monotonic()-started, expected_circuits=len(manifest["jobs"]),
        expected_points=3 * len(manifest["jobs"]),
        recorded_points=len(rows), formal_samples=summary["formal_samples"],
        measured_points=summary["measured_points"], statuses=summary["statuses"],
        references=refs, workers=workers, summary=str(out / "summary.json"))
    if manifest.get("pilot_case") is not None:
        progress.update(pilot_case=manifest["pilot_case"], pilot_complete=pilot_complete(out, manifest))
    save(out / "progress.json", progress)
    return summary, progress


def supervise(out, manifest):
    with (out / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        children = []
        interrupted = error = None
        stop_cause = None
        try:
            for slot in range(len(manifest["workers"])):
                check_stop()
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--out", str(out), "--worker", str(slot)]
                log = out / "logs" / f"gpu-{slot}.log"
                with log.open("ab") as stream:
                    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=stream,
                                            stderr=subprocess.STDOUT, close_fds=True)
                children.append(proc)
            save(out / "worker-processes.json", [dict(slot=i,
                physical_gpu=manifest["workers"][i].get("physical_gpu", i), pid=p.pid,
                session_id=os.getsid(p.pid)) for i,p in enumerate(children)])
            previous = None
            while True:
                check_stop()
                summary, progress = refresh(out, manifest, started)
                current = (progress["recorded_points"], json.dumps(progress["statuses"], sort_keys=True),
                           json.dumps(progress["references"], sort_keys=True))
                if current != previous:
                    print(json.dumps({k:progress[k] for k in ("updated_utc", "recorded_points", "measured_points",
                        "formal_samples", "statuses", "references")}), flush=True)
                    previous = current
                # Stop the consumer set promptly on malformed/runtime evidence.
                # Otherwise retained failed references could fill the preparation
                # window while the other workers wait for subsequent inputs.
                if any(p.poll() not in (None, 0) for p in children):
                    error = "worker failed; preserved incomplete inputs and evidence"
                    stop_cause = "peer_failure"
                    break
                if all(p.poll() is not None for p in children):
                    break
                time.sleep(3)
        except StopRequested as exc:
            interrupted = str(exc)
            stop_cause = "external_signal"
        except BaseException as exc:
            error = repr(exc)
            stop_cause = "supervisor_error"
        finally:
            if stop_cause:
                # Publish causality before notifying peers. A SIGTERM used to
                # stop the remaining queue after a failed point is not a user
                # cancellation, and must not be reported as one.
                save(out / "worker-stop.json", dict(schema="compqsim.full28-worker-stop/1",
                    supervisor_pid=os.getpid(), worker_pids=[p.pid for p in children],
                    cause=stop_cause, reason=interrupted or error, signal=_STOP_SIGNAL,
                    failed_workers=[dict(pid=p.pid, return_code=p.returncode)
                                    for p in children if p.poll() not in (None, 0)],
                    requested_utc=utc()))
            # Notify all workers first so their own benchmark cleanup runs
            # concurrently instead of spending one grace period per card.
            for process in children:
                if process.poll() is None:
                    process.terminate()
            for process in children:
                stop_child(process)
        summary, progress = refresh(out, manifest, started)
        complete = summary["all_points_measured"] and len(children) == len(manifest["workers"]) and \
                   all(p.returncode == 0 for p in children) and not error and not interrupted
        progress["state"] = "INTERRUPTED_BY_SIGNAL" if interrupted else \
                            ("COMPLETE" if complete else "COMPLETE_WITH_ERRORS")
        progress.update(finished_utc=utc(), worker_return_codes=[p.returncode for p in children])
        if interrupted or error:
            progress["reason"] = interrupted or error
            progress["stop_cause"] = stop_cause
        save(out / "progress.json", progress)
        save(out / "completion.json", progress)
        save(out / "consumer-completion.json", progress)
        return 128 + _STOP_SIGNAL if interrupted else (0 if complete else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--single-case")
    args = parser.parse_args()
    out = args.out.resolve()
    manifest = read(out / "manifest.json")
    names = [j["case"] for j in manifest["jobs"]]
    assigned = [c for w in manifest["workers"] for c in w.get("cases", [])]
    devices = [w.get("physical_gpu", i) for i,w in enumerate(manifest["workers"])]
    if not names or len(set(names)) != len(names) or \
       (not manifest.get("dynamic_dispatch") and sorted(assigned) != sorted(names)) or \
       (manifest.get("pilot_case") is not None and manifest["pilot_case"] not in names) or \
       not devices or len(set(devices)) != len(devices) or \
       manifest["expected_points"] != 3 * len(names) or \
       manifest["expected_formal_samples"] != 9 * len(names) or \
       any(j["qubits"] != 28 or j["family"] not in ("QAOA", "QFT", "VQE") or
           j.get("is_alias", False) for j in manifest["jobs"]) or \
       {c["id"] for c in manifest["configs"]} != set(IDS) or len(manifest["configs"]) != 3 or \
       manifest.get("gpu_availability_policy") not in ("wait_idle", "shared"):
        raise ValueError("invalid full 28-qubit non-BV selection or worker assignment")
    for name in ("records", "logs", "workers", "reference-consumed", "claims", "device-preflight"):
        (out / name).mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, request_stop)
    for relative, digest in manifest["tooling_sha256"].items():
        if sha(out / relative) != digest:
            raise ValueError("frozen tool changed: " + relative)
    if args.worker is not None:
        if not 0 <= args.worker < len(manifest["workers"]):
            raise ValueError("worker index is outside manifest")
        return worker(out, manifest, args.worker, args.single_case)
    if args.single_case:
        raise ValueError("single-case requires a worker")
    return supervise(out, manifest)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StopRequested:
        raise SystemExit(128 + (_STOP_SIGNAL or signal.SIGTERM))
