#!/usr/bin/env python3
"""Freeze all 88 non-BV 24q cases and prepare independent FP64 references.

The 2,306,072-gate QASMB case stays in every selection/status file and requires
--generate-giant explicitly. Only the fixed CPU exporter is launched; no GPU,
simulator, codec, planner override, source regeneration or host change occurs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time

ROOT = Path(os.environ.get("COMPQSIM_FULL24_PROJECT", "/workspace/CompQSim-fidelity-adaptive")).resolve()
CORPUS = Path("/workspace/Quantum_Circuits_DCU_20261028")
DATASET = CORPUS / "dataset"
EXPORTER = Path(os.environ.get("COMPQSIM_FULL24_EXPORTER",
    "/workspace/CompQSim/build/benchmark-tools/large-reference/compqsim_reference_export_large")).resolve()
EXPORTER_SHA = "409746d94651ac684b0be825bbe2d5a0eff2e6ab31d672425fe40904182ad132"
MANIFEST_SHA = "8615c157a4d009909d330cd233bd46eda57d54f42adb5f741d74530f65f1305a"
GIANT = "qasmb_vqe_n24"
REF_BYTES = 16 * (1 << 24)
CACHE_DIRS = (
    Path("/workspace/CompQSim-fidelity-abs/build/fidelity-abs-expanded-20261028/references"),
    Path("/workspace/CompQSim-fidelity-search/build/quick-fidelity/references"),
    ROOT / "build/research-growth-cap/expanded-01/references",
    ROOT / "build/research-square-sum/expanded-01/references",
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def cpu_set(spec):
    result = set()
    for part in spec.split(","):
        ends = part.split("-")
        require(len(ends) in (1, 2), "bad CPU list")
        start, end = int(ends[0]), int(ends[-1])
        require(0 <= start <= end, "bad CPU range")
        result.update(range(start, end + 1))
    return result


def group(job, flagged):
    if job["case"] in flagged:
        return "vqe_chemistry_source_quality_flagged"
    if job["family"] == "QAOA":
        return "qaoa_unoptimized" if job["parameter_status"] == "unoptimized_seeded" else "qaoa_fixed_angles"
    if job["family"] == "QFT":
        return "qft"
    if job["domain"] == "physics":
        return "vqe_physics_optimized"
    if job["domain"] == "chemistry":
        return "vqe_chemistry_main"
    if job["parameter_status"] == "unoptimized_seeded":
        return "vqe_scaling_unoptimized"
    return "vqe_published_optimization_not_certified"


def validate_plan(plan, job):
    require(plan["num_qubits"] == 24 and plan["num_ops"] == job["gates"], "plan circuit mismatch")
    require(plan["block_qubits"] == 16 and plan["group_qubits"] == 22, "native planner defaults changed")
    require(plan["global_phase"] == job.get("global_phase", 0), "plan global phase mismatch")


def validate_cache(binary, job):
    metadata = binary.with_suffix(".json")
    require(metadata.is_file(), "reference has no verified metadata: " + str(binary))
    saved = json.loads(metadata.read_text())
    identity = dict(qasm_sha256=job["qasm_sha256"], exporter_sha256=EXPORTER_SHA,
                    format="binary-fp64-le-interleaved", amplitudes=1 << 24)
    require(saved["identity"] == identity, "reference identity mismatch: " + str(binary))
    require(binary.stat().st_size == REF_BYTES, "reference size mismatch: " + str(binary))
    require(sha(binary) == saved["sha256"], "reference hash mismatch: " + str(binary))
    validate_plan(saved["plan"], job)
    norm = saved["stats"]["reference_norm_squared"]
    require(math.isfinite(norm) and abs(norm - 1) <= 1e-9, "reference norm check failed")
    return dict(reference=str(binary), reference_sha256=saved["sha256"],
                reference_metadata=str(metadata), reference_metadata_sha256=sha(metadata),
                plan=saved["plan"], reference_verified_utc=utc())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--generate-regular", action="store_true")
    ap.add_argument("--generate-giant", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cpu-lists", nargs="+", default=[])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()
    out = args.out.resolve()
    require(out.is_relative_to(ROOT / "build"), "all preparation artifacts must remain under this build directory")
    require(args.threads > 0 and args.timeout > 0, "positive threads and timeout required")
    generating = args.generate_regular or args.generate_giant
    require(not generating or 1 <= len(args.cpu_lists) <= 2, "generation requires one or two CPU worker lists")
    affinity = os.sched_getaffinity(0)
    worker_sets = [cpu_set(spec) for spec in args.cpu_lists]
    for cpus in worker_sets:
        require(len(cpus) == args.threads and cpus <= affinity,
                "worker CPU list must contain exactly --threads permitted CPUs")
    require(not worker_sets or len(set.union(*worker_sets)) == sum(map(len, worker_sets)),
            "worker CPU affinities overlap")
    if worker_sets:
        os.sched_setaffinity(0, worker_sets[0])
    require(sha(EXPORTER) == EXPORTER_SHA, "independent exporter changed")
    require(sha(DATASET / "manifest.json") == MANIFEST_SHA, "frozen corpus manifest changed")
    if out.exists():
        require(args.resume, "output exists; retain evidence and use explicit --resume")
    else:
        require(not args.resume, "cannot resume a missing preparation")
        out.mkdir(parents=True)
    previous_rows = {}
    if (out / "status.json").exists():
        previous = json.loads((out / "status.json").read_text())
        require(not any(row["status"] == "RUNNING" for row in previous["cases"]),
                "active or interrupted generation is retained; inspect it before a new invocation")
        previous_rows = {row["case"]: row for row in previous["cases"]}
    invocation = out / ("invocation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    invocation.mkdir()
    verify = subprocess.run(["python3", str(CORPUS / "verify.py")],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (invocation / "corpus-verify.log").write_text(verify.stdout)
    require(verify.returncode == 0, "frozen corpus verification failed")
    command = ["python3", str(DATASET / "select.py"), "--qubits", "24", "--family",
               "QAOA", "QFT", "VQE", "--view", "all_unique", "--format", "json"]
    selected_text = subprocess.check_output(command, text=True)
    selection = json.loads(selected_text)
    jobs = selection["jobs"]
    require(selection["count"] == len(jobs) == 88, "complete non-BV 24q scope changed")
    require(sum(j["case"] == GIANT for j in jobs) == 1, "giant case was dropped")
    for key in ("case", "canonical_case", "native_sha256", "qasm_sha256"):
        require(len({j[key] for j in jobs}) == 88, "duplicate circuit identity: " + key)
    frozen_path = out / "selection.json"
    if frozen_path.exists():
        require(frozen_path.read_text() == selected_text, "selection changed since previous invocation")
    else:
        frozen_path.write_text(selected_text)
    with (DATASET / "source_quality_flags.csv").open(newline="") as stream:
        flagged = {r["case"] for r in csv.DictReader(stream)}
    provenance = EXPORTER.parent / "provenance.json"
    save(invocation / "provenance.json", dict(
        created_utc=utc(), pid=os.getpid(), project_root=str(ROOT), argv=vars(args) | {"out": str(out)},
        selector_command=command, selection_sha256=sha(frozen_path),
        dataset_manifest_sha256=MANIFEST_SHA, source_quality_flags_sha256=sha(DATASET / "source_quality_flags.csv"),
        exporter=str(EXPORTER), exporter_sha256=EXPORTER_SHA,
        exporter_provenance=json.loads(provenance.read_text()), exporter_provenance_sha256=sha(provenance),
        driver_sha256=sha(__file__), cpu_affinities=[sorted(x) for x in worker_sets],
        state_bytes_per_reference=REF_BYTES, serialization_buffer_bytes=1 << 20,
        scope="all 88 retained; giant generation requires an explicit flag"))
    rows = []
    for job in jobs:
        name = job["case"]
        qasm = (DATASET / job["qasm_path"]).resolve()
        require(qasm.is_relative_to(DATASET) and sha(qasm) == job["qasm_sha256"], "QASM changed: " + name)
        require(not job["is_alias"] and job["global_phase"] == 0, "unsupported identity or phase")
        sidecar = out / "metadata" / (name + ".meta")
        sidecar.parent.mkdir(exist_ok=True)
        text = f"qasm_sha256: {job['qasm_sha256']}\nfamily: {job['family']}\ncase: {name}\n"
        if sidecar.exists():
            require(sidecar.read_text() == text, "sidecar changed")
        else:
            sidecar.write_text(text)
        row = dict(job, group=group(job, flagged), qasm=str(qasm),
                   source_metadata_sha256=sha(qasm.parent / "metadata.json"),
                   sidecar=str(sidecar), sidecar_sha256=sha(sidecar),
                   source_quality_flagged=name in flagged, status="NOT_RUN")
        candidates = [directory / (name + ".f64") for directory in (out / "references", *CACHE_DIRS)]
        available = [p for p in candidates if p.is_file()]
        if available:
            found = [validate_cache(p, job) for p in available]
            require(len({x["reference_sha256"] for x in found}) == 1, "conflicting reference caches")
            row.update(found[0], status="READY", provenance="existing independently generated FP64 reference; hash rechecked")
        else:
            row["reason"] = "giant reference deferred unless explicitly requested" if name == GIANT else "reference not prepared"
            prior = previous_rows.get(name, {})
            if prior.get("status") == "FAILED":
                row.update(status="FAILED", error=prior["error"],
                           finished_utc=prior.get("finished_utc"),
                           reason="previous failed generation retained without retry")
        rows.append(row)
    lock = threading.Lock()

    def publish():
        counts = {state: sum(r["status"] == state for r in rows)
                  for state in ("READY", "NOT_RUN", "RUNNING", "FAILED")}
        save(out / "status.json", dict(schema="compqsim.full24-reference-preparation/1",
            updated_utc=utc(), preparation_pid=os.getpid(), invocation=str(invocation),
            count=88, counts=counts, selection=str(frozen_path),
            selection_sha256=sha(frozen_path), exporter_sha256=EXPORTER_SHA,
            cases=rows, complete=counts["READY"] == 88))

    publish()
    print(json.dumps(dict(status="CACHES_VERIFIED", pid=os.getpid(), ready=sum(r["status"] == "READY" for r in rows),
                          total=88, status_file=str(out / "status.json"))), flush=True)
    tasks = queue.Queue()
    for row in rows:
        requested = args.generate_giant if row["case"] == GIANT else args.generate_regular
        if row["status"] != "READY" and requested:
            # Never silently rerun a partial/failed generation.
            binary = out / "references" / (row["case"] + ".f64")
            require(not binary.exists() and not binary.with_suffix(".f64.partial").exists(),
                    "unverified reference output is retained: " + str(binary))
            prior = out / "reference-logs" / row["case"]
            require(not prior.exists(), "prior generation attempt retained; use a new output directory")
            tasks.put(row)
    scheduled = tasks.qsize()

    def run_tool(row, slot, phase, extra):
        dest = out / "reference-logs" / row["case"]
        dest.mkdir(parents=True, exist_ok=True)
        cmd = ["taskset", "-c", args.cpu_lists[slot], str(EXPORTER), "--qasm", row["qasm"], *extra]
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_THREAD_LIMIT=str(args.threads),
                   OMP_DYNAMIC="FALSE", OMP_PROC_BIND="TRUE", OMP_PLACES="cores", OPENBLAS_NUM_THREADS="1")
        save(dest / (phase + ".command.json"), dict(argv=cmd, started_utc=utc(),
            env={k: env[k] for k in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES", "OPENBLAS_NUM_THREADS")}))
        with (dest / (phase + ".stdout")).open("w") as stdout, (dest / (phase + ".stderr")).open("w") as stderr:
            started = time.monotonic()
            proc = subprocess.Popen(cmd, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
            with lock:
                row.update(child_pid=proc.pid, phase=phase, worker=slot, cpu_list=args.cpu_lists[slot])
                publish()
            timed_out = False
            try:
                rc = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                rc = proc.returncode
            duration = time.monotonic() - started
        save(dest / (phase + ".exit.json"), dict(return_code=rc, timed_out=timed_out, duration_s=duration, finished_utc=utc()))
        require(rc == 0 and not timed_out, f"{phase} failed rc={rc}, timeout={timed_out}")
        return json.loads((dest / (phase + ".stdout")).read_text()), duration, cmd

    def worker(slot):
        while True:
            try:
                row = tasks.get_nowait()
            except queue.Empty:
                return
            with lock:
                row.update(status="RUNNING", started_utc=utc())
                publish()
            print(json.dumps(dict(status="RUNNING", case=row["case"], worker=slot)), flush=True)
            try:
                require(sha(EXPORTER) == EXPORTER_SHA and sha(row["qasm"]) == row["qasm_sha256"], "source changed before generation")
                plan, _, _ = run_tool(row, slot, "plan", ["--plan-only"])
                validate_plan(plan, row)
                binary = out / "references" / (row["case"] + ".f64")
                binary.parent.mkdir(exist_ok=True)
                stats, duration, cmd = run_tool(row, slot, "reference", ["--out", str(binary)])
                require(stats["reference_bytes"] == REF_BYTES and binary.stat().st_size == REF_BYTES, "generated reference size mismatch")
                validate_plan(stats, row)
                require(math.isfinite(stats["reference_norm_squared"]) and abs(stats["reference_norm_squared"] - 1) <= 1e-9,
                        "generated FP64 reference norm mismatch")
                saved = dict(identity=dict(qasm_sha256=row["qasm_sha256"], exporter_sha256=EXPORTER_SHA,
                    format="binary-fp64-le-interleaved", amplitudes=1 << 24), sha256=sha(binary),
                    stats=stats, duration_s=duration, command=cmd, plan=plan)
                metadata = binary.with_suffix(".json")
                save(metadata, saved)
                with lock:
                    row.update(status="READY", reference=str(binary), reference_sha256=saved["sha256"],
                               reference_metadata=str(metadata), reference_metadata_sha256=sha(metadata),
                               plan=plan, reference_verified_utc=utc(), provenance="generated independent FP64 CPU reference")
                    row.pop("child_pid", None)
                    row.pop("reason", None)
                    publish()
                print(json.dumps(dict(status="READY", case=row["case"], duration_s=duration)), flush=True)
            except Exception as error:
                with lock:
                    row.update(status="FAILED", error=repr(error), finished_utc=utc())
                    row.pop("child_pid", None)
                    publish()
                print(json.dumps(dict(status="FAILED", case=row["case"], error=repr(error))), flush=True)
            finally:
                tasks.task_done()

    if scheduled:
        with ThreadPoolExecutor(max_workers=len(worker_sets)) as pool:
            futures = [pool.submit(worker, i) for i in range(len(worker_sets))]
            for future in futures:
                future.result()
    publish()
    failures = sum(r["status"] == "FAILED" for r in rows)
    completion = dict(status="FAILED" if failures else "COMPLETE_REQUESTED_SCOPE", finished_utc=utc(),
        ready=sum(r["status"] == "READY" for r in rows), total=88, scheduled=scheduled,
        failed=failures, giant_status=next(r["status"] for r in rows if r["case"] == GIANT))
    save(invocation / "completion.json", completion)
    print(json.dumps(completion), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
