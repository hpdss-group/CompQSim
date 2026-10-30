#!/usr/bin/env python3
"""Run the frozen 28-qubit preparation and comparison in this foreground session."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    args = parser.parse_args()
    out, source = args.out.resolve(), args.source_run.resolve()
    if (out / "session.json").exists() or (out / "manifest.json").exists():
        raise ValueError("session already initialized; inspect retained state before resuming")
    previous = read(source / "manifest.json")
    project = Path(previous["project"])
    selection = read(out / "selection.json")
    jobs = selection["jobs"]
    if len(jobs) != 88 or any(j["qubits"] != 28 or j["family"] == "BV" for j in jobs):
        raise ValueError("unexpected frozen full 28-qubit selection")
    if len({j["case"] for j in jobs}) != len(jobs):
        raise ValueError("duplicate cases")
    for relative, expected in previous["source_sha256"].items():
        if sha(project / relative) != expected:
            raise ValueError("numerical source differs from the previous frozen run: " + relative)
    extension_path = out / "benchmark-extension.json"
    extension = read(extension_path) if extension_path.exists() else None
    if extension:
        if extension.get("scope") != "benchmark-only binary FP64 reference support through 28 qubits":
            raise ValueError("unexpected benchmark extension scope")
        for role, original in previous["runners"].items():
            if extension["original_runner_sha256"][role] != original["sha256"]:
                raise ValueError("benchmark extension baseline identity differs")
        if sha(extension["build_provenance"]) != extension["build_provenance_sha256"]:
            raise ValueError("benchmark extension build provenance changed")
    runners = {}
    for role, original in previous["runners"].items():
        runner = dict(extension["runners"][role] if extension else original)
        runner["path"] = str(out / "binaries" / role / "compqsim_circuit_bench")
        runner["cache"] = str(out / "binaries" / role / "CMakeCache.txt")
        if sha(runner["path"]) != runner["sha256"] or sha(runner["cache"]) != runner["cache_sha256"]:
            raise ValueError("frozen executable or configuration identity changed")
        if extension:
            def control_flags(path):
                result = {}
                for line in Path(path).read_text().splitlines():
                    if ":" not in line or "=" not in line:
                        continue
                    key = line.split(":", 1)[0]
                    if key.startswith("COMPQSIM_RESEARCH_") or key in {
                            "COMPQSIM_ENABLE_CONTRACT_CHECKS", "COMPQSIM_ENABLE_PROFILING",
                            "COMPQSIM_HIPPFPL_SOURCE_DIR", "COMPQSIM_WITH_HIPPFPL",
                            "COMPQSIM_WITH_HIPSZ", "COMPQSIM_WITH_MPI"}:
                        result[key] = line.split("=", 1)[1]
                return result
            if control_flags(runner["cache"]) != control_flags(original["cache"]):
                raise ValueError("benchmark extension changed numerical control build options")
        runners[role] = runner
    tool_names = ("full28_reference_prepare.py", "full28_controls_audit.py",
                  "full28_controls_run.py", "full28_session.py")
    tooling = {"tooling/" + name: sha(out / "tooling" / name) for name in tool_names}
    prep_cmd = [sys.executable, "-u", str(out / "tooling/full28_reference_prepare.py"),
                "--out", str(out / "preparation"), "--generate", "--cpu-lists",
                "64-79", "80-95", "96-111", "--threads", "16", "--timeout", "86400",
                "--max-inflight", "8", "--min-free-gib", "24"]
    env = dict(os.environ, COMPQSIM_FULL28_PROJECT=str(project),
               COMPQSIM_FULL28_EXPORTER=str(out / "binaries/reference/compqsim_reference_export_large"),
               PYTHONDONTWRITEBYTECODE="1")
    children = []
    interrupted = False
    session = dict(state="PREPARING", pid=os.getpid(), started_utc=utc(),
                   execution="foreground session", source_run=str(source),
                   preparation_command=prep_cmd, gpu_availability_policy="wait_idle")

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        with (out / "logs/reference.log").open("xb") as stream:
            preparation = subprocess.Popen(prep_cmd, env=env, stdin=subprocess.DEVNULL,
                                           stdout=stream, stderr=subprocess.STDOUT)
        children.append(preparation)
        session["preparation_pid"] = preparation.pid
        save(out / "session.json", session)
        print(json.dumps(dict(event="REFERENCE_PREPARATION_STARTED", pid=preparation.pid,
                              output=str(out), updated_utc=utc())), flush=True)
        status_path = out / "preparation/status.json"
        while not status_path.exists():
            if preparation.poll() is not None:
                raise RuntimeError("reference preparation exited before publishing status")
            time.sleep(1)
        prepared = read(status_path)
        if {(j["case"], j["qasm_sha256"]) for j in prepared["cases"]} != {
                (j["case"], j["qasm_sha256"]) for j in jobs}:
            raise ValueError("preparation selection identity differs")
        manifest = dict(
            schema="compqsim.full28-controls-manifest/1", created_utc=utc(),
            project=str(project), jobs=prepared["cases"], configs=previous["configs"],
            runners=runners, workers=[dict(physical_gpu=i, cpus=list(range(128+8*i, 136+8*i)),
                                          cases=[j["case"] for j in jobs]) for i in range(4)],
            dynamic_dispatch=True, gpu_availability_policy="wait_idle",
            pilot_case="qaoa_regular3_n28_p2_s11",
            rocm_smi_path="/opt/dtk/bin/rocm-smi",
            expected_points=len(jobs)*3, expected_formal_samples=len(jobs)*9,
            warmup=1, repeats=3, point_timeout_seconds=7200, giant_point_timeout_seconds=86400,
            reference_processes=[dict(role="reference", pid=preparation.pid, command=prep_cmd,
                                     log=str(out / "logs/reference.log"))],
            tooling_sha256=tooling, source_sha256=previous["source_sha256"],
            git_branch=previous["git_branch"], git_head=previous["git_head"],
            git_status=subprocess.check_output(["git", "-c", "safe.directory="+str(project),
                                               "status", "--short"], cwd=project, text=True),
            numerical_source_run=str(source), hippfpl_revision=previous["hippfpl_revision"],
            abs_epsilon=.001*2**(-14), H_min=.999,
            runtime_library_path=previous["runtime_library_path"],
            order="cycle all six configuration permutations by frozen selection index",
            planner="native automatic defaults; no stage/block/group overrides",
            precision="FP32 complex state, interleaved AoS; independent FP64 reference",
            execution="foreground supervised session; no nohup or detached service",
            reference_retention=dict(max_inflight=8, min_free_gib=24,
                release="only newly generated reference binaries after all three audited comparisons",
                keep="reference SHA256, metadata, provenance and all measured results; old caches preserved"))
        if extension:
            manifest["benchmark_extension"] = extension
        save(out / "manifest.json", manifest)
        runner_cmd = [sys.executable, "-u", str(out / "tooling/full28_controls_run.py"),
                      "--out", str(out)]
        with (out / "logs/supervisor.log").open("xb") as stream:
            runner = subprocess.Popen(runner_cmd, env=env, stdin=subprocess.DEVNULL,
                                      stdout=stream, stderr=subprocess.STDOUT)
        children.append(runner)
        session.update(state="RUNNING", runner_pid=runner.pid, runner_command=runner_cmd)
        save(out / "session.json", session)
        previous_progress = None
        while runner.poll() is None:
            progress_path = out / "progress.json"
            if progress_path.exists():
                progress = read(progress_path)
                brief = {k: progress.get(k) for k in ("state", "recorded_points", "formal_samples",
                                                      "statuses", "references")}
                brief["worker_states"] = [w.get("state") for w in progress.get("workers", [])]
                if brief != previous_progress:
                    print(json.dumps(dict(event="PROGRESS", updated_utc=utc(), **brief)), flush=True)
                    previous_progress = brief
            time.sleep(5)
        result = runner.returncode
        if result == 0:
            # The producer owns the final reference-release bookkeeping.
            try:
                preparation.wait(timeout=30)
            except subprocess.TimeoutExpired:
                raise RuntimeError("comparison finished but reference producer did not finish bookkeeping")
            if preparation.returncode != 0:
                raise RuntimeError("reference producer finished with errors")
        session.update(state="COMPLETE" if result == 0 else "COMPLETE_WITH_ERRORS",
                       runner_return_code=result, finished_utc=utc())
        save(out / "session.json", session)
        return result
    except KeyboardInterrupt:
        interrupted = True
        session.update(state="INTERRUPTED", finished_utc=utc())
        save(out / "session.json", session)
        return 130
    except BaseException as error:
        session.update(state="FAILED", error=repr(error), finished_utc=utc())
        save(out / "session.json", session)
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in reversed(children):
            if child.poll() is None:
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    # Child scripts retain ownership of their own process groups.
                    # Leave evidence and surface incomplete cleanup rather than kill unrelated work.
                    print(json.dumps(dict(event="CHILD_CLEANUP_PENDING", pid=child.pid,
                                          interrupted=interrupted)), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
