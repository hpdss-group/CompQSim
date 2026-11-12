#!/usr/bin/env python3
"""电路基准外层驱动:配置清单 → 逐作业执行 → 失败分类 → 结果/清单落盘。

历史入口:本脚本与 ``configs/`` 绑定 ``develop@b9188d8`` 的旧版
``compqsim_circuit_bench``;它会传 ``--mode``/``--epsilon`` 并读取旧字段,
当前 runner 明确拒绝这些参数。不要与当前构建混用;当前生产入口见
``corpus_bench.py`` 与 ``benchmark/circuit/README.md``。

职责划分(需求 R2/R6):
  - 每个作业 = 一个 mpirun 子进程,只跑一个 实例×模式×精度×rank 配置;
    某 rank 执行失败触发 MPI_Abort 时子进程整体退出,失败记录由本脚本
    按退出码与 stderr 分类补记,矩阵不被中断;
  - 容量扫描的"链"语义(需求 §4.2):同 (family, mode, b/g, epsilon,
    ranks) 的作业按规模升序排列;出现容量/执行类失败后,该链更大规模
    直接 not_run(记录原因),不做无证据的更大规模尝试;accuracy_failed
    是质量结论,不停止链;
  - 运行清单 run_manifest.json:commit/dirty、runner 二进制 SHA256、
    mpirun 版本、主机/CPU、环境子集、配置 SHA——任何一个性能数字可
    追溯到冻结输入与可复现命令;
  - --print-command 导出单个作业的精确 mpirun 命令(profiling 入口:
    外部采集器包裹同一条命令,不再为采集另写简化电路)。

失败分类优先级:runner 自身 JSONL 记录(配置类失败/成功/accuracy) →
stderr 关键字(host/device 预算) → 退出码(42/MPI_Abort → runtime_error,
124/超时 → timeout)。

用法:
  python3 benchmark/circuit/scripts/sweep.py --config benchmark/circuit/configs/smoke.json \
      --corpus corpus/mqtbench-performance \
      --runner build/dtk-hip-release-bench/compqsim_circuit_bench \
      --results build/benchmark-results/smoke
  常用:--dry-run(只列矩阵)/ --only <substr>(过滤)/
        --print-command <substr>(导出命令)/ --stop-on-error
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# 终止链条的分类:容量/执行/配置边界(再大只会同样失败);
# accuracy_failed 属于质量结论,保留链上更大规模的探索。
CHAIN_STOP_STATUS = {"host_budget", "device_budget", "timeout", "runtime_error",
                     "config_error", "unsupported", "missing_input"}

AUTO_VERIFY = {"ghz": "analytic:ghz", "wstate": "analytic:w"}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_epsilon(spec, size: int):
    """epsilon 支持 绝对值 或 {"alpha": a}(= a * 2^(-n/2),需求 §5.1)。"""
    if spec is None:
        return None, None
    if isinstance(spec, (int, float)):
        return float(spec), None
    if isinstance(spec, dict):
        alpha = float(spec.get("alpha", 0.0))
        if alpha <= 0:
            raise SystemExit(f"bad epsilon spec: {spec}")
        eps = alpha * 2.0 ** (-size / 2.0)
        return eps, alpha
    raise SystemExit(f"bad epsilon spec: {spec}")


class Job:
    def __init__(self, run_cfg, defaults, size, mode, ranks, eps_idx, eps_spec):
        self.family = run_cfg.get("family", "?")
        self.instance = run_cfg.get("instance") or f"{self.family}_{size}q"
        self.size = size
        self.mode = mode
        self.ranks = ranks
        self.eps_spec = eps_spec
        self.eps, self.alpha = resolve_epsilon(eps_spec, size) if (
            mode == "blocked-hipszp" and eps_spec is not None) else (None, None)
        merged = dict(defaults)
        merged.update({k: v for k, v in run_cfg.items()
                       if k not in ("family", "sizes", "modes", "instance",
                                    "epsilon", "ranks")})
        self.cfg = merged
        self.b = merged.get("b", 0)
        self.g = merged.get("g", 0)
        self.repeats = int(merged.get("repeats", 5))
        self.warmup = int(merged.get("warmup", 1))
        self.queries = int(merged.get("queries", 0))
        self.timeout_s = int(merged.get("timeout_s", 3600))
        self.verify = merged.get("verify", "auto")
        if self.verify == "auto":
            self.verify = AUTO_VERIFY.get(self.family, "light")
        self.fidelity_min = float(merged.get("fidelity_min", 0.0))
        self.norm_tol = float(merged.get("norm_tol", 1e-3))
        self.device_budget_mb = int(merged.get("device_budget_mb", 0))
        self.host_budget_mb = int(merged.get("host_budget_mb", 0))
        self.window_budget_mb = int(merged.get("window_budget_mb", 0))
        eps_tag = "" if self.eps is None else f".a{self.alpha:g}" if self.alpha else ".eps"
        self.job_id = (f"{self.instance}.{self.mode}"
                       + (f".b{self.b}g{self.g}" if self.b or self.g else "")
                       + eps_tag + f".r{ranks}")

    def chain_key(self):
        return (self.family, self.mode, self.b, self.g,
                repr(self.eps_spec), self.ranks)

    def command(self, args, results_dir: Path) -> list:
        qasm = Path(args.corpus) / f"{self.instance}.qasm"
        meta = Path(args.corpus) / f"{self.instance}.meta"
        out_json = results_dir / "runs" / f"{self.job_id}.json"
        cmd = [args.mpirun, "-np", str(self.ranks)]
        if os.geteuid() == 0:
            cmd.append("--allow-run-as-root")
        cmd += [str(Path(args.runner).resolve()),
                "--qasm", str(qasm), "--meta", str(meta),
                "--mode", self.mode,
                "--repeats", str(self.repeats),
                "--warmup", str(self.warmup),
                "--verify", self.verify,
                "--norm-tol", repr(self.norm_tol),
                "--label", self.job_id,
                "--out", str(out_json)]
        if self.b:
            cmd += ["--block-qubits", str(self.b)]
        if self.g:
            cmd += ["--group-qubits", str(self.g)]
        if self.eps is not None:
            cmd += ["--epsilon", "%.6e" % self.eps]
        if self.fidelity_min > 0:
            cmd += ["--fidelity-min", repr(self.fidelity_min)]
        if self.queries:
            cmd += ["--queries", str(self.queries)]
        if self.device_budget_mb:
            cmd += ["--device-budget-mb", str(self.device_budget_mb)]
        if self.host_budget_mb:
            cmd += ["--host-budget-mb", str(self.host_budget_mb)]
        if self.window_budget_mb:
            cmd += ["--window-budget-mb", str(self.window_budget_mb)]
        return cmd


def expand_jobs(config: dict) -> list:
    defaults = config.get("defaults", {})
    eps_default = config.get("defaults", {}).get("epsilon")
    jobs = []
    for run_cfg in config.get("runs", []):
        sizes = run_cfg.get("sizes") or []
        if not sizes and run_cfg.get("instance"):
            # instance 形如 <stem>_<N>q:规模从命名解析(与生成器约定一致)。
            tail = run_cfg["instance"].rsplit("_", 1)[-1]
            if tail.endswith("q"):
                sizes = [int(tail[:-1])]
        modes = run_cfg.get("modes") or defaults.get("modes", ["blocked-raw"])
        ranks_list = run_cfg.get("ranks") or defaults.get("ranks", [1])
        eps_specs = run_cfg.get("epsilon") or eps_default or [None]
        if not isinstance(eps_specs, list):
            eps_specs = [eps_specs]
        if not isinstance(ranks_list, list):
            ranks_list = [ranks_list]
        family = run_cfg.get("family", run_cfg.get("instance", "?").rsplit("_", 1)[0])
        run_cfg = dict(run_cfg)
        run_cfg.setdefault("family", family)
        for size in sizes:
            for mode in modes:
                for eps_spec in eps_specs:
                    for ranks in ranks_list:
                        jobs.append(Job(run_cfg, defaults, size, mode, ranks,
                                        0, eps_spec))
    # 链序:同链按规模升序紧邻排列(稳定排序,保留配置声明顺序)。
    jobs.sort(key=lambda j: (j.chain_key(), j.size))
    # job_id 冲突(同 实例×模式×b/g×eps×ranks 出现多次)时加序号后缀,
    # 避免相互覆盖 runs/ 记录文件。
    seen: dict = {}
    for j in jobs:
        if j.job_id in seen:
            seen[j.job_id] += 1
            j.job_id = f"{j.job_id}.dup{seen[j.job_id]}"
        else:
            seen[j.job_id] = 0
    return jobs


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


def read_runner_record(out_json: Path, stdout_text: str) -> dict | None:
    """优先读 runner 落盘记录;否则从 stdout 提取(UCX 等可能污染 stdout,
    只取以 '{' 开头且可解析的行,取最后一条)。"""
    if out_json.exists():
        try:
            lines = [l for l in out_json.read_text().splitlines() if l.strip()]
            return json.loads(lines[-1])
        except Exception:
            pass
    for line in reversed(stdout_text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                rec = json.loads(line)
                if isinstance(rec, dict) and "run" in rec:
                    return rec
            except Exception:
                continue
    return None


def git_info() -> dict:
    def run(*cmd):
        try:
            return subprocess.run(["git", *cmd], cwd=REPO_ROOT, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD") or "unknown",
            "dirty": bool(status),
            "status_head": "\n".join(status.splitlines()[:20])}


def host_info() -> dict:
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    return {"hostname": platform.node(), "uname": platform.platform(),
            "cpu_model": cpu, "python": sys.version.split()[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--corpus", default="corpus/mqtbench-performance")
    ap.add_argument("--runner", required=True)
    ap.add_argument("--results", default=None,
                    help="结果目录(默认 build/benchmark-results/<config 名>)")
    ap.add_argument("--mpirun", default=os.environ.get("MPIRUN", "mpirun"))
    ap.add_argument("--timeout", type=float, default=None,
                    help="覆盖所有作业的超时(秒)")
    ap.add_argument("--only", default=None, help="job_id 子串过滤")
    ap.add_argument("--dry-run", action="store_true", help="只列出作业矩阵")
    ap.add_argument("--print-command", default=None, metavar="SUBSTR",
                    help="导出匹配子串的作业命令(不执行;profiling 入口)")
    ap.add_argument("--stop-on-error", action="store_true")
    args = ap.parse_args()

    config_path = Path(args.config)
    config = json.loads(config_path.read_text())
    jobs = expand_jobs(config)
    if args.only:
        jobs = [j for j in jobs if args.only in j.job_id]
    if args.timeout is not None:
        for j in jobs:
            j.timeout_s = int(args.timeout)

    print(f"sweep '{config.get('name', config_path.stem)}': {len(jobs)} jobs")
    runner_path = Path(args.runner)
    results_dir = Path(args.results) if args.results else (
        REPO_ROOT / "build/benchmark-results" / config_path.stem)

    if args.print_command is not None:
        # profiling 入口:导出与正式基准同一冻结输入的精确命令,供外部
        # 采集器包裹(XProf/XCompute/hipprof),不为采集另写简化电路。
        for j in jobs:
            if args.print_command in j.job_id:
                print(" ".join(j.command(args, results_dir)))
        return

    if args.dry_run:
        for j in jobs:
            eps = ("%.3e" % j.eps) if j.eps is not None else "-"
            print(f"  {j.job_id:60s} verify={j.verify:12s} eps={eps} "
                  f"reps={j.repeats} tmo={j.timeout_s}s")
        return

    if not runner_path.exists():
        raise SystemExit(f"runner not found: {runner_path}")
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    results_jsonl = results_dir / "results.jsonl"

    mpirun_version = ""
    try:
        mpirun_version = subprocess.run([args.mpirun, "--version"],
                                        capture_output=True, text=True,
                                        timeout=15).stdout.splitlines()[0]
    except Exception:
        pass
    manifest = {
        "schema": "compqsim.sweep.manifest/1",
        "sweep": config.get("name", config_path.stem),
        "started_utc": utc(),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "corpus_dir": str(Path(args.corpus).resolve()),
        "runner_path": str(runner_path.resolve()),
        "runner_sha256": sha256_file(runner_path),
        "mpirun": args.mpirun,
        "mpirun_version": mpirun_version,
        "git": git_info(),
        "host": host_info(),
        "env": {k: os.environ.get(k, "") for k in
                ("LD_LIBRARY_PATH", "HIP_VISIBLE_DEVICES", "ROCM_PATH", "MPI_HOME",
                 "OMP_NUM_THREADS")},
        "notes": config.get("notes", ""),
    }
    (results_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    counts: dict = {}
    stopped_chains: dict = {}
    started = time.time()
    with open(results_jsonl, "a") as sink:
        for job in jobs:
            chain = job.chain_key()
            if chain in stopped_chains:
                record = {"sweep": manifest["sweep"], "job_id": job.job_id,
                          "status": "not_run",
                          "reason": f"chain stopped: {stopped_chains[chain]}",
                          "started_utc": utc()}
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                counts["not_run"] = counts.get("not_run", 0) + 1
                continue

            qasm = Path(args.corpus) / f"{job.instance}.qasm"
            if not qasm.exists():
                record = {"sweep": manifest["sweep"], "job_id": job.job_id,
                          "status": "not_run", "reason": f"missing {qasm}",
                          "started_utc": utc()}
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                counts["not_run"] = counts.get("not_run", 0) + 1
                if config.get("chains", False):
                    stopped_chains[chain] = f"missing input at {job.size}q"
                continue

            cmd = job.command(args, results_dir)
            print(f"[{utc()}] RUN {job.job_id} (timeout {job.timeout_s}s)")
            t0 = time.time()
            timed_out = False
            # start_new_session:超时杀整个进程组(mpirun 及其 rank 子进程),
            # 大态作业不得泄漏设备内存。
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True,
                                    start_new_session=True)
            try:
            #pylint: disable=unnecessary-pass
                out, err = proc.communicate(timeout=job.timeout_s)
                rc, stdout_text, stderr_text = proc.returncode, out, err
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = 124
                try:
                    os.killpg(os.getpgid(proc.pid), 9)
                except Exception:
                    proc.kill()
                out, err = proc.communicate()
                stdout_text, stderr_text = out or "", err or ""
            duration = time.time() - t0

            out_json = results_dir / "runs" / f"{job.job_id}.json"
            log = results_dir / "runs" / f"{job.job_id}.log"
            log.write_text(
                f"# command: {' '.join(cmd)}\n# rc={rc} duration={duration:.1f}s\n"
                f"# stdout:\n{stdout_text}\n# stderr:\n{stderr_text}\n")

            runner_record = read_runner_record(out_json, stdout_text)
            status, reason = classify(rc, stderr_text, runner_record, timed_out)
            record = {"sweep": manifest["sweep"], "job_id": job.job_id,
                      "family": job.family, "size": job.size, "mode": job.mode,
                      "ranks": job.ranks, "b": job.b, "g": job.g,
                      "epsilon": job.eps, "epsilon_alpha": job.alpha,
                      "verify": job.verify, "repeats": job.repeats,
                      "started_utc": utc(), "duration_s": round(duration, 3),
                      "rc": rc, "status": status,
                      "failure_reason": reason,
                      "mpirun_cmd": " ".join(cmd),
                      "runner_record": runner_record}
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            counts[status] = counts.get(status, 0) + 1
            print(f"          -> {status}"
                  + (f" ({reason[:120]})" if reason else "")
                  + f" in {duration:.1f}s")

            if (config.get("chains", False)
                    and status in CHAIN_STOP_STATUS):
                stopped_chains[chain] = f"{status} at {job.size}q"
            if args.stop_on_error and status not in ("success", "accuracy_failed",
                                                     "not_run"):
                print("stop-on-error: aborting remaining matrix")
                break

    manifest["finished_utc"] = utc()
    manifest["wall_s"] = round(time.time() - started, 1)
    manifest["job_counts"] = counts
    (results_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"done in {manifest['wall_s']}s: " +
          ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print(f"results: {results_jsonl}")
    print(f"summary: python3 benchmark/circuit/scripts/summarize.py --results {results_dir}")


if __name__ == "__main__":
    main()
