#!/usr/bin/env python3
"""汇总 sweep 结果(results.jsonl)为 CSV 与 Markdown(需求 R6/最终报告)。

历史入口:只消费 ``develop@b9188d8`` 旧 runner/sweep 的字段;当前 runner
的结果 schema 不同,勿与当前构建混用。当前入口见 ``corpus_bench.py``。

- CSV:固定列,缺失值留空(不填 0),便于后续任何工具消费;
- Markdown:
    * 状态计数总览;
    * 分族×模式明细表(规模 → 中位墙钟 / payload 压缩率 / fidelity / 状态);
    * raw vs hipSz 配对表:同 实例×b/g×ranks×规模 的 blocked-raw 与
      blocked-hipszp(同 alpha 组)中位墙钟之比 —— 仅当双方均 success
      时给出;accuracy_failed 的 hipszp 点不参与速度比(不以牺牲 fidelity
      的点宣称提速,需求 §9);
    * 失败/未运行清单(带原因),保证失败结果可见。

用法:
  python3 benchmark/circuit/scripts/summarize.py --results build/benchmark-results/smoke
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

CSV_COLUMNS = [
    "job_id", "family", "size", "mode", "ranks", "b", "g", "epsilon",
    "epsilon_alpha", "verify", "repeats", "status", "failure_reason",
    "duration_s",
    "wall_median_ms", "wall_iqr_ms", "wall_min_ms", "wall_max_ms",
    "host_submit_ms_last", "device_ms_last", "init_wall_ms_last",
    "execute_wall_ms_last",
    "payload_ratio", "materialization_amplification", "raw_fallback_ratio",
    "persistent_payload_bytes", "persistent_reserved_bytes",
    "pool_idle_retained_bytes", "device_resident_bytes",
    "host_peak_transient_bytes", "blocks_materialized", "blocks_encoded",
    "encode_calls_hipszp", "encode_calls_raw", "raw_fallbacks",
    "performance_collected", "encode_rounds",
    "fidelity", "norm", "l2_phase_aligned", "norm_dev",
    "raw_state_bytes", "qasm_sha256", "runner_status", "mpirun_cmd",
]


def runner_field(rec: dict, section: str, key: str):
    rr = rec.get("runner_record") or {}
    return (rr.get(section) or {}).get(key)


def fmt(v, digits=6):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="sweep 结果目录")
    ap.add_argument("--jsonl", default=None,
                    help="显式 JSONL 路径(默认 <results>/results.jsonl)")
    args = ap.parse_args()

    results_dir = Path(args.results)
    jsonl = Path(args.jsonl) if args.jsonl else results_dir / "results.jsonl"
    records = []
    for line in jsonl.read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))

    # ---- CSV ----
    csv_path = results_dir / "summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for rec in records:
            rr = rec.get("runner_record") or {}
            timing = rr.get("timing") or {}
            reps = timing.get("reps") or []
            last = reps[-1] if reps else {}
            stats = rr.get("stats") or {}
            ver = rr.get("verification") or {}
            metrics = rr.get("metrics") or {}
            norm = ver.get("norm")
            row = {
                "job_id": rec.get("job_id"),
                "family": rec.get("family"),
                "size": rec.get("size"),
                "mode": rec.get("mode"),
                "ranks": rec.get("ranks"),
                "b": rec.get("b"), "g": rec.get("g"),
                "epsilon": rec.get("epsilon"),
                "epsilon_alpha": rec.get("epsilon_alpha"),
                "verify": rec.get("verify"),
                "repeats": rec.get("repeats"),
                "status": rec.get("status"),
                "failure_reason": rec.get("failure_reason"),
                "duration_s": rec.get("duration_s"),
                "wall_median_ms": timing.get("wall_median_ms"),
                "wall_iqr_ms": timing.get("wall_iqr_ms"),
                "wall_min_ms": timing.get("wall_min_ms"),
                "wall_max_ms": timing.get("wall_max_ms"),
                "host_submit_ms_last": last.get("host_submit_ms"),
                "device_ms_last": last.get("device_ms"),
                "init_wall_ms_last": last.get("init_wall_ms"),
                "execute_wall_ms_last": last.get("execute_wall_ms"),
                "payload_ratio": metrics.get("payload_ratio"),
                "materialization_amplification": metrics.get("materialization_amplification"),
                "raw_fallback_ratio": metrics.get("raw_fallback_ratio"),
                "persistent_payload_bytes": stats.get("persistent_payload_bytes"),
                "persistent_reserved_bytes": stats.get("persistent_reserved_bytes"),
                "pool_idle_retained_bytes": stats.get("pool_idle_retained_bytes"),
                "device_resident_bytes": stats.get("device_resident_bytes"),
                "host_peak_transient_bytes": stats.get("host_peak_transient_bytes"),
                "blocks_materialized": stats.get("blocks_materialized"),
                "blocks_encoded": stats.get("blocks_encoded"),
                "encode_calls_hipszp": stats.get("encode_calls_hipszp"),
                "encode_calls_raw": stats.get("encode_calls_raw"),
                "raw_fallbacks": stats.get("raw_fallbacks"),
                "performance_collected": stats.get("performance_collected"),
                "encode_rounds": stats.get("encode_rounds"),
                "fidelity": ver.get("fidelity"),
                "norm": norm,
                "l2_phase_aligned": ver.get("l2_phase_aligned"),
                "norm_dev": (abs(norm - 1.0) if isinstance(norm, float) else None),
                "raw_state_bytes": metrics.get("raw_state_bytes"),
                "qasm_sha256": runner_field(rec, "source", "qasm_sha256"),
                "runner_status": (rr.get("run") or {}).get("status"),
                "mpirun_cmd": rec.get("mpirun_cmd"),
            }
            w.writerow([fmt(row[c]) for c in CSV_COLUMNS])

    # ---- Markdown ----
    md = ["# 电路基准汇总", "",
          f"- 来源: `{jsonl}`",
          f"- 记录数: {len(records)}", ""]
    counts = defaultdict(int)
    for rec in records:
        counts[rec.get("status", "?")] += 1
    md += ["## 状态总览", "",
           "| 状态 | 数量 |", "|---|---|"]
    for status in sorted(counts):
        md.append(f"| {status} | {counts[status]} |")
    md.append("")

    md += ["## 分组明细(family × mode)", "",
           "| family | mode | b | g | ranks | size | 状态 | median(ms) | "
           "payload比 | fidelity | norm | 备注 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rec in records:
        rr = rec.get("runner_record") or {}
        timing = rr.get("timing") or {}
        ver = rr.get("verification") or {}
        metrics = rr.get("metrics") or {}
        note = rec.get("failure_reason") or ""
        md.append(
            f"| {rec.get('family','')} | {rec.get('mode','')} "
            f"| {rec.get('b','')} | {rec.get('g','')} | {rec.get('ranks','')} "
            f"| {rec.get('size','')}q | {rec.get('status','')} "
            f"| {fmt(timing.get('wall_median_ms'), 5)} "
            f"| {fmt(metrics.get('payload_ratio'), 4)} "
            f"| {fmt(ver.get('fidelity'), 6)} | {fmt(ver.get('norm'), 6)} "
            f"| {note[:60]} |")
    md.append("")

    # raw vs hipSz 配对(同 family/size/b/g/ranks;raw=blocked-raw 或 dense-raw)
    by_key = defaultdict(dict)
    for rec in records:
        if rec.get("status") != "success":
            continue
        rr = rec.get("runner_record") or {}
        median = (rr.get("timing") or {}).get("wall_median_ms")
        if median is None:
            continue
        key = (rec.get("family"), rec.get("size"), rec.get("b"), rec.get("g"),
               rec.get("ranks"))
        mode = rec.get("mode")
        if mode in ("blocked-raw", "dense-raw"):
            by_key[key].setdefault("raw", (mode, median))
        elif mode == "blocked-hipszp":
            by_key[key].setdefault("hipszp", (mode, median, rec.get("epsilon")))
    pairs = [(k, v) for k, v in by_key.items() if "raw" in v and "hipszp" in v]
    if pairs:
        md += ["## raw / hipSZ 配对(仅双方均 success;fidelity 门槛未过的点"
               "不参与速度比)", "",
               "| family | size | b | g | ranks | raw 模式 | raw(ms) | "
               "hipsz(ms) | epsilon | speedup(raw/hipsz) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for key in sorted(pairs, key=lambda kv: (kv[0][0], kv[0][1] or 0)):
            (family, size, b, g, ranks), v = key
            raw_mode, raw_ms = v["raw"]
            _, hip_ms, eps = v["hipszp"]
            md.append(f"| {family} | {size}q | {b} | {g} | {ranks} "
                      f"| {raw_mode} | {fmt(raw_ms,5)} | {fmt(hip_ms,5)} "
                      f"| {fmt(eps,3)} | {fmt(raw_ms / hip_ms, 4)} |")
        md.append("")

    problems = [r for r in records if r.get("status") not in ("success",)]
    if problems:
        md += ["## 失败 / 未运行清单", "",
               "| job | 状态 | 原因 |", "|---|---|---|"]
        for rec in problems:
            md.append(f"| {rec.get('job_id')} | {rec.get('status')} "
                      f"| {(rec.get('failure_reason') or rec.get('reason') or '')[:100]} |")
        md.append("")

    md_path = results_dir / "summary.md"
    md_path.write_text("\n".join(md) + "\n")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
