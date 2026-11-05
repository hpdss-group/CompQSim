#!/usr/bin/env python3
"""Summarize current four-profile sweep JSONL as CSV and Markdown.

Every result is retained, including failed H and CR<1. Missing measurements stay
blank. H is the only acceptance quantity; normalized F and norm are descriptive.
Historical codec/control matrices require their archived summarizer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

PROFILES = ("triangle-aos", "triangle-soa", "rss-aos", "rss-soa")
CSV_COLUMNS = [
    "job_id", "family", "size", "fidelity_profile", "abs_budget", "fidelity_target",
    "ranks", "b", "g", "verify", "repeats", "status", "failure_reason", "duration_s",
    "wall_median_ms", "wall_iqr_ms", "wall_min_ms", "wall_max_ms",
    "host_submit_ms_last", "device_ms_last", "init_wall_ms_last", "execute_wall_ms_last",
    "compression_ratio", "raw_state_bytes", "serialized_state_bytes", "payload_bytes",
    "payload_ratio", "materialization_amplification", "raw_fallback_ratio",
    "persistent_payload_bytes", "persistent_reserved_bytes", "pool_idle_retained_bytes",
    "device_resident_bytes", "host_peak_transient_bytes", "blocks_materialized", "blocks_encoded",
    "encode_calls_lossy", "encode_calls_raw", "raw_fallbacks", "codec_prepare_ms",
    "codec_compress_ms", "codec_validation_ms", "codec_decode_ms",
    "performance_collected", "encode_rounds", "H", "normalized_F", "norm",
    "l2_phase_aligned", "norm_dev", "qasm_sha256", "runner_status", "mpirun_cmd",
]


def fmt(value, digits=6):
    if value is None:
        return ""
    return f"{value:.{digits}g}" if isinstance(value, float) else str(value)


def summarize_row(record):
    runner = record.get("runner_record") or {}
    config = runner.get("config") or {}
    profile = record.get("fidelity_profile", config.get("fidelity_profile"))
    if profile not in PROFILES and record.get("status") == "success":
        raise ValueError("retired sweep profile/schema requires its archived summarizer")
    if profile is not None and profile not in PROFILES:
        raise ValueError("unknown four-profile result")
    timing = runner.get("timing") or {}
    last = (timing.get("reps") or [{}])[-1]
    stats = runner.get("stats") or {}
    quality = last.get("verification") or runner.get("verification") or {}
    storage = last.get("storage") or {}
    metrics = runner.get("metrics") or {}
    raw, stored = storage.get("raw_state_bytes"), storage.get("serialized_state_bytes")
    norm = quality.get("norm")
    row = {key: record.get(key) for key in
           ("job_id", "family", "size", "ranks", "b", "g", "verify", "repeats",
            "status", "failure_reason", "duration_s", "mpirun_cmd")}
    row.update(
        fidelity_profile=profile,
        abs_budget=record.get("abs_budget", config.get("abs_budget")),
        fidelity_target=config.get("fidelity_target"),
        compression_ratio=raw / stored if isinstance(raw, (int, float)) and
            isinstance(stored, (int, float)) and stored > 0 else None,
        raw_state_bytes=raw, serialized_state_bytes=stored, payload_bytes=storage.get("payload_bytes"),
        H=quality.get("H"), normalized_F=quality.get("fidelity"), norm=norm,
        l2_phase_aligned=quality.get("l2_phase_aligned"),
        norm_dev=abs(norm - 1.0) if isinstance(norm, (int, float)) else None,
        qasm_sha256=(runner.get("source") or {}).get("qasm_sha256"),
        runner_status=(runner.get("run") or {}).get("status"))
    for key in ("wall_median_ms", "wall_iqr_ms", "wall_min_ms", "wall_max_ms"):
        row[key] = timing.get(key)
    for key in ("host_submit_ms", "device_ms", "init_wall_ms", "execute_wall_ms"):
        row[key + "_last"] = last.get(key)
    for key in ("payload_ratio", "materialization_amplification", "raw_fallback_ratio"):
        row[key] = metrics.get(key)
    for key in ("persistent_payload_bytes", "persistent_reserved_bytes", "pool_idle_retained_bytes",
                "device_resident_bytes", "host_peak_transient_bytes", "blocks_materialized",
                "blocks_encoded", "encode_calls_lossy", "encode_calls_raw", "raw_fallbacks",
                "codec_prepare_ms", "codec_compress_ms", "codec_validation_ms", "codec_decode_ms",
                "performance_collected", "encode_rounds"):
        row[key] = stats.get(key)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True)
    parser.add_argument("--jsonl", help="defaults to <results>/results.jsonl")
    args = parser.parse_args()
    results = Path(args.results)
    source = Path(args.jsonl) if args.jsonl else results / "results.jsonl"
    records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    rows = [summarize_row(record) for record in records]
    csv_path = results / "summary.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: fmt(row.get(column)) for column in CSV_COLUMNS})

    lines = ["# Four-profile circuit benchmark", "", f"Source: {source}", "",
             "CR uses FP32 raw bytes / the complete serialized final state, including metadata.",
             "H is unnormalized and is the only acceptance quantity. F and norm are descriptive.",
             "Failed H and CR<1 rows remain visible; missing measurements stay blank.", "",
             "| Status | Count |", "|---|---:|"]
    for status, count in sorted(Counter(row.get("status") or "?" for row in rows).items()):
        lines.append(f"| {status} | {count} |")
    lines += ["", "| Family | Profile | b | g | Ranks | Qubits | Status | Median ms | CR | H | F |",
              "|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for row in rows:
        values = [row.get(key) for key in ("family", "fidelity_profile", "b", "g", "ranks", "size",
                                           "status", "wall_median_ms", "compression_ratio", "H", "normalized_F")]
        lines.append("| " + " | ".join(fmt(value) for value in values) + " |")
    problems = [row for row in rows if row.get("status") != "success"]
    if problems:
        lines += ["", "| Job | Status | Reason |", "|---|---|---|"]
        for row in problems:
            lines.append(f"| {row.get('job_id') or ''} | {row.get('status') or ''} | "
                         f"{(row.get('failure_reason') or '')[:100]} |")
    md_path = results / "summary.md"
    md_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
