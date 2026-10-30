#!/usr/bin/env python3
"""Audit and aggregate the three frozen 24-qubit control protocols.

No device work is performed. Invalid evidence is retained as a data_error row;
an independently measured H failure remains a measured accuracy_failed row.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import statistics
import struct
import sys

ABS_BOUND = .001 * 2**-12
H_MIN = .999
RSS = "square_sum_research_no_guarantee"
GAIN = "pfplraw_abs_aos_baseline_final_rescue_fp32"
CONFIG_IDS = frozenset(("current", "initial_h", "original_abs"))
_HASH_CACHE = {}


class _Check:
    def __init__(self):
        self.count = 0

    def require(self, condition, reason):
        self.count += 1
        if not condition:
            raise ValueError(reason)

    def close(self, actual, expected, reason, rel=5e-11, absolute=2e-14):
        self.require(_finite(actual) and _finite(expected) and
                     math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute), reason)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sha(path):
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if key not in _HASH_CACHE:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        _HASH_CACHE[key] = digest.hexdigest()
    return _HASH_CACHE[key]


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _config(config, actual, plan, check):
    ident = config["id"]
    check.require(ident in CONFIG_IDS, "unknown control protocol")
    codec = "hipsz" if ident == "original_abs" else "pfpl_raw"
    control = "abs" if ident == "original_abs" else "fidelity"
    check.require(config.get("codec") == codec and config.get("error_control") == control and
                  config.get("layout") == "interleaved", "protocol codec/control/layout mislabeled")
    expected = dict(mode="blocked", codec=codec, error_control=control,
        requested_block_qubits=0, requested_group_qubits=0,
        block_qubits=plan["block_qubits"], group_qubits=plan["group_qubits"],
        aggregate_blocks=8, aggregate_bytes=4 << 20, device_memory_budget_mb=0,
        host_memory_budget_mb=0, window_host_budget_mb=0, warmup=1, repeats=3,
        queries=0, verify_mode="ref-h", h_min=H_MIN, fidelity_min=None, norm_tol=None)
    if ident == "original_abs":
        expected.update(hipsz_layout="interleaved", abs_error_bound=ABS_BOUND,
            research_fidelity_terminal_norm_gain="off", research_fidelity_dynamic_lambda="off",
            fidelity_accumulation="triangle")
    elif ident == "initial_h":
        expected.update(fidelity_target=H_MIN, fidelity_layout="interleaved",
            fidelity_proposal="rms", fidelity_predictor="baseline", fidelity_search="baseline",
            fidelity_accumulation="triangle", research_fidelity_dynamic_lambda="off",
            research_fidelity_terminal_norm_gain="off",
            research_fidelity_parameter_search="fixed_growth_cap")
    else:
        expected.update(fidelity_target=H_MIN, fidelity_layout="interleaved",
            fidelity_proposal="abs", fidelity_predictor="calibrated", fidelity_search="baseline",
            fidelity_abs_error_bound=ABS_BOUND, fidelity_accumulation=RSS,
            research_fidelity_dynamic_lambda="terminal_budget_feedback_v3",
            research_fidelity_terminal_norm_gain=GAIN,
            research_fidelity_parameter_search="budget_local_bracket",
            research_fidelity_interpolation="log_abs", research_fidelity_first_growth_cap=0)
    for name, value in expected.items():
        check.require(name in actual and actual[name] == value,
                      f"configuration mismatch: {name}, expected {value!r}")


def _source(record, job, plan, reference, check):
    source = record["source"]
    check.require(job["qubits"] == plan["num_qubits"] == record["circuit"]["num_qubits"] == 24,
                  "expected a 24-qubit circuit")
    check.require(job["family"] != "BV" and not job.get("is_alias", False), "excluded circuit")
    check.require(record["circuit"]["num_ops"] == plan["num_ops"] == job["gates"],
                  "parsed gate count differs from native plan")
    check.require(record["circuit"].get("global_phase", 0) == job.get("global_phase", 0) == 0,
                  "unexpected global phase")
    check.require(record["session"]["ranks"] == 1, "unexpected multi-rank execution")
    qasm = job.get("absolute_qasm", job.get("qasm", source["qasm_path"]))
    check.require(_sha(qasm) == source["qasm_sha256"] == job["qasm_sha256"], "QASM hash mismatch")
    sidecar = Path(source["meta_path"])
    sidecar_hash = job.get("sidecar_sha256")
    check.require(isinstance(sidecar_hash, str) and len(sidecar_hash) == 64 and
                  _sha(sidecar) == sidecar_hash, "sidecar hash missing or mismatched")
    sidecar_fields = dict(line.split(": ", 1) for line in sidecar.read_text().splitlines() if ": " in line)
    check.require(sidecar_fields.get("qasm_sha256") == job["qasm_sha256"] and
                  sidecar_fields.get("case") == job["case"] and
                  source["meta"].get("qasm_sha256") == job["qasm_sha256"] and
                  source["meta"].get("case") == job["case"], "sidecar does not identify selected input")
    ref_path = Path(reference.get("path", source["reference_path"]))
    identity = reference["identity"]
    check.require(source["reference_format"] == "binary-fp64" and
                  identity["format"] == "binary-fp64-le-interleaved" and
                  identity["amplitudes"] == 1 << 24 and
                  identity["qasm_sha256"] == job["qasm_sha256"], "FP64 reference identity mismatch")
    check.require(ref_path.resolve() == Path(source["reference_path"]).resolve() and
                  ref_path.stat().st_size == 16 * (1 << 24), "reference path/extent mismatch")
    check.require(_sha(ref_path) == reference["sha256"] == source["reference_sha256"],
                  "complete FP64 reference SHA mismatch")


def _storage(store, config, plan, check):
    blocks = 1 << (24 - plan["block_qubits"])
    for key in ("block_count", "raw_blocks", "zero_blocks", "planar_blocks", "interleaved_blocks",
                "native_planes", "raw_planes", "zero_planes", "payload_bytes",
                "serialized_state_bytes", "state_metadata_bytes"):
        check.require(type(store[key]) is int and store[key] >= 0, "invalid storage count: " + key)
    check.require(store["raw_state_bytes"] == 8 * (1 << 24) and store["block_count"] == blocks,
                  "FP32 state extent/native block count mismatch")
    check.require(store["raw_blocks"] + store["zero_blocks"] + store["planar_blocks"] +
                  store["interleaved_blocks"] == blocks, "block types do not cover the state")
    check.require(store["native_planes"] + store["raw_planes"] + store["zero_planes"] ==
                  2 * store["planar_blocks"], "planar stream counts mismatch")
    # All three protocols are explicitly AoS, including native hipSZ ABS. An
    # all-Raw result is legal; a planar PFPL packet cannot be relabeled AoS.
    check.require(store["planar_blocks"] == 0, "planar payload mislabeled as interleaved AoS")
    gain = store["reconstruction_gain"]
    check.require(_finite(gain) and gain > 0 and gain == _f32(gain), "invalid retained float gain")
    metadata = 0 if gain == 1 else 4
    check.require(store["state_metadata_bytes"] == metadata, "global gain metadata must be counted once")
    check.require(config["id"] == "current" or gain == 1, "baseline unexpectedly changed state norm")
    params = 10 if config["codec"] == "hipsz" else 8
    expected = store["payload_bytes"] + 21 * blocks + params * store["interleaved_blocks"] + \
               26 * store["planar_blocks"] + metadata
    check.require(store["serialized_state_bytes"] == expected > 0,
                  "complete packet accounting differs from codec metadata widths")


def _trials(trials, config, plan, store, work, check):
    ident, stages = config["id"], plan["stages"]
    check.require(isinstance(trials, list), "per-repeat compression trial records missing")
    if ident == "original_abs":
        check.require(not trials and work["rejected_trials"] == 0 and store["reconstruction_gain"] == 1,
                      "native ABS unexpectedly used a cumulative controller")
        return dict(control="fixed_abs", stages=stages, controlled_stages=0, rejected=0, gains=[])
    used_angle = used_log = 0.0
    stage = attempt = rejected = exact_count = 0
    gains, final = [], None
    for index, trial in enumerate(trials):
        prefix = f"trial {index}: "
        check.require(trial["stage"] == stage and trial["attempt"] == attempt and stage < stages,
                      prefix + "stage/attempt chronology mismatch")
        check.require(trial["accepted"] is trial["feasible"] and trial["search_probe"] == 0,
                      prefix + "unexpected final-search selection")
        check.require(trial["raw_bytes"] == store["raw_state_bytes"], prefix + "FP32 extent mismatch")
        active, gain = trial["terminal_norm_gain_active"], trial["reconstruction_gain"]
        check.require(_finite(gain) and gain > 0 and gain == _f32(gain) and
                      trial["state_metadata_bytes"] == (0 if gain == 1 else 4), prefix + "gain metadata")
        check.require(ident == "current" or not active, prefix + "gain in original H controller")
        check.require(active or gain == 1, prefix + "inactive trial retained a nonidentity gain")
        angle, center = trial["angle"], trial["log_norm"]
        valid_quality = all(_finite(trial[k]) for k in ("angle", "log_norm", "relative_l2"))
        check.require(valid_quality or not trial["accepted"], prefix + "accepted invalid quality")
        delta = .99 * (1 - H_MIN) * (stage + 1) / stages
        lower_log = upper_log = center
        if active:
            check.require(stage == stages - 1 and trial["accepted"] and not trial["exact"],
                          prefix + "gain must rescue an accepted terminal lossy candidate")
            raw_a, raw_l = trial["unscaled_angle"], trial["unscaled_log_norm"]
            check.require(_finite(raw_a) and 0 <= raw_a < math.pi / 2 and _finite(raw_l),
                          prefix + "missing unscaled measured quality")
            raw_angle = math.hypot(used_angle, raw_a)
            raw_low = used_log + raw_l + 2 * math.log(math.cos(raw_angle))
            raw_high = used_log + raw_l
            check.require(raw_low < math.log1p(-delta) + 2e-14 or raw_high > math.log1p(delta) - 2e-14,
                          prefix + "gain changed an already feasible raw candidate")
            check.close(gain, math.exp(-raw_l / 2), prefix + "gain does not restore measured local norm",
                        rel=2**-23, absolute=0)
            check.close(center, raw_l + 2 * math.log(gain), prefix + "rounded-gain L center mismatch")
            margin = trial["norm_gain_alpha_roundoff"]
            check.require(_finite(margin) and 0 <= margin < math.pi / 6, prefix + "invalid angle allowance")
            check.close(angle, min(math.pi / 2, raw_a + margin), prefix + "corrected angle mismatch")
            lower_log, upper_log = trial["norm_gain_log_norm_lower"], trial["norm_gain_log_norm_upper"]
            check.require(lower_log <= center <= upper_log, prefix + "norm interval missing center")
            if gain == 1:
                check.require(margin == 0 and lower_log == upper_log == raw_l, prefix + "identity multiply")
            else:
                rho = math.sin(margin)
                check.require(2**-24 <= rho < .5, prefix + "missing FP32 multiplication allowance")
                pad = 16 * sys.float_info.epsilon * (1 + abs(raw_l) + 2 * abs(math.log(gain)))
                check.close(lower_log, center + 2 * math.log1p(-rho) - pad, prefix + "lower norm endpoint")
                check.close(upper_log, center + 2 * math.log1p(rho) + pad, prefix + "upper norm endpoint")
            check.require(trial["norm_gain_relative_l2_upper"] >= trial["relative_l2"] >= 0,
                          prefix + "nominal L2 exceeds actual-output allowance")
            gains.append(dict(stage=stage, attempt=attempt, gain=gain, raw_log_norm=raw_l,
                analytic_log_norm=center, log_norm_lower=lower_log, log_norm_upper=upper_log))
        if ident == "current":
            expected_lower_slack = used_log + 2 * math.log(math.cos(used_angle)) - math.log1p(-delta)
            check.close(trial["dynamic_lower_slack"], expected_lower_slack, prefix + "pretrial lower slack")
            check.close(trial["dynamic_upper_slack"], math.log1p(delta) - used_log,
                        prefix + "pretrial upper slack")
            raw_l2 = trial["unscaled_relative_l2"] if active else trial["relative_l2"]
            if _finite(raw_l2):
                check.close(trial["dynamic_observed_energy"], raw_l2**2,
                            prefix + "dynamic observation is not raw measured error")
        if trial["exact"]:
            check.require(trial["relative_l2"] == angle == center == 0, prefix + "inexact exact fallback")
        if valid_quality:
            check.require(0 <= angle <= math.pi / 2 and trial["relative_l2"] >= 0,
                          prefix + "negative/out-of-range quality")
            next_angle = math.hypot(used_angle, angle) if ident == "current" else used_angle + angle
            next_lower = used_log + lower_log + 2 * math.log(math.cos(next_angle)) \
                         if next_angle < math.pi / 2 else -math.inf
            next_upper = used_log + upper_log
            within = next_angle < math.pi / 2 and next_lower >= math.log1p(-delta) - 2e-14 and \
                     next_upper <= math.log1p(delta) + 2e-14
        else:
            within = False
        if trial["accepted"]:
            check.require(within, prefix + "accepted outside cumulative model interval")
            check.close(trial["certificate_lower"], math.exp(next_lower), prefix + "accepted lower ledger")
            check.close(trial["certificate_upper"], math.exp(next_upper), prefix + "accepted upper ledger")
            used_angle, used_log = next_angle, used_log + center
            final = trial
            stage += 1
            attempt = 0
            exact_count += bool(trial["exact"])
        else:
            check.require(not trial["exact"] and not active, prefix + "rejected exact/rescued trial")
            if valid_quality:
                check.require(next_angle >= math.pi / 2 or next_lower < math.log1p(-delta) + 2e-14 or
                              next_upper > math.log1p(delta) - 2e-14, prefix + "feasible candidate rejected")
            check.close(trial["certificate_lower"], math.exp(used_log) * math.cos(used_angle)**2,
                        prefix + "rejection debited committed angle/norm")
            check.close(trial["certificate_upper"], math.exp(used_log), prefix + "rejection debited norm")
            rejected += 1
            attempt += 1
    check.require(stage == stages and (stages == 0 or final is not None), "native controlled stages missing")
    check.require(work["rejected_trials"] == rejected and work["accepted_exact_trials"] == exact_count,
                  "rejected/exact trial counters differ from saved attempts")
    if final is not None:
        check.require(final["stored_bytes"] == store["serialized_state_bytes"] and
                      final["state_metadata_bytes"] == store["state_metadata_bytes"] and
                      final["reconstruction_gain"] == store["reconstruction_gain"],
                      "returned state differs from committed terminal candidate")
    return dict(control="rss" if ident == "current" else "triangle", stages=stages,
        controlled_stages=stage, rejected=rejected, accepted_exact=exact_count,
        cumulative_angle=used_angle, cumulative_log_norm_center=used_log, gains=gains)


def validate_record(record, job, plan, config, reference_meta, return_code):
    """Return one point row; preserve accuracy failures and classify bad data."""
    row = dict(case=job["case"], family=job["family"], domain=job.get("domain", "unspecified"),
        parameter_status=job.get("parameter_status", "unspecified"), config_id=config["id"],
        codec=config.get("codec"), error_control=config.get("error_control"), layout=config.get("layout"),
        qasm_sha256=job["qasm_sha256"], return_code=return_code, status="data_error", samples=[])
    if return_code not in (0, 3):
        row.update(status="timeout" if return_code == 124 else "runtime_error",
                   failure_reason=f"runner exited {return_code}; no usable successful sample claimed")
        return row
    check = _Check()
    try:
        check.require(isinstance(record, dict), "structured runner record missing")
        check.require(type(plan["stages"]) is int and plan["stages"] >= 0, "invalid native stage count")
        _config(config, record["config"], plan, check)
        _source(record, job, plan, reference_meta, check)
        reps = record["timing"]["reps"]
        check.require(len(reps) == 3 and [r["rep"] for r in reps] == [0, 1, 2], "three formal repeats required")
        samples, traces = [], []
        for rep in reps:
            store, ver, work = rep["storage"], rep["verification"], rep["codec_work"]
            _storage(store, config, plan, check)
            check.require(work["encode_rounds"] == plan["stages"] + 1,
                          "execution did not preserve native stage count plus initialization")
            check.require(work["search_probes"] == 0 and work["split_join_ms"] == 0,
                          "unexpected final search or planar conversion")
            check.require(ver["mode"] == "ref-h" and ver["ran"] and ver["evaluated"] and
                          ver["criterion"] == "H only; no normalized fidelity or norm threshold" and
                          _finite(ver["H"]) and ver["H"] <= 1, "full independent raw-H verification missing")
            passed = ver["H"] >= H_MIN
            check.require(ver["passed"] is passed, "declared H pass does not match actual measurement")
            # Some runner versions retain the overlap too; if present, check
            # the unchanged raw-H equation directly. H-only records need not.
            if ver.get("overlap_abs") is not None:
                check.close(ver["H"], 1 - abs(ver["overlap_abs"]**2 - 1), "raw-H equation changed")
            check.require(_finite(rep["wall_ms"]) and rep["wall_ms"] > 0 and
                          _finite(ver["wall_ms"]) and ver["wall_ms"] >= 0, "invalid timing")
            trial_metadata = _trials(rep["compression_trials"], config, plan, store, work, check)
            traces.append(dict(rep=rep["rep"], **trial_metadata))
            raw, stored = store["raw_state_bytes"], store["serialized_state_bytes"]
            samples.append(dict(rep=rep["rep"], wall_ms=rep["wall_ms"],
                verification_wall_ms=ver["wall_ms"], H=ver["H"], quality_eligible=passed,
                raw_state_bytes=raw, stored_bytes=stored, payload_bytes=store["payload_bytes"],
                storage_fraction=stored / raw, compression_ratio=raw / stored,
                state_metadata_bytes=store["state_metadata_bytes"],
                reconstruction_gain=store["reconstruction_gain"], codec_work=work))
        check.require(record["stats"]["compression_trials"] == reps[-1]["compression_trials"],
                      "last-repeat stats differ from per-repeat trace")
        passed = all(s["quality_eligible"] for s in samples)
        status = "success" if passed else "accuracy_failed"
        check.require(return_code == (0 if passed else 3) and record["run"]["status"] == status,
                      "process/run status hides or invents an H failure")
        walls = sorted(s["wall_ms"] for s in samples)
        fraction = statistics.mean(s["storage_fraction"] for s in samples)
        row.update(status=status, samples=samples, quality_eligible=passed,
            storage_fraction_mean=fraction, compression_ratio=1 / fraction,
            stored_bytes_mean=statistics.mean(s["stored_bytes"] for s in samples),
            wall_median_ms=statistics.median(walls), wall_iqr_ms=(walls[-1] - walls[0]) / 2,
            verification_median_ms=statistics.median(s["verification_wall_ms"] for s in samples),
            H_min=min(s["H"] for s in samples), H_max=max(s["H"] for s in samples),
            quality_passes=sum(s["quality_eligible"] for s in samples), repeats=3,
            trial_metadata=dict(checks=check.count, per_repeat=traces,
                scope="every formal repetition including rejected trials",
                H_scope="preserved independent full-FP64-reference raw H; no normalization",
                guarantee="empirical RSS only" if config["id"] == "current" else "native controller semantics"))
    except (ValueError, KeyError, TypeError, OSError, OverflowError, ZeroDivisionError) as exc:
        row.update(status="data_error", failure_reason=f"{type(exc).__name__}: {exc}",
                   audit_checks=check.count, quality_eligible=False)
    return row


def _weights(cases, jobs):
    # Same hierarchy as corpus_bench: subfamilies, structural strata, instances.
    # Gate counts never enter the weights, including the long published VQE.
    tree = defaultdict(lambda: defaultdict(list))
    for case in cases:
        job = jobs[case]
        tree[job["subfamily"]][job["structural_stratum"]].append(case)
    weights = {}
    for strata in tree.values():
        for instances in strata.values():
            for case in instances:
                weights[case] = 1 / (len(tree) * len(strata) * len(instances))
    return weights


def _aggregate(cases, config, lookup, jobs):
    if not cases:
        return None
    weights = _weights(cases, jobs)
    fraction = sum(weights[c] * lookup[c, config]["storage_fraction_mean"] for c in cases)
    return dict(circuits=len(cases), cases=sorted(cases), storage_fraction=fraction,
        compression_ratio=1 / fraction,
        weighted_circuit_median_ms=sum(weights[c] * lookup[c, config]["wall_median_ms"] for c in cases),
        weighted_verification_median_ms=sum(weights[c] * lookup[c, config]["verification_median_ms"] for c in cases),
        minimum_H=min(lookup[c, config]["H_min"] for c in cases),
        H_failed_circuits=sum(lookup[c, config]["status"] == "accuracy_failed" for c in cases))


def summarize(rows, jobs, configs):
    """Separate all measured outcomes from the three-arm common H-pass set."""
    by_job = {j["case"]: j for j in jobs}
    ids = [c["id"] for c in configs]
    if len(by_job) != len(jobs) or len(ids) != 3 or set(ids) != CONFIG_IDS:
        raise ValueError("duplicate jobs or incomplete three-protocol definition")
    lookup = {}
    for row in rows:
        key = (row["case"], row["config_id"])
        if key in lookup or key[0] not in by_job or key[1] not in ids:
            raise ValueError("duplicate or out-of-manifest result: " + str(key))
        if row["qasm_sha256"] != by_job[key[0]]["qasm_sha256"]:
            raise ValueError("summary input identity differs from frozen corpus")
        lookup[key] = row
    strata = defaultdict(list)
    for job in jobs:
        strata[job["family"], job.get("parameter_status", "unspecified"),
               job.get("domain", "unspecified")].append(job["case"])
    groups = []
    for (family, parameter_status, domain), cases in sorted(strata.items()):
        cases = sorted(cases)
        measured = lambda c, k: (c, k) in lookup and \
            lookup[c, k]["status"] in ("success", "accuracy_failed") and bool(lookup[c, k].get("samples"))
        complete = [c for c in cases if all(measured(c, k) for k in ids)]
        common = [c for c in complete if all(lookup[c, k]["status"] == "success" and
                   lookup[c, k].get("quality_eligible") for k in ids)]
        group = dict(family=family, parameter_status=parameter_status, domain=domain,
            expected_circuits=len(cases), fully_measured_circuits=len(complete),
            common_H_pass_circuits=len(common), common_H_pass_cases=common,
            missing_or_incomplete_cases=sorted(set(cases) - set(complete)),
            measured_but_not_common_H_pass=sorted(set(complete) - set(common)), configurations=[])
        for ident in ids:
            available = [c for c in cases if measured(c, ident)]
            recorded = [lookup[c, ident] for c in cases if (c, ident) in lookup]
            group["configurations"].append(dict(config_id=ident, expected=len(cases),
                recorded=len(recorded), measured=len(available),
                statuses=dict(Counter(r["status"] for r in recorded)),
                H_failed_circuits=sum(r["status"] == "accuracy_failed" for r in recorded),
                all_measured=_aggregate(available, ident, lookup, by_job),
                common_H_pass=_aggregate(common, ident, lookup, by_job)))
        groups.append(group)
    failed = [dict(case=r["case"], config_id=r["config_id"], status=r["status"],
                   H_min=r.get("H_min"), reason=r.get("failure_reason", ""))
              for r in rows if r["status"] != "success"]
    return dict(schema="compqsim.full24-controls-summary/1", expected_points=len(jobs) * 3,
        recorded_points=len(rows), formal_samples=sum(len(r.get("samples", [])) for r in rows),
        complete_matrix=len(rows) == len(jobs) * 3,
        measured_points=sum(r["status"] in ("success", "accuracy_failed") and
                            bool(r.get("samples")) for r in rows),
        all_points_measured=len(rows) == len(jobs) * 3 and all(
            r["status"] in ("success", "accuracy_failed") and bool(r.get("samples")) for r in rows),
        statuses=dict(Counter(r["status"] for r in rows)), groups=groups, failed_points=failed,
        compression_definition="inverse hierarchical weighted mean of final serialized/raw FP32 byte fraction",
        timing_definition="hierarchical weighted mean of each circuit three-repeat median simulate time",
        verification_definition="separate full-reference verification time, including actual gain on reads",
        fidelity_definition="H=1-abs(abs(overlap)^2-1), no normalization; minimum over all included repetitions",
        grouping="family, parameter_status, domain; published VQE remains separate; no gate-count weighting")
