#!/usr/bin/env python3
"""Read-only audit of terminal FP32 reconstruction-gain rescue records.

Checks every formal repetition, including rejected trials and H failures. The
reported H is the preserved independent-reference measurement, not recomputed
here. RSS acceptance remains an empirical model, not a fidelity guarantee.
"""
from __future__ import annotations

import math
import statistics
import struct
import sys


RSS_LABEL = "square_sum_research_no_guarantee"
GAIN_LABEL = "pfplraw_abs_aos_baseline_final_rescue_fp32"
KNOWN_RESCUE_CASE = "qft_approx_forward_max_distance_6_ghz_n24"
ABS_INITIAL = .001 * 2**-12
TIMING_FIELDS = frozenset(("wall_ms", "compression_ms", "validation_ms"))


class _Audit:
    def __init__(self, context):
        self.context = context
        self.checks = 0

    def require(self, condition, message):
        self.checks += 1
        if not condition:
            raise ValueError(f"{self.context}: {message}")

    def close(self, actual, expected, message, *, rel=5e-11, absolute=2e-14):
        self.require(isinstance(actual, (int, float)) and math.isfinite(actual) and
                     math.isfinite(expected) and
                     math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute),
                     f"{message}: {actual!r} != {expected!r}")


def _float32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _trials(rep, audit):
    trials = rep.get("compression_trials")
    audit.require(isinstance(trials, list) and bool(trials),
                  "every formal repetition must retain its own compression_trials")
    return trials


def _audit_trials(trials, stages, candidate, raw_bytes, target, audit):
    used_angle = used_log = 0.0
    stage = attempt = 0
    accepted, rejected = [], []
    for index, trial in enumerate(trials):
        prefix = f"trial {index}"
        audit.require(trial["stage"] == stage and trial["attempt"] == attempt,
                      prefix + " stage/attempt chronology changed")
        audit.require(trial["search_probe"] == 0 and
                      trial["accepted"] is trial["feasible"],
                      prefix + " unexpected search or unselected feasible probe")
        audit.require(trial["raw_bytes"] == raw_bytes, prefix + " FP32 input bytes")
        audit.require(trial["stored_bytes"] > 0, prefix + " empty packet")
        active = trial["terminal_norm_gain_active"]
        gain = trial["reconstruction_gain"]
        metadata = trial["state_metadata_bytes"]
        audit.require(isinstance(active, bool) and math.isfinite(gain) and gain > 0,
                      prefix + " invalid gain descriptor")
        audit.require(gain == _float32(gain), prefix + " gain is not a retained FP32 value")
        audit.require(metadata == (0 if gain == 1 else 4),
                      prefix + " gain descriptor must cost four bytes once")
        angle, center = trial["angle"], trial["log_norm"]
        audit.require(math.isfinite(angle) and 0 <= angle <= math.pi / 2 and
                      math.isfinite(center), prefix + " invalid control quality")
        lower_log = upper_log = center
        if active:
            audit.require(candidate and stage == stages - 1 and not trial["exact"],
                          prefix + " compensation outside the terminal lossy stage")
            audit.require(trial["accepted"], prefix + " rescue changed an unaccepted candidate")
            raw_angle, raw_log = trial["unscaled_angle"], trial["unscaled_log_norm"]
            raw_l2 = trial["unscaled_relative_l2"]
            audit.require(all(math.isfinite(x) for x in (raw_angle, raw_log, raw_l2)) and
                          raw_angle >= 0 and raw_l2 >= 0, prefix + " missing measured raw quality")
            # The runtime uses sqrt(n/o); exp(-log(o/n)/2) differs only through
            # FP64 log rounding. Permit one FP32 rounding neighbourhood.
            ideal_gain = math.exp(-raw_log / 2)
            audit.close(gain, ideal_gain, prefix + " measured-norm gain", rel=2**-23,
                        absolute=0)
            expected_center = raw_log + 2 * math.log(gain)
            audit.close(center, expected_center, prefix + " rounded-gain norm center")
            margin = trial["norm_gain_alpha_roundoff"]
            lower_log = trial["norm_gain_log_norm_lower"]
            upper_log = trial["norm_gain_log_norm_upper"]
            audit.require(math.isfinite(margin) and 0 <= margin < math.pi / 6,
                          prefix + " invalid multiplication angular allowance")
            audit.close(angle, min(math.pi / 2, raw_angle + margin),
                        prefix + " measured angle plus analytic rounding allowance")
            audit.require(lower_log <= center <= upper_log,
                          prefix + " analytic norm interval does not enclose center")
            if gain == 1:
                audit.require(margin == 0 and lower_log == upper_log == raw_log,
                              prefix + " identity must skip multiplication")
            else:
                rho = math.sin(margin)
                audit.require(2**-24 <= rho < .5,
                              prefix + " missing FP32 roundoff or invalid relative radius")
                pad = 16 * sys.float_info.epsilon * (1 + abs(raw_log) + 2 * abs(math.log(gain)))
                audit.close(lower_log, expected_center + 2 * math.log1p(-rho) - pad,
                            prefix + " lower multiplication endpoint")
                audit.close(upper_log, expected_center + 2 * math.log1p(rho) + pad,
                            prefix + " upper multiplication endpoint")
            audit.require(trial["norm_gain_relative_l2_upper"] >= trial["relative_l2"] >= 0,
                          prefix + " actual L2 allowance below analytic nominal L2")
        else:
            audit.require(gain == 1 and metadata == 0,
                          prefix + " inactive trial changed represented state")
            raw_l2 = trial["relative_l2"]
            raw_log = center

        # Diagnostics continue observing the unscaled codec response. Corrected
        # quality is used for acceptance only; it is not a second measurement.
        audit.close(trial["dynamic_observed_energy"], raw_l2 * raw_l2,
                    prefix + " dynamic response must use raw measured L2")
        delta = .99 * (1 - target) * (stage + 1) / stages
        lower_slack = used_log + 2 * math.log(math.cos(used_angle)) - math.log1p(-delta)
        upper_slack = math.log1p(delta) - used_log
        audit.close(trial["dynamic_lower_slack"], lower_slack,
                    prefix + " pretrial lower ledger slack")
        audit.close(trial["dynamic_upper_slack"], upper_slack,
                    prefix + " pretrial upper ledger slack")
        next_angle = math.hypot(used_angle, angle)
        next_lower_log = used_log + lower_log + 2 * math.log(math.cos(next_angle))
        next_upper_log = used_log + upper_log
        if active:
            raw_cumulative_angle = math.hypot(used_angle, raw_angle)
            raw_lower_log = used_log + raw_log + 2 * math.log(math.cos(raw_cumulative_angle))
            raw_upper_log = used_log + raw_log
            audit.require(raw_lower_log < math.log1p(-delta) + 2e-14 or
                          raw_upper_log > math.log1p(delta) - 2e-14,
                          prefix + " compensation modified an already feasible raw candidate")
        # A tiny numerical comparison tolerance covers libm differences only.
        within = next_lower_log >= math.log1p(-delta) - 2e-14 and \
                 next_upper_log <= math.log1p(delta) + 2e-14
        if trial["accepted"]:
            audit.require(within, prefix + " accepted outside an interval endpoint")
            audit.close(trial["certificate_lower"], math.exp(next_lower_log),
                        prefix + " accepted lower cumulative interval")
            audit.close(trial["certificate_upper"], math.exp(next_upper_log),
                        prefix + " accepted upper cumulative interval")
            used_angle = next_angle
            used_log += center
            accepted.append(dict(stage=stage, attempt=attempt, gain=gain,
                norm_gain_active=active, stored_bytes=trial["stored_bytes"],
                state_metadata_bytes=metadata, cumulative_angle=used_angle,
                cumulative_log_norm_center=used_log,
                ledger_lower=trial["certificate_lower"], ledger_upper=trial["certificate_upper"]))
            stage += 1
            attempt = 0
        else:
            audit.require(not trial["exact"], prefix + " exact fallback cannot be rejected")
            audit.require(next_lower_log < math.log1p(-delta) + 2e-14 or
                          next_upper_log > math.log1p(delta) - 2e-14,
                          prefix + " rejected despite feasible endpoint interval")
            audit.close(trial["certificate_lower"],
                        math.exp(used_log) * math.cos(used_angle)**2,
                        prefix + " rejection debited angle/norm ledger")
            audit.close(trial["certificate_upper"], math.exp(used_log),
                        prefix + " rejection changed committed norm ledger")
            rejected.append(dict(stage=stage, attempt=attempt, gain=gain,
                raw_log_norm=raw_log, candidate_lower=math.exp(next_lower_log),
                candidate_upper=math.exp(next_upper_log), stored_bytes=trial["stored_bytes"]))
            attempt += 1
    audit.require(stage == stages and len(accepted) == stages,
                  "one committed candidate is required for every native stage")
    return accepted, rejected


def audit_record(record, label, case):
    """Validate one complete runner record and return an unfiltered summary.

    Malformed/inconsistent evidence raises ValueError. Measured H failures are
    retained in the returned accuracy_failed row and never cause a retry here.
    """
    audit = _Audit(f"{case['case']}/{label}")
    audit.require(label in ("baseline", "candidate"), "unknown arm label")
    candidate = label == "candidate"
    cfg, plan = record["config"], case["plan"]
    n, stages = case["qubits"], plan["stages"]
    audit.require(n == 24 and stages > 1 and case["family"] != "BV" and
                  "bv" not in case["case"].lower(), "unauthorized or single-stage scope")
    expected = dict(mode="blocked", codec="pfpl_raw", error_control="fidelity",
        fidelity_target=.999, fidelity_search="baseline", fidelity_proposal="abs",
        fidelity_layout="interleaved", fidelity_predictor="calibrated",
        fidelity_abs_error_bound=ABS_INITIAL, warmup=1, repeats=3, verify_mode="ref-h",
        h_min=.999, requested_block_qubits=0, requested_group_qubits=0,
        block_qubits=plan["block_qubits"], group_qubits=plan["group_qubits"],
        fidelity_accumulation=RSS_LABEL, research_fidelity_first_growth_cap=0,
        research_fidelity_parameter_search="budget_local_bracket",
        research_fidelity_interpolation="log_abs",
        research_fidelity_dynamic_lambda="terminal_budget_feedback_v3",
        research_fidelity_terminal_norm_gain=GAIN_LABEL if candidate else "off")
    for key, value in expected.items():
        audit.require(cfg.get(key) == value, "configuration mismatch: " + key)
    audit.require(record["source"]["qasm_sha256"] == case["qasm_sha256"] and
                  record["source"]["reference_sha256"] == case["reference_sha256"] and
                  record["source"]["reference_format"] == "binary-fp64",
                  "full FP64 reference/QASM identity mismatch")
    audit.require(record["circuit"]["num_qubits"] == n and
                  record["circuit"]["num_ops"] == plan["num_ops"], "native circuit changed")
    reps = record["timing"]["reps"]
    audit.require(len(reps) == 3 and [r["rep"] for r in reps] == [0, 1, 2],
                  "three complete formal repetitions required")
    raw_bytes, blocks = 8 * (1 << n), 1 << (n - plan["block_qubits"])
    samples, traces, failures = [], [], []
    for rep in reps:
        st, ver, work = rep["storage"], rep["verification"], rep["codec_work"]
        audit.require(st["raw_state_bytes"] == raw_bytes and st["block_count"] == blocks,
                      "FP32 AoS extent/native block count mismatch")
        audit.require(st["planar_blocks"] == 0 and st["raw_blocks"] + st["zero_blocks"] +
                      st["interleaved_blocks"] == blocks, "non-AoS block accounting")
        audit.require(st["state_metadata_bytes"] == (0 if st["reconstruction_gain"] == 1 else 4),
                      "final global metadata count")
        audit.require(st["serialized_state_bytes"] == st["payload_bytes"] + 21 * blocks +
                      8 * st["interleaved_blocks"] + st["state_metadata_bytes"],
                      "final packet bytes must include gain metadata exactly once")
        audit.require(ver["mode"] == "ref-h" and ver["ran"] and ver["evaluated"] and
                      ver["criterion"] == "H only; no normalized fidelity or norm threshold" and
                      math.isfinite(ver["H"]) and ver["H"] <= 1,
                      "actual raw H was not evaluated against the full reference")
        passed = ver["H"] >= cfg["h_min"]
        audit.require(ver["passed"] is passed, "saved H threshold outcome differs")
        if not passed:
            failures.append(dict(rep=rep["rep"], H=ver["H"]))
        audit.require(rep["wall_ms"] > 0 and math.isfinite(rep["wall_ms"]) and
                      ver["wall_ms"] >= 0 and math.isfinite(ver["wall_ms"]), "invalid timing")
        audit.require(work["split_join_ms"] == 0 and work["search_probes"] == 0,
                      "unexpected planar conversion or final-search path")
        trials = _trials(rep, audit)
        audit.require(not candidate or case["case"] != KNOWN_RESCUE_CASE or
                      any(t["terminal_norm_gain_active"] for t in trials),
                      "known GHZ rescue case did not exercise compensation in this repetition")
        accepted, rejected = _audit_trials(trials, stages, candidate, raw_bytes,
                                           cfg["fidelity_target"], audit)
        final = accepted[-1]
        audit.require(final["stored_bytes"] == st["serialized_state_bytes"] and
                      final["state_metadata_bytes"] == st["state_metadata_bytes"] and
                      final["gain"] == st["reconstruction_gain"],
                      "returned state differs from selected terminal transaction")
        audit.require(work["rejected_trials"] == len(rejected) and
                      work["accepted_exact_trials"] == sum(t["exact"] and t["accepted"] for t in trials),
                      "attempt counters omitted rejected/exact work")
        samples.append(dict(rep=rep["rep"], wall_ms=rep["wall_ms"],
            verification_wall_ms=ver["wall_ms"], H=ver["H"], H_pass=passed,
            stored_bytes=st["serialized_state_bytes"], compression_ratio=raw_bytes / st["serialized_state_bytes"],
            gain=st["reconstruction_gain"], state_metadata_bytes=st["state_metadata_bytes"],
            codec_work=work))
        traces.append(dict(rep=rep["rep"], accepted=accepted, rejected=rejected))
    audit.require(record["stats"]["compression_trials"] == reps[-1]["compression_trials"],
                  "last-repeat stats do not match its preserved trial trace")
    status = "accuracy_failed" if failures else "success"
    audit.require(record["run"]["status"] == status, "run status hides an H failure")
    times = [sample["wall_ms"] for sample in samples]
    quartiles = statistics.quantiles(times, n=4, method="inclusive")
    mean_bytes = statistics.mean(s["stored_bytes"] for s in samples)
    return dict(case=case["case"], family=case["family"], label=label, status=status,
        stages=stages, samples=samples, median_wall_ms=statistics.median(times),
        median_verification_ms=statistics.median(s["verification_wall_ms"] for s in samples),
        wall_iqr_ms=quartiles[2] - quartiles[0], H_min=min(s["H"] for s in samples),
        serialized_bytes_mean=mean_bytes, compression_ratio=raw_bytes / mean_bytes,
        accepted_trace_last_repeat=traces[-1]["accepted"],
        all_trials_last_repeat=reps[-1]["compression_trials"], traces_all_repeats=traces,
        audit=dict(status="PASS", checks=audit.checks, accuracy_failed_samples=failures,
            trial_scope="all formal repetitions, including every rejected attempt",
            H_scope="preserved independent full-FP64-reference raw H; not recomputed by this audit",
            guarantee="empirical RSS model; no probability or deterministic H guarantee"))


def audit_pair(old, new, case):
    """Check unchanged prefixes and full equality when no rescue was applied."""
    audit = _Audit(case["case"] + "/paired-prefix")
    old_reps, new_reps = old["timing"]["reps"], new["timing"]["reps"]
    audit.require(len(old_reps) == len(new_reps) == 3, "paired repeat count")
    terminal = case["plan"]["stages"] - 1
    compared_trials = compared_preterminal = compared_fields = unchanged_complete_repeats = 0
    for a, b in zip(old_reps, new_reps):
        audit.require(a["rep"] == b["rep"], "paired repeat index")
        old_trials, new_trials = _trials(a, audit), _trials(b, audit)
        unchanged_complete = not any(t["terminal_norm_gain_active"] for t in new_trials)
        limit = terminal + 1 if unchanged_complete else terminal
        lhs = [t for t in old_trials if t["stage"] < limit]
        rhs = [t for t in new_trials if t["stage"] < limit]
        audit.require(len(lhs) == len(rhs), "preterminal retry count changed")
        for x, y in zip(lhs, rhs):
            left = {k: v for k, v in x.items() if k not in TIMING_FIELDS}
            right = {k: v for k, v in y.items() if k not in TIMING_FIELDS}
            audit.require(left.keys() == right.keys(), "preterminal trace schema differs")
            for key in left:
                audit.require(left[key] == right[key],
                    f"rep {a['rep']} stage {x['stage']} attempt {x['attempt']} changed {key}")
                compared_fields += 1
            compared_trials += 1
            compared_preterminal += x["stage"] < terminal
        if unchanged_complete:
            audit.require(a["storage"] == b["storage"],
                          "inactive rescue changed the final storage representation")
            audit.require(a["verification"]["H"] == b["verification"]["H"] and
                          a["verification"]["passed"] == b["verification"]["passed"],
                          "inactive rescue changed independently measured H")
            unchanged_complete_repeats += 1
    return dict(status="PASS", checks=audit.checks, compared_trials=compared_trials,
        compared_preterminal_trials=compared_preterminal,
        exact_equal_fields=compared_fields, unchanged_complete_repeats=unchanged_complete_repeats,
        scope="all non-timing prefix fields; all trials, packet fields and H when rescue is inactive",
        limitation="per-stage packet payloads were not dumped; this is not bytewise payload equality")
