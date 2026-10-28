#!/usr/bin/env python3
"""Research-only real block scales constrained by the original component ABS.

The original decoded q must ALREADY satisfy strict ABS to x. We intersect
|c*q_i-x_i| <= epsilon for every real/imaginary component, then project a
real least-squares or norm-matching target onto that interval. FP32 coefficient
storage and FP32 output multiplication are actually performed. If their
rounding breaks ABS, the entire block falls back to unchanged q with c=1.
This preserves an ABS contract; it does not certify a global circuit H target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from direction1_scale import metrics, norm2, read_complex64

MODES = ("block_norm_abs", "block_ls_abs")


def component_error(x, q):
    d = np.asarray(q, np.complex128) - np.asarray(x, np.complex128)
    return max(float(np.max(np.abs(d.real), initial=0)),
               float(np.max(np.abs(d.imag), initial=0)))


def correct_blocks_abs(x, q, block, mode, epsilon):
    if mode not in MODES or not isinstance(block, int) or block <= 0:
        raise ValueError("valid constrained mode and positive integer block required")
    if not math.isfinite(epsilon) or epsilon < 0:
        raise ValueError("finite nonnegative ABS required")
    x, q = np.asarray(x), np.asarray(q)
    if x.dtype != np.complex64 or q.dtype != np.complex64:
        raise ValueError("the actual original and decoded FP32 complex arrays are required")
    if x.ndim != 1 or q.shape != x.shape or not len(x):
        raise ValueError("matching nonempty flat arrays required")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(q)):
        raise ValueError("finite arrays required")
    if component_error(x, q) > epsilon:
        raise ValueError("original decoded q fails strict ABS; c=1 is not a valid fallback")
    y = q.copy()
    details = []
    fallback_count = 0
    zero_count = 0
    for start in range(0, len(x), block):
        stop = min(start + block, len(x))
        xb, qb = x[start:stop], q[start:stop]
        # Scalar view preserves AoS re/im order; conversion occurs before any
        # subtraction/division, so input FP32 values are represented exactly.
        a = np.ascontiguousarray(xb).view(np.float32).astype(np.float64)
        b = np.ascontiguousarray(qb).view(np.float32).astype(np.float64)
        nz = b != 0
        low, high, target = -math.inf, math.inf, 1.
        reason = None
        if not np.any(nz):
            zero_count += 1
            # q_i=0 contributes only |x_i|<=epsilon, already checked above.
            reason = "zero_direction_unchanged"
        else:
            first, second = (a[nz] - epsilon) / b[nz], (a[nz] + epsilon) / b[nz]
            low = float(np.max(np.minimum(first, second)))
            high = float(np.min(np.maximum(first, second)))
            o = float(np.dot(b, b))
            target = (math.sqrt(float(np.dot(a, a)) / o) if mode == "block_norm_abs"
                      else float(np.dot(a, b)) / o)
        coefficient = np.float32(1.)
        if low <= high:
            projected = min(high, max(low, target))
            with np.errstate(over="ignore", invalid="ignore"):
                coefficient = np.float32(projected)
                candidate = qb * coefficient
            # The finite-precision result, not the interval calculation, is the
            # authority. c=1 exactly reproduces the verified baseline packet.
            if not np.all(np.isfinite(candidate)) or component_error(xb, candidate) > epsilon:
                coefficient = np.float32(1.)
                candidate = qb.copy()
                reason = "fp32_abs_fallback"
                fallback_count += 1
        else:
            candidate = qb.copy()
            reason = "rounded_interval_fallback"
            fallback_count += 1
        y[start:stop] = candidate
        details.append({"begin": start, "end": stop,
                        "lower": low if math.isfinite(low) else None,
                        "upper": high if math.isfinite(high) else None,
                        "target": target, "coefficient": float(coefficient),
                        "reason": reason})
    if component_error(x, y) > epsilon:
        raise AssertionError("constrained reconstruction failed strict ABS")
    return y, {"mode": mode, "block_size": block, "epsilon": epsilon,
               "scale_value_bytes_only": 4 * len(details),
               "exact_fallback_ranges": [], "exact_fallback_bytes": 0,
               "unchanged_packet_fallback_blocks": fallback_count,
               "zero_direction_blocks": zero_count,
               "changed_blocks": sum(d["coefficient"] != 1. for d in details),
               "blocks": details}


def self_checks():
    checks = []
    def check(name, condition, **details):
        checks.append({"name": name, "status": "PASS" if condition else "FAIL", **details})
        if not condition:
            raise AssertionError(name)
    # Known radial distortion of a normalized state: both targets can correct
    # it while keeping the original ABS. Also checks H without renormalization.
    x = np.array([.6, .8j], np.complex64)
    q = x * np.float32(.98)
    for mode in MODES:
        y, meta = correct_blocks_abs(x, q, 2, mode, .02)
        check(mode + "_improves_radial_error", metrics(x, y)["H"] > metrics(x, q)["H"]
              and component_error(x, y) <= .02 and meta["changed_blocks"] == 1,
              before=metrics(x, q), after=metrics(x, y))
    # Negative q reverses the interval endpoints. A tail tests nondivisible
    # blocks without padding or accidentally skipping the final amplitude.
    x = np.array([-.2+.1j, .3-.4j, -.1-.2j, .5j, .3], np.complex64)
    q = x * np.float32(.98)
    for mode in MODES:
        y, meta = correct_blocks_abs(x, q, 2, mode, .02)
        check(mode + "_negative_components_and_tail", component_error(x, y) < component_error(x, q)
              and len(meta["blocks"]) == 3 and meta["blocks"][-1]["end"] == 5)
    x = np.array([0, .01+.02j, -.03j], np.complex64)
    y, meta = correct_blocks_abs(x, np.zeros_like(x), 2, MODES[0], .04)
    check("zero_q_component_constraint", np.array_equal(y, np.zeros_like(x)) and meta["zero_direction_blocks"] == 2)
    x = np.array([1+2j, -3-.5j], np.complex64)
    y, meta = correct_blocks_abs(x, x.copy(), 1, MODES[1], 0.)
    check("zero_ABS_keeps_exact_packet", np.array_equal(x, y) and meta["changed_blocks"] == 0)
    try:
        correct_blocks_abs(x, x * 2, 1, MODES[0], .001)
    except ValueError:
        check("reject_invalid_original_ABS", True)
    else:
        check("reject_invalid_original_ABS", False)
    # Construct a roundoff boundary deterministically and retain the full
    # witness. The source values are not adjusted to make a failed check pass.
    rng = np.random.default_rng(82371)
    witness = None
    for attempt in range(1000):
        q = (rng.uniform(-1., 1., 16) + 1j * rng.uniform(-1., 1., 16)).astype(np.complex64)
        x = (q + rng.uniform(-.099, .099, 16) + 1j * rng.uniform(-.099, .099, 16)).astype(np.complex64)
        y, meta = correct_blocks_abs(x, q, 16, MODES[0], .1)
        if meta["unchanged_packet_fallback_blocks"]:
            witness = {"attempt": attempt, "x_aos": x.view(np.float32).tolist(),
                       "q_aos": q.view(np.float32).tolist(), "details": meta}
            check("FP32_boundary_falls_back_to_original_packet", np.array_equal(y, q), witness=witness)
            break
    check("roundoff_boundary_was_exercised", witness is not None)
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--decoded", type=Path)
    p.add_argument("--epsilon", type=float)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--output", type=Path, default=Path("build/research-directions/direction1/constrained-results.json"))
    args = p.parse_args()
    report = {"metadata": {"codec": "external reconstruction or deterministic CPU lattice proxy",
                            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            "base_script_sha256": hashlib.sha256(Path(__file__).with_name("direction1_scale.py").read_bytes()).hexdigest(),
                            "gpu_used": False, "scope": "single-step constrained real scale; no circuit H guarantee",
                            "size": "four numerical scale bytes per block; format estimate only"},
              "checks": self_checks(), "rows": []}
    sources = []
    if args.input or args.decoded:
        if not (args.input and args.decoded and args.epsilon is not None):
            p.error("external run needs --input --decoded --epsilon")
        sources.append((str(args.input), read_complex64(args.input), read_complex64(args.decoded), args.epsilon))
        report["metadata"]["external_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.input, args.decoded)}
    else:
        root = Path("build/research-directions/direction1")
        x = np.load(root / "synthetic_input.npy", allow_pickle=False)
        for fraction in (.01, .05, .1):
            sources.append((f"synthetic_{fraction}", x, np.load(root / f"synthetic_quantized_{fraction}.npy", allow_pickle=False), fraction / math.sqrt(2 * len(x))))
    for label, x, q, epsilon in sources:
        report["rows"].append({"input": label, "mode": "baseline", "metrics": metrics(x, q, epsilon=epsilon)})
        for mode in MODES:
            y, meta = correct_blocks_abs(x, q, args.block_size, mode, epsilon)
            report["rows"].append({"input": label, "mode": mode,
                                   "metrics": metrics(x, y, epsilon=epsilon), "correction": meta})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"checks_passed": len(report["checks"]), "rows": len(report["rows"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
