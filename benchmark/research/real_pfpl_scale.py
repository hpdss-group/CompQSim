#!/usr/bin/env python3
"""Actual PFPLraw snapshot roundtrips, with explicitly offline scale candidates.

This does not change native circuit stages or claim end-to-end speedups.
Corrected packet sizes include numerical scale fields but are format estimates:
no corrected production packet format is installed by this experiment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np

from direction1_scale import correct_blocks, metrics
from pfpl_bridge import Bridge

ROOT = Path(__file__).resolve().parents[2]
CASES = ("vqe_scaling_vqe_su2_n24_r3_s29", "qaoa_regular3_n24_p2_s29",
         "vqe_scaling_vqe_real_amp_n24_r3_s29")
MODES = ("baseline", "global_norm", "block_norm", "block_phase_norm", "block_complex_ls_norm")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--helper", type=Path, default=ROOT / "build/dtk-hip-release/compqsim_research_roundtrip")
    p.add_argument("--sanity-only", action="store_true")
    p.add_argument("--constrained", action="store_true",
                   help="test real block scales that preserve the original ABS")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "real_pfpl_scale.source.py").write_bytes(Path(__file__).read_bytes())
    os.sched_setaffinity(0, set(range(152, 160)))
    selection = json.loads((ROOT / "build/adaptive-aos-calibrated/selection.json").read_text())
    refs = {r["case"]: r for r in selection["references"]}
    report = {"schema": "compqsim.research.real-pfpl-scales/1", "rows": [], "checks": [],
              "metadata": {"helper_sha256": sha(args.helper), "script_sha256": sha(__file__),
              "scale_script_sha256": sha(Path(__file__).with_name("direction1_scale.py")),
              "codec": "production PlanarCodec pfpl_raw AoS", "physical_gpu": 2,
              "block_amplitudes": 65536, "warmup": 1, "formal_repeats": 3,
              "scope": "single encode/decode of independent 24q reference snapshots, not full-circuit simulation",
              "timing": "production encode plus decode including codec quality checks; excludes transfers, pipe IO, offline correction and setup",
              "corrected_size": "estimated native packet plus scale numeric fields; not an implemented production format",
              "H": "1-abs(abs(vdot(independent_fp64_reference, output))**2-1), unnormalized",
              "git_head": subprocess.check_output(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()}}
    modes = MODES
    if args.constrained:
        from direction1_constrained import correct_blocks_abs
        modes = ("baseline", "block_norm_abs", "block_ls_abs")
        report["metadata"]["constrained_script_sha256"] = sha(Path(__file__).with_name("direction1_constrained.py"))
    report["metadata"]["modes"] = modes
    report["metadata"]["command"] = sys.argv

    def save():
        (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    with open(args.output / "helper.stderr", "w") as err, Bridge(args.helper, stderr=err) as bridge:
        rng = np.random.default_rng(24601)
        x = (rng.standard_normal(65536) + 1j * rng.standard_normal(65536)).astype(np.complex64)
        x /= np.linalg.norm(x)
        for name, source, eb in [("exact", x, 0.), ("zero", np.zeros_like(x), .001), ("lossy", x, .0001)]:
            q, info = bridge.roundtrip(source, eb)
            exact = np.array_equal(q, source)
            max_error = float(np.max(np.abs((q - source).view(np.float32))))
            passed = (exact if name != "lossy" else info["native_blocks"] == 1 and 0 < max_error <= eb)
            report["checks"].append({"name": name, "passed": bool(passed), "max_error": max_error, **info})
            if not passed:
                save()
                raise RuntimeError("real bridge sanity failed: " + name)
        save()
        if args.sanity_only:
            return
        for case in CASES:
            ref = refs[case]
            if sha(ref["path"]) != ref["sha256"]:
                raise RuntimeError("reference identity changed")
            reference = np.fromfile(ref["path"], dtype=np.complex128)
            if reference.size != 1 << 24:
                raise RuntimeError("reference shape mismatch")
            x = reference.astype(np.complex64)
            for alpha in (.001, .004, .008, .016, .032):
                epsilon = alpha * 2 ** -12
                bridge.roundtrip(x, epsilon)
                timings = []
                q = None
                first = None
                for repeat in range(3):
                    q, info = bridge.roundtrip(x, epsilon)
                    q_sha = hashlib.sha256(q.tobytes()).hexdigest()
                    identity = (q_sha, info["serialized_bytes"])
                    if first is not None and identity != first:
                        raise RuntimeError("non-deterministic PFPL roundtrip")
                    first = identity
                    timings.append(info)
                for mode in modes:
                    if mode.endswith("_abs"):
                        y, correction = correct_blocks_abs(x, q, 65536, mode, epsilon)
                    else:
                        y, correction = correct_blocks(x, q, 65536, mode)
                    # Replacing a zero direction needs a different raw packet;
                    # do not pretend adding scales alone accounts for that case.
                    size = None if correction["exact_fallback_ranges"] else (
                        info["serialized_bytes"] + correction["scale_value_bytes_only"])
                    row = {"case": case, "reference_sha256": ref["sha256"], "mode": mode,
                           "epsilon": epsilon, "alpha_setting": alpha,
                           "metrics": metrics(x, y, reference, epsilon),
                           "native_snapshot_bytes": info["serialized_bytes"],
                           "candidate_bytes": size, "candidate_cr": x.nbytes / size if size else None,
                           "scale_bytes": correction["scale_value_bytes_only"],
                           "changed_scale_blocks": correction.get("changed_blocks"),
                           "unchanged_scale_fallback_blocks": correction.get("unchanged_packet_fallback_blocks"),
                           "exact_fallback_blocks": len(correction["exact_fallback_ranges"]),
                           "native_timing_samples": timings,
                           "native_codec_median_ms": statistics.median(t["encode_decode_ms"] for t in timings),
                           "decoded_sha256": first[0]}
                    row["H_pass"] = row["metrics"]["H"] >= .999
                    report["rows"].append(row)
                    del y
                save()
                print(case, "alpha", alpha, "native CR", x.nbytes / info["serialized_bytes"], flush=True)
            del x, reference, q
    report["completed"] = True
    save()


if __name__ == "__main__":
    main()
