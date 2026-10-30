#!/usr/bin/env python3
"""Small real-PFPL payload audit for stochastic-quantization research.

CPU FP32 gates and twelve research cuts are NOT the production planner.
The stochastic front end runs on the CPU. Its output is packed through the
unchanged PFPLraw AoS adapter and must survive that second operation bitwise.
Component timings exclude the stochastic front end and do not establish an
end-to-end speedup. Run the whole process under an external timeout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

import direction4_model as d4
from pfpl_bridge import Bridge


CASES = {
    "qaoa": ("QAOA", "qaoa_regular3_n12_p2_s29"),
    "qft": ("QFT", "qft_exact_inverse_ghz_n12"),
    "su2": ("VQE_SU2", "vqe_scaling_vqe_su2_n12_r3_s29"),
    "realamp": ("VQE_RealAmp", "vqe_scaling_vqe_real_amp_n12_r3_s29"),
}
MODES = ("native_pfpl", "sr_same_grid", "sr_same_abs")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def error_terms(before, after, reference):
    """Current-frame energy identity; old errors have already passed the gates."""
    from stochastic_diagnostic import error_terms as shared_error_terms

    x = np.asarray(before, np.complex128)
    y = np.asarray(after, np.complex128)
    measured = shared_error_terms(reference, before, after)
    pre2, defect2 = measured["pre_error_l2_sq"], measured["defect_l2_sq"]
    post2, cross = measured["post_error_l2_sq"], measured["cross_term"]
    residual = measured["identity_residual"]
    scale = max(pre2 + defect2 + abs(cross), np.finfo(float).tiny)
    if abs(residual) > 1e-10 * scale:
        raise AssertionError("compression energy identity failed")
    return dict(error_before_squared=pre2, defect_squared=defect2,
                error_after_squared=post2, cross_term=cross,
                cross_cosine=measured["real_cosine"],
                inner_imag=measured["error_defect_inner_imag"], energy_identity_residual=residual,
                max_component_error=float(np.max(np.abs((y-x).view(np.float64)))))


def stochastic_frontend(state, epsilon, mode, rng):
    """Shared diagnostic quantizer is loaded only when the SR path is used."""
    from stochastic_diagnostic import quantize

    output, info, _ = quantize(state, epsilon, mode, rng)
    return output, info


def require_identical(expected, restored):
    if expected.dtype != np.complex64 or restored.dtype != np.complex64:
        raise AssertionError("SR packing requires complex64 on both sides")
    if not np.array_equal(expected.view(np.uint32), restored.view(np.uint32)):
        mismatch = int(np.count_nonzero(expected.view(np.uint32) != restored.view(np.uint32)))
        raise AssertionError(f"PFPL changed {mismatch} scalar bit patterns in SR lattice")


def rollout(case, epsilon, mode, seed, bridge, target=0.999, seed_base=20261029):
    if case["qubits"] != 12 or mode not in MODES:
        raise ValueError("only the four 12q research cases and known modes are allowed")
    state = np.zeros(1 << case["qubits"], np.complex64)
    state[0] = 1
    indices = np.arange(state.size)
    case_index = [name for _, name in CASES.values()].index(case["case"])
    seed_words = ([seed_base, case_index, 0, math.frexp(epsilon)[1] + 1024,
                   MODES.index(mode), seed-seed_base] if seed is not None else None)
    rng = (np.random.Generator(np.random.Philox(np.random.SeedSequence(seed_words)))
           if seed_words is not None else None)
    trace = []
    alpha_sum = alpha2_sum = log_norm_sum = previous_error2 = 0.0
    frontend_ms = 0.0
    started = time.perf_counter()
    for stage, (chunk, reference) in enumerate(zip(case["chunks"], case["references"])):
        for gate in chunk:
            d4.candidate_gate(state, gate, indices)
        frontend_info = None
        if mode == "native_pfpl":
            restored, codec_info = bridge.roundtrip(state, epsilon)
            packing_epsilon = epsilon
            advertised_abs = epsilon
            bitwise_lattice_pass = None
        else:
            start_frontend = time.perf_counter()
            quantized, frontend_info = stochastic_frontend(state, epsilon, mode, rng)
            frontend_ms += (time.perf_counter() - start_frontend) * 1000
            delta = 2 * epsilon if mode == "sr_same_grid" else epsilon
            packing_epsilon = delta / 2
            advertised_abs = delta
            restored, codec_info = bridge.roundtrip(quantized, packing_epsilon)
            require_identical(quantized, restored)
            bitwise_lattice_pass = True
        terms = error_terms(state, restored, reference)
        if terms["max_component_error"] > advertised_abs:
            raise AssertionError("observed original-input ABS exceeds this mode's bound")
        local = d4.measure(state, restored)
        actual = d4.measure(reference, restored)
        alpha_sum += local["angle"]
        alpha2_sum += local["angle"] ** 2
        log_norm_sum += local["log_norm"]
        trace.append(dict(stage=stage, epsilon=epsilon, packing_epsilon=packing_epsilon,
                          original_input_abs_bound=advertised_abs,
                          bitwise_lattice_pass=bitwise_lattice_pass,
                          frontend_quantizer=frontend_info, **codec_info, **terms,
                          gate_error_energy_change=terms["error_before_squared"] - previous_error2,
                          local_angle=local["angle"], local_log_norm=local["log_norm"],
                          sum_alpha=alpha_sum, sum_alpha2=alpha2_sum,
                          sum_log_norm=log_norm_sum, effective_angle=actual["angle"],
                          H=1 - abs(1 - actual["overlap_squared"]),
                          G2=actual["overlap_squared"], O=actual["output_norm"],
                          reference_norm=actual["input_norm"],
                          normalized_F_diagnostic=actual["overlap_squared"] /
                              (actual["input_norm"] * actual["output_norm"])))
        previous_error2 = terms["error_after_squared"]
        state = restored
    end = trace[-1]
    defect_sum = sum(row["defect_squared"] for row in trace)
    cross_sum = sum(row["cross_term"] for row in trace)
    gate_change = sum(row["gate_error_energy_change"] for row in trace)
    total_identity_error = end["error_after_squared"] - defect_sum - cross_sum - gate_change
    if abs(total_identity_error) > 1e-10 * max(defect_sum + abs(cross_sum) + abs(gate_change), 1e-300):
        raise AssertionError("trajectory energy decomposition failed")
    cosines = [row["cross_cosine"] for row in trace if row["cross_cosine"] is not None]
    return dict(status="PASS", case=case["case"], family=case["family"],
                qubits=case["qubits"], stages=case["stages"],
                qasm_sha256=case["qasm_sha256"], mode=mode, seed=seed, seed_words=seed_words,
                epsilon=epsilon, target=target, H_pass=end["H"] >= target,
                **{key: end[key] for key in ("H", "G2", "O", "reference_norm",
                   "normalized_F_diagnostic", "effective_angle", "sum_alpha",
                   "sum_alpha2", "sum_log_norm", "serialized_bytes")},
                raw_state_bytes=state.nbytes,
                compression_ratio=state.nbytes / end["serialized_bytes"],
                sum_defect_squared=defect_sum, sum_cross_term=cross_sum,
                cross_over_defect_energy=cross_sum / defect_sum if defect_sum else None,
                final_error_over_defect_energy=end["error_after_squared"] / defect_sum if defect_sum else None,
                sum_gate_error_energy_change=gate_change,
                trajectory_energy_identity_residual=total_identity_error,
                positive_cross_fraction=sum(c > 0 for c in cosines) / len(cosines) if cosines else None,
                max_absolute_cross_cosine=max(map(abs, cosines), default=0.0),
                native_blocks_total=sum(row["native_blocks"] for row in trace),
                raw_blocks_total=sum(row["raw_blocks"] for row in trace),
                zero_blocks_total=sum(row["zero_blocks"] for row in trace),
                encode_decode_ms=sum(row["encode_decode_ms"] for row in trace),
                transfer_ms=sum(row["transfer_ms"] for row in trace),
                cpu_frontend_ms=frontend_ms,
                research_wall_ms=(time.perf_counter() - started) * 1000,
                final_state_sha256=hashlib.sha256(state.tobytes()).hexdigest(), trace=trace)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=d4.REPO / "build/research-stochastic/native")
    parser.add_argument("--helper", type=Path,
                        default=d4.REPO / "build/dtk-hip-release/compqsim_research_roundtrip")
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--epsilons", nargs="+", type=float, default=[2**-16, 2**-15, 2**-14])
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--seed-base", type=int, default=20261029)
    parser.add_argument("--stages", type=int, default=12)
    parser.add_argument("--physical-gpu", type=int, choices=[2], default=2)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 32 or not 1 <= args.stages <= 24:
        parser.error("bounded research requires seeds in [1,32] and stages in [1,24]")
    if not 0 <= args.seed_base < 2**32:
        parser.error("seed-base must fit uint32")
    if any(len(values) != len(set(values)) for values in (args.cases, args.modes, args.epsilons)):
        parser.error("configuration lists must not contain duplicates")
    if any(not math.isfinite(e) or e <= 0 or math.frexp(e)[0] != 0.5 for e in args.epsilons):
        parser.error("epsilons must be finite, positive powers of two")
    if any(e < 2**-24 or e > 2**-8 for e in args.epsilons):
        parser.error("epsilons must lie in the bounded research range [2^-24,2^-8]")
    if not args.helper.is_file():
        parser.error("existing guarded research helper not found")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ("manifest.json", "summary.json", "failure.json")):
        raise FileExistsError("refusing to overwrite an existing research attempt")
    script_dir = Path(__file__).resolve().parent
    sources = [Path(__file__), script_dir / "direction4_model.py", script_dir / "pfpl_bridge.py",
               script_dir / "stochastic_diagnostic.py", script_dir / "pfpl_roundtrip.hip"]
    cases = [d4.prepare_case(*CASES[key], args.stages) for key in args.cases]
    expected = len(cases) * len(args.epsilons) * sum(1 if mode == "native_pfpl" else args.seeds for mode in args.modes)
    manifest = dict(schema="compqsim.stochastic-native/1", status="RUNNING",
                    scope="CPU FP32 gates; fixed research cuts; real guarded PFPLraw AoS packing; not production planner or E2E",
                    no_BV=True, no_30bit=True, physical_gpu=args.physical_gpu,
                    stages_requested=args.stages, qubits=12, expected_trajectories=expected,
                    stochastic_implementation="CPU scalar-independent numpy Philox/float64 thresholds; distinct SeedSequence entropy by case/grid/mode/sample, shared with CPU diagnostic; finite PRNG, not a formal randomness proof",
                    parameter_policy="fixed before sampling, no trial rejection, no retries, no norm correction",
                    serialization_scope="8*N original bytes; 21-byte envelope per block plus payload and native PFPL 8-byte ABS parameter",
                    sr_packing_scope="SR lattice is produced on CPU; PFPL packing must be bitwise exact on that lattice; packed ABS field is relative to lattice input, not original x",
                    timing_scope="encode_decode_ms covers native helper codec calls only; excludes SR frontend, transfers, pipes, CPU gates and reference; no steady-state speed claim",
                    H_scope="1-abs(abs(vdot(independent FP64 reference,candidate))**2-1); no normalization; F is diagnostic only",
                    error_scope="old error is measured after this stage's gates, immediately before compression; includes FP32 gate error",
                    python=platform.python_version(), numpy=np.__version__,
                    git_head=subprocess.check_output(["git", "-c", f"safe.directory={d4.REPO}", "rev-parse", "HEAD"], cwd=d4.REPO, text=True).strip(),
                    source_sha256={str(path.relative_to(d4.REPO)): digest(path) for path in sources},
                    helper=str(args.helper), helper_sha256=digest(args.helper),
                    seed_base=args.seed_base, seeds=args.seeds, epsilons=args.epsilons,
                    cases=[{key: case[key] for key in ("case", "family", "qubits", "stages", "qasm_path", "qasm_sha256", "stage_spans")} for case in cases])
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    results = []
    current = None
    try:
        with (args.out / "bridge.stderr").open("w") as stderr:
            with Bridge(args.helper, block=4096, physical_gpu=args.physical_gpu, stderr=stderr) as bridge:
                for case in cases:
                    for epsilon in args.epsilons:
                        for mode in args.modes:
                            seeds = [None] if mode == "native_pfpl" else range(args.seed_base, args.seed_base + args.seeds)
                            for seed in seeds:
                                current = dict(case=case["case"], epsilon=epsilon, mode=mode, seed=seed)
                                result = rollout(case, epsilon, mode, seed, bridge, seed_base=args.seed_base)
                                results.append(result)
                                filename = f'{case["case"]}.{mode}.e{int(math.log2(epsilon))}.s{seed}.json'
                                (args.out / filename).write_text(json.dumps(result, allow_nan=False))
                                print(json.dumps({key: result[key] for key in ("case", "mode", "epsilon", "seed", "H", "compression_ratio", "cross_over_defect_energy")}), flush=True)
    except BaseException as error:
        (args.out / "failure.json").write_text(json.dumps(dict(status="FAIL", active=current,
            completed=len(results), exception=type(error).__name__, message=str(error)), indent=2))
        raise
    summary_keys = ("case", "family", "mode", "epsilon", "seed", "H", "H_pass", "G2", "O",
                    "normalized_F_diagnostic", "serialized_bytes", "compression_ratio",
                    "sum_defect_squared", "sum_cross_term", "cross_over_defect_energy",
                    "final_error_over_defect_energy", "positive_cross_fraction",
                    "max_absolute_cross_cosine", "native_blocks_total", "raw_blocks_total",
                    "zero_blocks_total", "encode_decode_ms", "cpu_frontend_ms")
    summary = dict(schema=manifest["schema"], status="PASS", scope=manifest["scope"],
                   trajectories=len(results), roundtrips=sum(row["stages"] for row in results),
                   expected_trajectories=expected,
                   H_failures=sum(not row["H_pass"] for row in results),
                   all_sr_repacking_bitwise_exact=True,
                   confidence_claim="NONE: small seed diagnostic, not a rare-event probability validation",
                   results=[{key: row[key] for key in summary_keys} for row in results])
    if len(results) != expected:
        raise AssertionError("incomplete native matrix")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    manifest["status"] = "PASS"
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
