#!/usr/bin/env python3
"""CPU research: post-quantization block scales, NOT a PFPL implementation.

Standalone: python3 benchmark/research/direction1_scale.py --output DIR
External HIP roundtrip: add --input x.npy --decoded q.npy --epsilon E.
Both arguments also accept headerless, little-endian complex64 .bin/.raw.
All reported H values use 1 - abs(abs(vdot(reference, output))**2 - 1),
without silently normalizing either vector. No production source is imported.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
from pathlib import Path
import platform
import re
import subprocess
import sys
import time

import numpy as np

MODES = ("baseline", "global_norm", "block_norm", "block_phase_norm",
         "block_complex_ls", "block_complex_ls_norm")
DEFAULT_CASES = ("qft_exact_forward_basis_seed11_n12",
                 "qaoa_regular3_n12_p3_s11",
                 "vqe_scaling_vqe_real_amp_n12_r6_s11")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_complex64(path):
    path = Path(path)
    if path.suffix == ".npy":
        result = np.load(path, allow_pickle=False)
        if result.dtype != np.complex64:
            raise ValueError("external .npy input must contain complex64")
        return result
    if path.stat().st_size % 8:
        raise ValueError("raw AoS complex64 must have a byte count divisible by 8")
    return np.fromfile(path, dtype="<c8")


def norm2(x):
    x = np.asarray(x, dtype=np.complex128)
    return float(np.vdot(x, x).real)


def metrics(x, y, reference=None, epsilon=None):
    """Residual evaluation avoids subtracting nearly equal squared norms."""
    x, y = np.asarray(x, np.complex128), np.asarray(y, np.complex128)
    if x.shape != y.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("matching finite vectors required")
    n, o, d = norm2(x), norm2(y), complex(np.vdot(x, y))
    residual = norm2(y - (d / n) * x) if n else o
    valid = n > 0 and o > 0
    diff = y - x
    max_abs = max(float(np.max(np.abs(diff.real), initial=0)),
                  float(np.max(np.abs(diff.imag), initial=0)))
    ref = x if reference is None else np.asarray(reference, np.complex128)
    overlap_squared = float(abs(np.vdot(ref, y)) ** 2)
    return {"valid": valid, "n": n, "o": o, "d_re": d.real, "d_im": d.imag,
            "alpha": math.asin(math.sqrt(min(1., residual / o))) if valid else None,
            "L": math.log(o / n) if valid else None,
            "normalized_overlap": abs(d) ** 2 / (n * o) if valid else None,
            "H": 1. - abs(overlap_squared - 1.),
            "overlap_squared": overlap_squared,
            "reference_norm_squared": norm2(ref),
            "relative_l2": math.sqrt(norm2(diff) / n) if n else None,
            "max_component_error": max_abs,
            "strict_abs_pass": max_abs <= epsilon if epsilon is not None else None}


def quantize_abs(x, epsilon):
    """Deterministic nearest-even 2*epsilon lattice, then FP32 storage.

    This proxy excludes PFPL packet layout, integer range and native rounding.
    Actual FP32 output ABS is measured separately, never presumed guaranteed.
    """
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    x = np.asarray(x, np.complex64)
    if not np.all(np.isfinite(x)):
        raise ValueError("finite input required")
    q = (np.rint(x.real.astype(np.float64) / (2 * epsilon)) * (2 * epsilon)
         + 1j * np.rint(x.imag.astype(np.float64) / (2 * epsilon)) * (2 * epsilon))
    return q.astype(np.complex64)


def correct_blocks(x, q, block_size, mode, *, fp32=True):
    """Return corrected reconstruction and serializable metadata.

    c = <q,x>/||q||^2. Independent complex scales minimize total L2 and
    maximize normalized global overlap over the block-direction subspace.
    A scalar never changes a nonzero block's internal projective angle.
    fp32=True models storing FP32 scales and FP32 complex multiplication;
    this is not a promise of bitwise equality with a fused HIP implementation.
    """
    if mode not in MODES or block_size <= 0:
        raise ValueError("invalid correction mode or block size")
    dtype = np.complex64 if fp32 else np.complex128
    x, q = np.asarray(x, dtype), np.asarray(q, dtype)
    if x.ndim != 1 or x.shape != q.shape or not len(x):
        raise ValueError("matching nonempty flat complex arrays required")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(q)):
        raise ValueError("finite vectors required")
    y = q.copy()
    scales = []
    fallback = []
    width = len(x) if mode == "global_norm" else block_size
    for start in range(0, len(x), width):
        stop = min(start + width, len(x))
        xb, qb = x[start:stop].astype(np.complex128), q[start:stop].astype(np.complex128)
        n, o = norm2(xb), norm2(qb)
        c = 1. + 0j
        if mode != "baseline":
            if o == 0:
                if n:
                    # A scale cannot recover a zero direction; representation
                    # would need a raw fallback packet for this exact block.
                    fallback.append([start, stop])
                    y[start:stop] = x[start:stop]
            elif "complex_ls" in mode:
                c = np.vdot(qb, xb) / o
            else:
                c = math.sqrt(n / o) + 0j
                if mode == "block_phase_norm":
                    inner = np.vdot(qb, xb)
                    if inner:
                        c *= inner / abs(inner)
            c = dtype(c)
            y[start:stop] = q[start:stop] * c if o else y[start:stop]
        scales.append([float(c.real), float(c.imag)])
    stage_scale = 1.
    if mode == "block_complex_ls_norm":
        if norm2(y) == 0 and norm2(x) > 0:
            fallback = [[0, len(x)]]
            y = x.copy()
        elif norm2(y) > 0:
            stage_scale = math.sqrt(norm2(x) / norm2(y))
            if fp32:
                stage_scale = np.float32(stage_scale)
            y *= stage_scale
    scale_bytes = 0 if mode == "baseline" else (4 if mode == "global_norm" else
        len(scales) * (4 if mode == "block_norm" else 8))
    if mode == "block_complex_ls_norm":
        scale_bytes += 4
    return y, {"mode": mode, "block_size": block_size, "scales": scales,
               "stage_scale": float(stage_scale), "fp32_storage_and_multiply": fp32,
               "scale_value_bytes_only": scale_bytes,
               "exact_fallback_ranges": fallback,
               "exact_fallback_bytes": sum((b - a) * 8 for a, b in fallback)}


def arithmetic(text):
    ops = {ast.Add: operator.add, ast.Sub: operator.sub,
           ast.Mult: operator.mul, ast.Div: operator.truediv}
    def visit(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, int)):
            return node.value
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("unsupported QASM arithmetic: " + text)
    return float(visit(ast.parse(text, mode="eval").body))


def read_qasm(path):
    n, gates = None, []
    for raw in Path(path).read_text().splitlines():
        line = raw.split("//")[0].strip()
        if not line or line.startswith(("OPENQASM", "include", "creg", "barrier")):
            continue
        m = re.fullmatch(r"qreg q\[(\d+)\];", line)
        if m:
            n = int(m[1])
            continue
        if line.startswith("measure"):
            raise ValueError("measure intentionally unsupported in this prototype")
        m = re.fullmatch(r"([a-z0-9]+)(?:\(([^)]+)\))?\s+(.+);", line)
        if not m:
            raise ValueError("unsupported QASM: " + line)
        name, params, operands = m.groups()
        qs = tuple(int(v) for v in re.findall(r"q\[(\d+)\]", operands))
        if name not in ("x", "y", "z", "h", "s", "sdg", "t", "tdg",
                        "rx", "ry", "rz", "u1", "u2", "u3", "cx", "cz", "swap"):
            raise ValueError("unsupported gate: " + name)
        gates.append((name, tuple(arithmetic(p) for p in params.split(",")) if params else (), qs))
    if n is None or not 1 <= n <= 16:
        raise ValueError("research CPU input must have 1..16 qubits")
    return n, gates


def gate_matrix(name, args):
    if name == "x": return np.array([[0, 1], [1, 0]], complex)
    if name == "y": return np.array([[0, -1j], [1j, 0]], complex)
    if name == "z": return np.diag([1, -1]).astype(complex)
    if name == "h": return np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
    if name in ("s", "sdg", "t", "tdg", "u1"):
        angle = {"s": math.pi / 2, "sdg": -math.pi / 2,
                 "t": math.pi / 4, "tdg": -math.pi / 4}.get(name, args[0] if args else 0)
        return np.diag([1., np.exp(1j * angle)])
    if name in ("rx", "ry", "rz"):
        c, s = math.cos(args[0] / 2), math.sin(args[0] / 2)
        if name == "rx": return np.array([[c, -1j * s], [-1j * s, c]])
        if name == "ry": return np.array([[c, -s], [s, c]], complex)
        return np.diag([np.exp(-.5j * args[0]), np.exp(.5j * args[0])])
    theta, phi, lam = (math.pi / 2, *args) if name == "u2" else args
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -np.exp(1j * lam) * s],
                     [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]])


def apply_gate(state, gate):
    """Little endian mathematical CPU implementation, independent of HIP."""
    name, args, qs = gate
    idx = np.arange(len(state))
    if name in ("cx", "cz", "swap"):
        a, b = qs
        if a == b:
            raise ValueError("distinct operands required")
        if name == "cz":
            state[((idx >> a) & (idx >> b) & 1).astype(bool)] *= -1
        else:
            take = idx[(((idx >> a) & 1) == 1) & (((idx >> b) & 1) == 0)]
            other = take ^ (1 << b) if name == "cx" else take ^ (1 << a) ^ (1 << b)
            old = state[take].copy()
            state[take], state[other] = state[other], old
        return
    target, = qs
    lo = idx[(idx & (1 << target)) == 0]
    hi = lo | (1 << target)
    m = gate_matrix(name, args).astype(state.dtype)
    a, b = state[lo].copy(), state[hi].copy()
    state[lo] = m[0, 0] * a + m[0, 1] * b
    state[hi] = m[1, 0] * a + m[1, 1] * b


def mathematical_checks():
    """Properties, analytic counterexamples, and small independent gate oracle."""
    checks = []
    def check(name, condition, **details):
        checks.append({"name": name, "status": "PASS" if condition else "FAIL", **details})
        if not condition:
            raise AssertionError(name)
    rng = np.random.default_rng(1729)
    x = (rng.normal(size=17) + 1j * rng.normal(size=17)).astype(np.complex64)
    x /= np.float32(math.sqrt(norm2(x)))
    q = quantize_abs(x, .03)
    base = metrics(x, q)
    for c in (1.7, -.8 + .4j):
        check("one_global_scale_preserves_angle", abs(metrics(x, q.astype(complex) * c)["alpha"] - base["alpha"]) < 1e-13)
    for size in (1, 3, 8, 17):
        y, _ = correct_blocks(x, q, size, "block_complex_ls", fp32=False)
        m = metrics(x, y)
        check("block_projection_nonworsening", m["alpha"] <= base["alpha"] + 1e-13 and m["relative_l2"] <= base["relative_l2"] + 1e-13, block_size=size)
        for start in range(0, len(x), size):
            sl = slice(start, start + size)
            before, after = metrics(x[sl], q[sl]), metrics(x[sl], y[sl])
            if before["valid"] and after["valid"]:
                check("block_internal_angle_unchanged", abs(before["alpha"] - after["alpha"]) < 1e-13)
    q = np.array([1 + 2j, -3 + .7j, .3 - .9j])
    x = (.7 - .3j) * q
    y, _ = correct_blocks(x, q, 3, "block_complex_ls", fp32=False)
    check("complex_scale_conjugation", np.max(np.abs(y - x)) < 1e-14)
    x = np.array([1, 0, 1, 0], complex) / math.sqrt(2)
    q = np.array([1, 0, .25, math.sqrt(3) / 4], complex) / math.sqrt(2)
    y, _ = correct_blocks(x, q, 2, "block_norm", fp32=False)
    check("norm_only_can_worsen_global_angle", metrics(x, y)["alpha"] > metrics(x, q)["alpha"], before=metrics(x, q), after=metrics(x, y))
    x = np.array([1.099, 1.901, 100.099], np.complex64)
    q = quantize_abs(x, .1)
    y, _ = correct_blocks(x, q, 3, "block_complex_ls")
    check("scale_can_break_original_ABS", metrics(x, q, epsilon=.1)["strict_abs_pass"] and not metrics(x, y, epsilon=.1)["strict_abs_pass"], before=metrics(x, q, epsilon=.1), after=metrics(x, y, epsilon=.1))
    x = np.array([0, 0, 1 + .2j, -.3j], np.complex64)
    y, meta = correct_blocks(x, np.zeros_like(x), 2, "block_complex_ls_norm")
    check("zero_direction_requires_explicit_exact_fallback", np.array_equal(x, y) and meta["exact_fallback_ranges"] == [[2, 4]])
    # Analytic sign/bit-order tests; these do not share a matrix oracle.
    state = np.array([1, 0, 0, 0], complex)
    apply_gate(state, ("h", (), (0,))); apply_gate(state, ("cx", (), (0, 1)))
    check("bell_full_complex_amplitudes", np.max(np.abs(state - np.array([1, 0, 0, 1]) / math.sqrt(2))) < 1e-15)
    state = np.array([1, 0], complex); apply_gate(state, ("y", (), (0,)))
    check("pauli_y_phase", np.array_equal(state, np.array([0, 1j])))
    # Independent Kronecker oracle on asymmetric 3q input, all target bits.
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    for target in range(3):
        angle = -.713
        m = np.array([[math.cos(angle / 2), -math.sin(angle / 2)],
                      [math.sin(angle / 2), math.cos(angle / 2)]])
        full = np.array([[1.]])
        for bit in reversed(range(3)):
            full = np.kron(full, m if bit == target else np.eye(2))
        actual = state.copy(); apply_gate(actual, ("ry", (angle,), (target,)))
        check("little_endian_kron_oracle", np.max(np.abs(actual - full @ state)) < 1e-14, target=target)
    return checks


def snapshots(output, block_size):
    rng = np.random.default_rng(90210)
    n = 4096
    i = np.arange(n)
    x = ((.1 + np.exp(1.3 * np.sin(i * .023))) *
         np.exp(1j * (i * .311 + .7 * np.cos(i * .051))) +
         .25 * (rng.normal(size=n) + 1j * rng.normal(size=n)))
    x /= math.sqrt(norm2(x)); x = x.astype(np.complex64)
    rows = []
    np.save(output / "synthetic_input.npy", x)
    for fraction in (.01, .05, .1):
        epsilon = fraction / math.sqrt(2 * n)
        q = quantize_abs(x, epsilon)
        np.save(output / f"synthetic_quantized_{fraction}.npy", q)
        for mode in MODES:
            y, meta = correct_blocks(x, q, block_size, mode)
            rows.append({"epsilon": epsilon, "fraction_of_component_rms": fraction,
                         "mode": mode, "metrics": metrics(x, y, epsilon=epsilon),
                         "correction": meta})
    return rows


def circuit_trials(dataset, cases, output, block_size):
    rows, one_step = [], []
    for case in cases:
        folder = dataset / "circuits" / case
        qasm, plan = folder / "circuit.qasm", folder / "stage_plan.json"
        declared = json.loads((folder / "metadata.json").read_text())
        if digest(qasm) != declared["qasm_sha256"]:
            raise ValueError("dataset QASM digest differs from metadata")
        n, gates = read_qasm(qasm)
        boundaries = json.loads(plan.read_text())["default_checkpoint_positions"]
        if boundaries[-1] != len(gates) or boundaries != sorted(set(boundaries)):
            raise ValueError("checkpoint indices must match parsed native gates")
        refs, snapshots_fp32 = [], []
        ref = np.zeros(1 << n, np.complex128); ref[0] = 1
        raw = ref.astype(np.complex64)
        for k, gate in enumerate(gates, 1):
            apply_gate(ref, gate); apply_gate(raw, gate)
            if k in boundaries:
                refs.append(ref.copy()); snapshots_fp32.append(raw.copy())
        reference_validation = {"norm_error": abs(norm2(ref) - 1.)}
        if reference_validation["norm_error"] > 1e-11:
            raise AssertionError("FP64 circuit reference lost normalization")
        if case == "qft_exact_forward_basis_seed11_n12":
            # Independent closed-form Fourier oracle: X preparation on 2,5,9.
            index = (1 << 2) + (1 << 5) + (1 << 9)
            expected = np.exp(2j * math.pi * index * np.arange(1 << n) / (1 << n)) / math.sqrt(1 << n)
            maximum = float(np.max(np.abs(ref - expected)))
            reference_validation["analytic_qft_max_amplitude_error"] = maximum
            if maximum > 1e-12:
                raise AssertionError("QFT differs from independent Fourier formula")
        case_dir = output / case; case_dir.mkdir(exist_ok=True)
        np.savez(case_dir / "uncompressed_snapshots.npz", fp32=np.array(snapshots_fp32), fp64=np.array(refs))
        for fraction in (.01, .05, .1):
            epsilon = fraction / math.sqrt(2 * (1 << n))
            # Same clean FP32 input for every correction mode isolates the
            # single-step projection property from different future inputs.
            for index, x in enumerate(snapshots_fp32):
                q = quantize_abs(x, epsilon)
                for mode in MODES:
                    y, meta = correct_blocks(x, q, block_size, mode)
                    one_step.append({"case": case, "checkpoint": index,
                                     "mode": mode, "epsilon": epsilon,
                                     "fraction_of_component_rms": fraction,
                                     "metrics": metrics(x, y, refs[index], epsilon),
                                     "correction": meta})
            for mode in ("fp32_uncompressed", *MODES):
                state = np.zeros(1 << n, np.complex64); state[0] = 1
                stages, previous, used_alpha, used_L = [], 0, 0., 0.
                for index, end in enumerate(boundaries):
                    for gate in gates[previous:end]: apply_gate(state, gate)
                    before = state.copy()
                    if mode == "fp32_uncompressed":
                        meta = {"scale_value_bytes_only": 0, "exact_fallback_bytes": 0}
                    else:
                        state, meta = correct_blocks(before, quantize_abs(before, epsilon), block_size, mode)
                    local = metrics(before, state, refs[index], epsilon)
                    if not local["valid"]:
                        raise ValueError("zero or invalid reconstructed state")
                    used_alpha += local["alpha"]; used_L += local["L"]
                    stages.append({"index": index, "gate_end": end, "metrics": local,
                                   "correction": meta, "sum_alpha": used_alpha, "sum_L": used_L})
                    previous = end
                final = metrics(refs[-1], state, refs[-1])
                rows.append({"case": case, "nqubits": n, "gate_count": len(gates),
                             "qasm_sha256": digest(qasm), "stage_plan_sha256": digest(plan),
                             "reference_validation": reference_validation,
                             "stage_source": "dataset checkpoints, NOT CompQSim planner",
                             "epsilon": epsilon, "fraction_of_component_rms": fraction,
                             "mode": mode, "stages": stages, "final": final})
                np.save(case_dir / f"final_{fraction}_{mode}.npy", state)
    return rows, one_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/research-directions/direction1"))
    parser.add_argument("--dataset", type=Path, default=Path("/workspace/Quantum_Circuits_DCU_20261028/dataset"))
    parser.add_argument("--cases", nargs="*", default=list(DEFAULT_CASES))
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--input-npy", "--input", dest="input_npy", type=Path)
    parser.add_argument("--decoded-npy", "--decoded", dest="decoded_npy", type=Path)
    parser.add_argument("--epsilon", type=float)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    metadata = {"status": "CPU_RESEARCH", "codec": "deterministic ABS lattice proxy, NOT hipPFPL",
                "production_sources_changed": False, "gpu_used": False,
                "H_definition": "1 - abs(abs(vdot(fp64_reference, candidate))**2 - 1); no normalization",
                "quantization": "FP64 nearest-even grid with step 2*epsilon, then complex64 storage",
                "arithmetic": "FP32 input/output/scales and NumPy CPU complex multiply; FP64 moments",
                "bit_order": "amplitude index = sum(qbit[k]*2**k)",
                "block_size_complex_values": args.block_size, "python": sys.version,
                "numpy": np.__version__, "platform": platform.platform(),
                "script_sha256": digest(__file__), "command": sys.argv,
                "source_head": subprocess.check_output(["git", "-c", "safe.directory=" + str(Path.cwd()), "rev-parse", "HEAD"], text=True).strip(),
                "limitations": ["No PFPL compression ratio or GPU timing is claimed.",
                                "CPU gate implementation is not production HIP execution.",
                                "Dataset checkpoints are not the production planner.",
                                "FP32 scale rounding can invalidate exact-arithmetic inequalities.",
                                "No H controller acceptance/retry policy is applied; compare errors directly."]}
    checks = mathematical_checks()
    if args.input_npy or args.decoded_npy:
        if not (args.input_npy and args.decoded_npy and args.epsilon):
            parser.error("external comparison requires both .npy arrays and --epsilon")
        x, q = read_complex64(args.input_npy), read_complex64(args.decoded_npy)
        metadata["codec"] = "external reconstruction; provenance supplied by caller"
        metadata["external"] = {"input_sha256": digest(args.input_npy), "decoded_sha256": digest(args.decoded_npy)}
        single, multi, circuit_single = [], [], []
        for mode in MODES:
            y, meta = correct_blocks(x, q, args.block_size, mode)
            np.save(args.output / (mode + ".npy"), y)
            single.append({"mode": mode, "metrics": metrics(x, y, epsilon=args.epsilon), "correction": meta})
    else:
        single = snapshots(args.output, args.block_size)
        multi, circuit_single = circuit_trials(args.dataset, args.cases, args.output, args.block_size)
    result = {"metadata": metadata, "checks": checks, "single_step": single,
              "circuit_snapshot_trials": circuit_single,
              "circuit_trials": multi, "research_wall_seconds": time.monotonic() - start}
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"checks_passed": len(checks), "single_step_rows": len(single),
                      "circuit_rows": len(multi), "circuit_snapshot_rows": len(circuit_single),
                      "output": str(args.output / "results.json")}))


if __name__ == "__main__":
    main()
