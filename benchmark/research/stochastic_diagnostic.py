#!/usr/bin/env python3
"""Bounded CPU diagnostics for compression-error cross terms.

This is an offline oracle experiment, NOT PFPL, a production planner run, or a
probability certificate. Real 12-qubit QASM circuits use equally spaced research
cuts. Complete FP64 references and error vectors are diagnostic-only storage.
Finite Philox streams and floating-point arithmetic do not prove independence,
zero conditional bias, or coverage for the production compressor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import direction4_model as d4


CASES = {
    'qaoa': ('QAOA', 'qaoa_regular3_n12_p2_s29'),
    'qft': ('QFT', 'qft_exact_inverse_ghz_n12'),
    'su2': ('VQE_SU2', 'vqe_scaling_vqe_su2_n12_r3_s29'),
    'realamp': ('VQE_RealAmp', 'vqe_scaling_vqe_real_amp_n12_r3_s29'),
}
METHODS = ('nearest', 'sr_same_grid', 'sr_same_abs')
LANES = ('fp32', 'fp64')
DEFAULT_EPSILONS = (2.0**-16, 2.0**-15, 2.0**-14)


def validate_epsilon(epsilon):
    """Binary grids avoid introducing a decimal-grid rounding confounder."""
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    mantissa, exponent = math.frexp(epsilon)
    if mantissa != .5 or not -125 <= exponent <= 1:
        raise ValueError('epsilon must be a normal FP32 power of two at most 1')


def scalar_view(state):
    if state.dtype == np.complex64:
        scalar_type = np.float32
    elif state.dtype == np.complex128:
        scalar_type = np.float64
    else:
        raise ValueError('state must contain complex64 or complex128 amplitudes')
    if state.ndim != 1 or state.size == 0 or not np.isfinite(state).all():
        raise ValueError('state must be a nonempty finite vector')
    return np.ascontiguousarray(state).view(scalar_type).astype(np.float64)


def sr_neighbors(scalars, grid):
    """Exact-grid endpoints and upper-endpoint probabilities, before PRNG draws."""
    if not math.isfinite(grid) or grid <= 0:
        raise ValueError('invalid grid')
    values = np.asarray(scalars, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('nonfinite scalar')
    scaled = values / grid
    # Both endpoints and zigzag integers remain safely inside exact FP64 integer
    # and int64 ranges. No saturation/clipping is silently introduced.
    if not np.isfinite(scaled).all() or np.any(np.abs(scaled) > 2.0**50):
        raise ValueError('quantization index exceeds diagnostic exact-integer range')
    lower = np.floor(scaled)
    probability = scaled - lower
    return lower, probability


def integer_proxy(integers):
    zigzag = np.where(integers >= 0, 2*integers, -2*integers-1)
    widths = np.where(zigzag == 0, 0., np.floor(np.log2(np.maximum(zigzag, 1)))+1)
    return dict(mean_integer_bits=float(widths.mean()),
                nonzero_fraction=float(np.count_nonzero(integers)/integers.size),
                meaning='integer-width proxy only; no PFPL packet or compression ratio')


def quantize(state, epsilon, method, rng=None, *, uniforms=None):
    """AoS scalar quantization. Uniform injection is for analytic unit tests only."""
    validate_epsilon(epsilon)
    if method not in METHODS:
        raise ValueError('unsupported quantization method')
    scalars = scalar_view(state)
    grid = epsilon if method == 'sr_same_abs' else 2*epsilon
    lower, probability = sr_neighbors(scalars, grid)
    variance = None
    if method == 'nearest':
        if uniforms is not None:
            raise ValueError('nearest rounding does not consume random numbers')
        integers = np.rint(scalars/grid).astype(np.int64)
    else:
        if uniforms is None:
            if rng is None:
                raise ValueError('stochastic rounding needs a generator')
            draws = rng.random(scalars.size)  # distinct draw for each real/imag scalar
        else:
            draws = np.asarray(uniforms, dtype=np.float64)
            if draws.shape != scalars.shape or not np.isfinite(draws).all() or \
                    np.any(draws < 0) or np.any(draws >= 1):
                raise ValueError('uniforms must have the scalar shape and lie in [0,1)')
        integers = (lower + (draws < probability)).astype(np.int64)
        variance = grid*grid*probability*(1-probability)
    reconstructed64 = integers.astype(np.float64)*grid
    scalar_type = np.float32 if state.dtype == np.complex64 else np.float64
    reconstructed = reconstructed64.astype(scalar_type)
    # A valid diagnostic point must not acquire an unmodelled endpoint-cast bias.
    if not np.array_equal(reconstructed.astype(np.float64), reconstructed64):
        raise ValueError('quantized endpoint is not exactly representable in the lane')
    output = reconstructed.view(state.dtype)
    max_abs = float(np.max(np.abs(reconstructed.astype(np.float64)-scalars)))
    nominal_abs = epsilon if method != 'sr_same_grid' else 2*epsilon
    if max_abs > nominal_abs:
        raise ArithmeticError('quantizer exceeded its declared scalar ABS bound')
    info = dict(grid=grid, nominal_scalar_abs_bound=nominal_abs,
                actual_max_scalar_abs=max_abs, integer_proxy=integer_proxy(integers),
                aligned_scalar_fraction=float(np.mean(probability == 0)),
                ideal_conditional_defect_l2_sq=(float(variance.sum())
                                               if variance is not None else None),
                ideal_conditional_mean_is_zero=(method != 'nearest'))
    return output, info, variance


def error_terms(reference, before, after):
    """Direct oracle quantities; old error has ALREADY propagated through gates."""
    ref = reference.astype(np.complex128)
    x, y = before.astype(np.complex128), after.astype(np.complex128)
    old, defect = x-ref, y-x
    old2 = float(np.vdot(old, old).real)
    defect2 = float(np.vdot(defect, defect).real)
    post = y-ref
    post2 = float(np.vdot(post, post).real)
    inner = np.vdot(old, defect)
    cross = float(2*inner.real)
    denominator = math.sqrt(old2*defect2)
    return dict(pre_error_l2_sq=old2, defect_l2_sq=defect2,
                post_error_l2_sq=post2, cross_term=cross,
                error_defect_inner_real=float(inner.real),
                error_defect_inner_imag=float(inner.imag),
                real_cosine=(float(inner.real/denominator) if denominator else None),
                identity_residual=post2-(old2+defect2+cross))


def validate_scope(case_key, qubits):
    if case_key not in CASES or qubits != 12:
        raise ValueError('diagnostic scope is the four explicitly allowed 12-qubit circuits')


def run_trajectory(case_key, case, lane, method='raw', epsilon=0., seed_words=None):
    validate_scope(case_key, case['qubits'])
    if lane not in LANES or method not in ('raw',)+METHODS:
        raise ValueError('unsupported lane or method')
    if len(case['chunks']) != case['stages'] or len(case['references']) != case['stages']:
        raise ValueError('incomplete research cuts or reference snapshots')
    if method != 'raw':
        validate_epsilon(epsilon)
    dtype = np.complex64 if lane == 'fp32' else np.complex128
    state = np.zeros(1 << case['qubits'], dtype=dtype)
    state[0] = 1
    indices = np.arange(state.size)
    stochastic = method.startswith('sr_')
    if stochastic and seed_words is None:
        raise ValueError('stochastic trajectory needs explicit seed words')
    rng = (np.random.Generator(np.random.Philox(np.random.SeedSequence(seed_words)))
           if stochastic else None)
    total_angle = total_angle2 = total_log_norm = 0.
    sum_defect2 = sum_cross = sum_gate_change = previous_error2 = 0.
    trace = []
    started = time.perf_counter()
    for stage, (chunk, reference) in enumerate(zip(case['chunks'], case['references'])):
        for gate in chunk:
            if lane == 'fp32':
                d4.candidate_gate(state, gate, indices)
            else:
                # FP64 control lane, not mathematically exact gates; this lane
                # intentionally shares the tensor implementation with reference.
                d4.reference_gate(state, gate, case['qubits'])
        if method == 'raw':
            output, quantization, variance = state.copy(), None, None
        else:
            output, quantization, variance = quantize(state, epsilon, method, rng)
        terms = error_terms(reference, state, output)
        local = d4.measure(state, output)
        actual = d4.measure(reference, output)
        total_angle += local['angle']
        total_angle2 += local['angle']**2
        total_log_norm += local['log_norm']
        gate_change = terms['pre_error_l2_sq']-previous_error2
        sum_gate_change += gate_change
        sum_defect2 += terms['defect_l2_sq']
        sum_cross += terms['cross_term']
        ideal_cross_variance = None
        ideal_radial_variance = None
        if variance is not None:
            old_scalar = scalar_view(state.astype(np.complex128)-reference)
            current_scalar = scalar_view(state)
            ideal_cross_variance = float(4*np.dot(old_scalar*old_scalar, variance))
            ideal_radial_variance = float(4*np.dot(current_scalar*current_scalar, variance))
        g2, o, refnorm = (actual['overlap_squared'], actual['output_norm'],
                         actual['input_norm'])
        trace.append(dict(stage=stage, epsilon=epsilon, **terms,
                          local_alpha=local['angle'], local_log_norm=local['log_norm'],
                          sum_alpha=total_angle, sum_alpha2=total_angle2,
                          sum_log_norm=total_log_norm,
                          effective_angle=actual['angle'], O=o, reference_norm=refnorm,
                          G2=g2, H=1-abs(1-g2),
                          normalized_F_diagnostic=g2/(o*refnorm),
                          gate_error_energy_change=gate_change,
                          gate_error_energy_delta=gate_change,
                          sum_gate_error_energy_change=sum_gate_change,
                          sum_defect_l2_sq=sum_defect2, sum_cross_term=sum_cross,
                          cumulative_identity_residual=terms['post_error_l2_sq']-
                              (sum_defect2+sum_cross+sum_gate_change),
                          ideal_conditional_cross_mean=(0. if stochastic else None),
                          ideal_conditional_cross_variance=ideal_cross_variance,
                          ideal_expected_cross_std=(math.sqrt(ideal_cross_variance)
                                                    if ideal_cross_variance is not None else None),
                          ideal_conditional_radial_cross_variance=ideal_radial_variance,
                          ideal_conditional_norm_increment_mean=(
                              float(variance.sum()) if variance is not None else None),
                          quantization_proxy=quantization))
        previous_error2 = terms['post_error_l2_sq']
        state = output
    if not trace:
        raise ValueError('trajectory needs at least one research cut')
    return dict(case_key=case_key, case=case['case'], family=case['family'],
                qubits=case['qubits'], qasm_sha256=case['qasm_sha256'],
                lane=lane, method=method, epsilon=epsilon,
                seed_words=seed_words if stochastic else None,
                stages=len(trace), retry_count=0, norm_correction=False,
                elapsed_cpu_seconds=time.perf_counter()-started,
                elapsed_meaning='offline oracle CPU wall time, not codec or simulator time',
                trace=trace, final=trace[-1])


def summaries(records):
    groups = {}
    for record in records:
        key = (record['case_key'], record['lane'], record['method'], record['epsilon'])
        groups.setdefault(key, []).append(record)
    result = []
    for (case_key, lane, method, epsilon), rows in groups.items():
        final = [r['final'] for r in rows]
        entry = dict(case_key=case_key, lane=lane, method=method, epsilon=epsilon,
                     trajectories=len(rows), H_below_0999=sum(r['H'] < .999 for r in final),
                     H_min=min(r['H'] for r in final),
                     max_identity_residual=max(abs(s['identity_residual'])
                                               for r in rows for s in r['trace']))
        for field in ('H', 'normalized_F_diagnostic', 'O', 'post_error_l2_sq',
                      'effective_angle', 'sum_alpha', 'sum_alpha2', 'sum_log_norm',
                      'sum_defect_l2_sq', 'sum_cross_term', 'sum_gate_error_energy_change'):
            values = np.array([r[field] for r in final])
            entry[field+'_mean'] = float(values.mean())
            entry[field+'_std'] = float(values.std(ddof=1)) if len(values) > 1 else None
        proxy = [r['quantization_proxy'] for r in final]
        entry['final_mean_integer_bits_proxy'] = (
            float(np.mean([p['integer_proxy']['mean_integer_bits'] for p in proxy]))
            if all(p is not None for p in proxy) else None)
        result.append(entry)
    return result


def build_plan(args):
    if not 1 <= args.seeds <= 256 or not 1 <= args.stages <= 64 or \
            not 0 <= args.seed_base < 2**32:
        raise ValueError('seeds must be 1..256, stages 1..64, seed-base a uint32')
    for epsilon in args.epsilons:
        validate_epsilon(epsilon)
    if any(lane not in LANES for lane in args.lanes) or \
            any(method not in METHODS for method in args.methods):
        raise ValueError('unsupported lane or method')
    for values in (args.cases, args.lanes, args.methods, args.epsilons):
        if not values or len(values) != len(set(values)):
            raise ValueError('configuration lists must be nonempty and distinct')
    identities = []
    for key in args.cases:
        if key not in CASES:
            raise ValueError('unauthorized case')
        family, name = CASES[key]
        path = d4.CORPUS/name/'circuit.qasm'
        n, gates = d4.read_circuit(path)
        validate_scope(key, n)
        if len(gates) < args.stages:
            raise ValueError('fewer gates than requested research cuts')
        identities.append(dict(key=key, family=family, case=name, qubits=n,
                               gates=len(gates), qasm_path=str(path),
                               qasm_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    trajectory_count = len(args.cases)*len(args.lanes)*(
        1 + len(args.epsilons)*sum(args.seeds if m.startswith('sr_') else 1
                                  for m in args.methods))
    return dict(schema=1, status='PLANNED', cases=identities, lanes=args.lanes,
                methods=args.methods, epsilons=args.epsilons,
                seeds_per_stochastic_point=args.seeds, seed_base=args.seed_base,
                research_cuts=args.stages, trajectories=trajectory_count,
                native_planner=False, native_pfpl=False, backend='CPU only',
                layout='AoS interleaved real and imaginary scalars',
                rng='NumPy Philox with distinct SeedSequence entropy per trajectory',
                randomness_boundary='finite pseudorandom draws; independence and zero bias not formally proved',
                gate_lanes={'fp32': 'existing candidate_gate complex64 flat indexing',
                            'fp64': 'reference_gate complex128 tensor control, not exact arithmetic'},
                reference='full FP64 tensor state at research cuts; offline oracle only',
                arithmetic_proof=False, raw_H='1 - abs(abs(vdot(reference,candidate))**2 - 1)',
                norm_normalization=False, adaptive_epsilon=False, retry=False,
                bit_width_boundary='integer proxy only; no packet sizes or compression ratios',
                comparison={'nearest': 'grid 2 epsilon; scalar ABS at most epsilon',
                            'sr_same_grid': 'grid 2 epsilon; scalar ABS at most 2 epsilon',
                            'sr_same_abs': 'grid epsilon; scalar ABS at most epsilon'},
                source_sha256={str(p.relative_to(d4.REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [Path(__file__).resolve(), Path(d4.__file__).resolve()]},
                numpy_version=np.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', type=int, default=16)
    parser.add_argument('--seed-base', type=int, default=20261029)
    parser.add_argument('--stages', type=int, default=12)
    parser.add_argument('--epsilons', type=float, nargs='+', default=list(DEFAULT_EPSILONS))
    parser.add_argument('--lanes', choices=LANES, nargs='+', default=['fp32'])
    parser.add_argument('--cases', choices=tuple(CASES), nargs='+', default=list(CASES))
    parser.add_argument('--methods', choices=METHODS, nargs='+', default=list(METHODS))
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    plan = build_plan(args)
    if args.out.exists():
        raise FileExistsError('choose a new output directory; prior research evidence is not overwritten')
    args.out.mkdir(parents=True)
    (args.out/'manifest.json').write_text(json.dumps(plan, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='PLANNED', trajectories=plan['trajectories'],
                          out=str(args.out)), allow_nan=False), flush=True)
    if args.plan_only:
        return
    records = []
    with (args.out/'trajectories.jsonl').open('w') as log:
        for case_key in args.cases:
            family, name = CASES[case_key]
            prepared = d4.prepare_case(family, name, args.stages)
            case_index = tuple(CASES).index(case_key)
            for lane in args.lanes:
                configurations = [('raw', 0., None)]
                for epsilon in args.epsilons:
                    exponent = math.frexp(epsilon)[1]
                    for method in args.methods:
                        count = args.seeds if method.startswith('sr_') else 1
                        for sample in range(count):
                            entropy = [args.seed_base, case_index, LANES.index(lane),
                                       exponent+1024, METHODS.index(method), sample]
                            configurations.append((method, epsilon, entropy))
                for method, epsilon, entropy in configurations:
                    record = run_trajectory(case_key, prepared, lane, method, epsilon, entropy)
                    log.write(json.dumps(record, allow_nan=False)+'\n')
                    log.flush()
                    records.append(record)
                print(json.dumps(dict(case=case_key, lane=lane, completed=len(records)),
                                 allow_nan=False), flush=True)
    summary = dict(status='COMPLETE', trajectories=len(records),
                   scope='offline four-circuit 12-qubit CPU research cuts; no BV or 30bit',
                   probability_certificate=False, results=summaries(records))
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status='COMPLETE', trajectories=len(records), out=str(args.out))), flush=True)


if __name__ == '__main__':
    main()
