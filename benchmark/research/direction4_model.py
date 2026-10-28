#!/usr/bin/env python3
"""Offline direction-4 research. No production integration or PFPL bitstream.

Deterministic nearest-grid quantization, FP32 candidate gates, independent FP64
tensor reference. All variants of one QASM stay in the same validation group.
The fitted angle model and its empirical margin are predictions, not certificates.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CORPUS = Path('/workspace/Quantum_Circuits_DCU_20261028/dataset/circuits')


def numeric_angle(text):
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            return node.value
        if isinstance(node,ast.Name) and node.id=='pi':
            return math.pi
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return visit(node.operand)*(1 if isinstance(node.op,ast.UAdd) else -1)
        if isinstance(node,ast.BinOp):
            a,b=visit(node.left),visit(node.right)
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            if isinstance(node.op,ast.Div):return a/b
        raise ValueError(f'unsupported angle expression: {text}')
    return float(visit(ast.parse(text,mode='eval').body))


def read_circuit(path):
    n = None
    gates = []
    for number, source in enumerate(Path(path).read_text().splitlines(), 1):
        line = source.split('//', 1)[0].strip()
        if not line or line.startswith(('OPENQASM ', 'include ', 'barrier ')):
            continue
        match = re.fullmatch(r'qreg q\[(\d+)\];', line)
        if match:
            n = int(match[1])
            continue
        match = re.fullmatch(r'(h|x|rx|ry|rz|u1|cx)(?:\(([^()]*)\))? (.+);', line)
        if not match:
            raise ValueError(f'unsupported QASM at {path}:{number}: {line}')
        name, angle, operands = match.groups()
        qubits = [int(x) for x in re.findall(r'q\[(\d+)\]', operands)]
        if len(qubits) != (2 if name == 'cx' else 1):
            raise ValueError(f'invalid operands: {line}')
        gates.append((name, numeric_angle(angle) if angle else 0.0, qubits))
    if n is None or any(q >= n for _, _, qs in gates for q in qs):
        raise ValueError('missing qreg or out-of-range qubit')
    return n, gates


def matrix(name, angle):
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    if name == 'h':
        return np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
    if name == 'x':
        return np.array([[0, 1], [1, 0]], complex)
    if name == 'rx':
        return np.array([[c, -1j*s], [-1j*s, c]], complex)
    if name == 'ry':
        return np.array([[c, -s], [s, c]], complex)
    if name == 'rz':
        return np.diag([np.exp(-0.5j*angle), np.exp(0.5j*angle)])
    if name == 'u1':
        return np.diag([1, np.exp(1j*angle)])
    raise ValueError(name)


def reference_gate(state, gate, n):
    """FP64 tensor-axis implementation, separate from candidate flat indexing."""
    name, angle, qs = gate
    tensor = state.reshape((2,) * n)
    if name == 'cx':
        lo, hi = [slice(None)] * n, [slice(None)] * n
        lo[n-1-qs[0]] = hi[n-1-qs[0]] = 1
        lo[n-1-qs[1]], hi[n-1-qs[1]] = 0, 1
        tensor[tuple(lo)], tensor[tuple(hi)] = tensor[tuple(hi)].copy(), tensor[tuple(lo)].copy()
    else:
        axis = n-1-qs[0]
        moved = np.moveaxis(tensor, axis, 0)
        updated = np.tensordot(matrix(name, angle), moved, axes=([1], [0]))
        state[:] = np.moveaxis(updated, 0, axis).reshape(-1)


def candidate_gate(state, gate, indices):
    name, angle, qs = gate
    target = qs[-1]
    lo = indices[(indices & (1 << target)) == 0]
    if name == 'cx':
        lo = lo[(lo & (1 << qs[0])) != 0]
        hi = lo | (1 << target)
        state[lo], state[hi] = state[hi].copy(), state[lo].copy()
    else:
        hi = lo | (1 << target)
        a, b = state[lo].copy(), state[hi].copy()
        m = matrix(name, angle).astype(np.complex64)
        state[lo] = m[0, 0]*a + m[0, 1]*b
        state[hi] = m[1, 0]*a + m[1, 1]*b


def measure(input_state, output_state):
    u, v = input_state.astype(np.complex128), output_state.astype(np.complex128)
    n, o = float(np.vdot(u, u).real), float(np.vdot(v, v).real)
    if n <= 0 or o <= 0:
        raise ValueError('zero norm: quantization destroyed the state')
    dot = np.vdot(u, v)
    residual = v - (dot/n)*u
    alpha = math.asin(min(1.0, math.sqrt(float(np.vdot(residual, residual).real)/o)))
    return dict(angle=alpha, log_norm=math.log(o/n), input_norm=n,
                output_norm=o, overlap_squared=float(abs(dot)**2),
                relative_l2=float(np.linalg.norm(v-u))/math.sqrt(n))


def quantize(state, epsilon):
    """Nearest-grid mathematical proxy, NOT the production PFPL quantizer."""
    if epsilon == 0:
        return state.copy(), None
    if epsilon < 0 or not math.isfinite(epsilon):
        raise ValueError('invalid epsilon')
    scalars = state.view(np.float32).astype(np.float64)
    integers = np.rint(scalars/(2*epsilon)).astype(np.int64)
    restored = (integers * (2*epsilon)).astype(np.float32).view(np.complex64)
    zigzag = np.where(integers >= 0, 2*integers, -2*integers-1)
    widths = np.where(zigzag == 0, 0.0, np.floor(np.log2(np.maximum(zigzag, 1)))+1)
    return restored, dict(mean_integer_bits=float(widths.mean()),
                          nonzero_fraction=float(np.count_nonzero(integers)/integers.size))


def angle_squared(a, q, model):
    return max(0.0, model['margin']*(model['c']*q + model['rho']*max(0.0, a*a-q)))


def propose_next(a, q, log_norm, last_alpha, last_log_norm, epsilon,
                 remaining, target, model):
    """One O(1)-storage proposal using remaining stages; no reference input.

    Sixteen scalar bisection steps. The last angle/norm slopes forecast the
    remaining stages; changed gates or quantization thresholds can invalidate it.
    This function never grants acceptance or a deterministic certificate.
    """
    if remaining <= 0:
        return 0.0
    if not (0 < target < 1) or epsilon < 0:
        raise ValueError('invalid target or epsilon')
    def feasible(scale):
        predicted_alpha = last_alpha * scale
        aa = a + remaining*predicted_alpha
        qq = q + remaining*predicted_alpha*predicted_alpha
        theta = math.sqrt(angle_squared(aa, qq, model))
        lower = log_norm + remaining*min(0.0, last_log_norm)*scale
        upper = log_norm + remaining*max(0.0, last_log_norm)*scale
        return (theta < math.pi/2 and
                lower + 2*math.log(math.cos(theta)) >= math.log(target) and
                upper <= math.log(2-target))
    if not feasible(0):
        return 0.0
    lo, hi = 0.0, 2.0  # fixed growth cap; internal policy, not a user knob
    for _ in range(16):
        mid = (lo+hi)/2
        if feasible(mid):
            lo = mid
        else:
            hi = mid
    return epsilon*lo


def fit_model(rows):
    usable = [r for r in rows if r['sum_alpha2'] > 1e-20]
    if not usable:
        return dict(c=1.0, rho=1.0, margin=1.0)
    counts = Counter(r['case'] for r in usable)
    w = np.array([1/counts[r['case']] for r in usable])
    x = np.array([max(0.0, r['sum_alpha']**2/r['sum_alpha2']-1) for r in usable])
    y = np.array([r['effective_angle']**2/r['sum_alpha2'] for r in usable])
    best = None
    for rho in np.linspace(0, 1, 1001):
        c = float(np.clip(np.average(y-rho*x, weights=w), 0.0, 4.0))
        score = float(np.average((y-c-rho*x)**2, weights=w))
        if best is None or score < best[0]:
            best = score, c, float(rho)
    model = dict(c=best[1], rho=best[2], margin=1.0)
    ratios = {}
    for r in usable:
        pred = angle_squared(r['sum_alpha'], r['sum_alpha2'], model)
        ratio = r['effective_angle']**2/max(pred, 1e-30)
        ratios[r['case']] = max(ratios.get(r['case'], 0.0), ratio)
    # Empirical 95th percentile across circuits. This is NOT a confidence bound.
    model['margin'] = max(1.0, float(np.quantile(list(ratios.values()), .95)))
    return model


def select_cases():
    cases = []
    for p in [1, 2]:
        for seed in [11, 29, 47]:
            cases.append(('QAOA', f'qaoa_regular3_n12_p{p}_s{seed}'))
    for kind in ['su2', 'real_amp']:
        for repeats in [1,3]:
            for seed in [11,29,47]:
                family = 'VQE_SU2' if kind=='su2' else 'VQE_RealAmp'
                cases.append((family, f'vqe_scaling_vqe_{kind}_n12_r{repeats}_s{seed}'))
    for direction in ['forward', 'inverse']:
        for state in ['product_seed11', 'ghz', 'basis_seed11']:
            cases.append(('QFT', f'qft_exact_{direction}_{state}_n12'))
    return cases


def prepare_case(family, name, stages):
    path = CORPUS/name/'circuit.qasm'
    n, gates = read_circuit(path)
    boundaries = np.linspace(0, len(gates), stages+1, dtype=int).tolist()
    chunks = [gates[a:b] for a,b in zip(boundaries, boundaries[1:]) if b > a]
    reference = np.zeros(1 << n, np.complex128)
    reference[0] = 1
    snapshots = []
    for chunk in chunks:
        for gate in chunk:
            reference_gate(reference, gate, n)
        snapshots.append(reference.copy())
    return dict(family=family, case=name, qubits=n, stages=len(chunks), chunks=chunks,
                references=snapshots, qasm_path=str(path),
                stage_spans=list(zip(boundaries,boundaries[1:])),
                qasm_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def rollout(case, relative_epsilon=None, model=None, target=.999):
    n, stages = case['qubits'], case['stages']
    state = np.zeros(1 << n, np.complex64)
    state[0] = 1
    indices = np.arange(state.size)
    epsilon = ((relative_epsilon if relative_epsilon is not None else
                .5*math.sqrt(1-target)/stages)/math.sqrt(2*state.size))
    a = q = log_norm = 0.0
    trace = []
    for k, (chunk, ref) in enumerate(zip(case['chunks'], case['references'])):
        for gate in chunk:
            candidate_gate(state, gate, indices)
        restored, bits = quantize(state, epsilon)
        quality = measure(state, restored)
        a += quality['angle']
        q += quality['angle']**2
        log_norm += quality['log_norm']
        state = restored
        actual = measure(ref, state)
        h = 1-abs(1-actual['overlap_squared'])
        trace.append(dict(stage=k, epsilon=epsilon, **quality, sum_alpha=a,
                          sum_alpha2=q, sum_log_norm=log_norm,
                          effective_angle=actual['angle'], H=h,
                          G2=actual['overlap_squared'], O=actual['output_norm'],
                          reference_norm=actual['input_norm'],
                          actual_l2=actual['relative_l2'], quantization_proxy=bits))
        if model is not None and k+1 < stages:
            epsilon = propose_next(a, q, log_norm, quality['angle'],
                                   quality['log_norm'], epsilon, stages-k-1,
                                   target, model)
    end = trace[-1]
    return dict(case=case['case'], family=case['family'], qubits=n, stages=stages,
                qasm_sha256=case['qasm_sha256'], relative_epsilon=relative_epsilon,
                target=target, model=model, **{k:end[k] for k in
                ['sum_alpha','sum_alpha2','sum_log_norm','effective_angle','H','G2','O',
                 'reference_norm','actual_l2','quantization_proxy']},
                final_epsilon=end['epsilon'], trace=trace)


def audit_existing():
    roots = [REPO, Path('/workspace/CompQSim-fidelity-abs'),
             Path('/workspace/CompQSim-fidelity-search'), Path('/workspace/CompQSim-fidelity-aos')]
    rows, seen, duplicate = [], set(), 0
    for root in roots:
        for directory in sorted((root/'build').glob('*')):
            if 'fidelity' not in directory.name and 'adaptive' not in directory.name:
                continue
            for path in sorted((directory/'records').glob('*.json')):
                d = json.loads(path.read_text())
                record = d.get('runner_record', {})
                trials = record.get('stats', {}).get('compression_trials', [])
                accepted = [t for t in trials if t.get('accepted')]
                verify = record.get('verification', {})
                if not accepted or verify.get('H') is None:
                    continue
                config = record.get('config', {})
                key = json.dumps([record.get('source', {}).get('qasm_sha256'), config,
                                  [(t['angle'],t['log_norm']) for t in accepted], verify['H']],sort_keys=True)
                duplicate += key in seen
                seen.add(key)
                rows.append(dict(path=str(path), case=d.get('case'), family=d.get('family'),
                                 stages=len(accepted), H=verify['H'],
                                 sum_alpha=sum(t['angle'] for t in accepted),
                                 sum_alpha2=sum(t['angle']**2 for t in accepted),
                                 sum_log_norm=sum(t['log_norm'] for t in accepted),
                                 verification_keys=sorted(verify)))
    return dict(records=len(rows), duplicate_config_records=duplicate,
                unique_cases=len({r['case'] for r in rows}), rows=rows,
                missing=['independent final output norm O','independent overlap squared G2',
                         'independent reference norm','independent effective angle at checkpoints'],
                eligible_as_independent_angle_labels=False,
                reason='H alone is ambiguous; exp(sum_log_norm) is not an independently measured output norm')


def summarize_predictions(rows):
    result = {}
    for model_name in ['conservative','rss','learned','learned_margin']:
        actual = np.array([r['actual_theta'] for r in rows])
        prediction = np.array([r[model_name] for r in rows])
        actual_h = np.array([r['actual_H'] for r in rows])
        predicted_h = np.array([r[model_name+'_H'] for r in rows])
        result[model_name] = dict(samples=len(rows),
            angle_rmse=float(np.sqrt(np.mean((actual-prediction)**2))),
            angle_underprediction_rate=float(np.mean(actual > prediction+1e-10)),
            worst_angle_underprediction=float(np.max(actual-prediction)),
            H_mae=float(np.mean(abs(actual_h-predicted_h))),
            false_H_pass_rate=float(np.mean((predicted_h >= .999)&(actual_h < .999))))
    return result


def validate(rows, group_key):
    predictions, fitted = [], {}
    for group in sorted({r[group_key] for r in rows}):
        train = [r for r in rows if r[group_key] != group]
        test = [r for r in rows if r[group_key] == group]
        assert not ({r['case'] for r in train} & {r['case'] for r in test})
        assert not ({r['qasm_sha256'] for r in train} & {r['qasm_sha256'] for r in test})
        model = fit_model(train)
        fitted[group] = model
        for r in test:
            item = dict(case=r['case'], family=r['family'], stages=r['stages'],
                        relative_epsilon=r['relative_epsilon'], actual_theta=r['effective_angle'],
                        actual_H=r['H'], fold=group)
            for name, mm in [('conservative',dict(c=1,rho=1,margin=1)),
                             ('rss',dict(c=1,rho=0,margin=1)),
                             ('learned',dict(model,margin=1)),('learned_margin',model)]:
                theta = math.sqrt(angle_squared(r['sum_alpha'],r['sum_alpha2'],mm))
                item[name] = theta
                norm = math.exp(r['sum_log_norm'])
                item[name+'_H'] = min(norm*math.cos(min(theta,math.pi/2))**2, 2-norm)
            predictions.append(item)
    return dict(summary=summarize_predictions(predictions), models=fitted, predictions=predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=REPO/'build/research-directions/direction4/attempt-no-bv-01')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'circuits').mkdir(exist_ok=True)
    started = time.perf_counter()
    audit = audit_existing()
    (args.out/'production-log-audit.json').write_text(json.dumps(audit,indent=2))
    prepared, data, manifest, gate_only = {}, [], [], []
    for family, name in select_cases():
        (args.out/'circuits'/f'{name}.qasm').write_bytes((CORPUS/name/'circuit.qasm').read_bytes())
        for stages in [6,12]:
            case = prepare_case(family,name,stages)
            prepared[(name,stages)] = case
            manifest.append({k:case[k] for k in ['case','family','qubits','stages',
                                               'qasm_sha256','qasm_path','stage_spans']})
            for tolerance in [.001,.004,.016]:
                data.append(rollout(case,relative_epsilon=tolerance))
        gate_only.append(rollout(case,relative_epsilon=0))
    (args.out/'training-trajectories.json').write_text(json.dumps(data))
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (args.out/'gate-only.json').write_text(json.dumps(gate_only))
    cv_case, cv_family = validate(data,'case'), validate(data,'family')
    (args.out/'leave-one-circuit-out.json').write_text(json.dumps(cv_case,indent=2))
    (args.out/'leave-one-family-out.json').write_text(json.dumps(cv_family,indent=2))
    policy_runs = []
    for family,name in select_cases():
        model = cv_family['models'][family]
        for policy,mm in [('conservative',dict(c=1,rho=1,margin=1)),
                          ('rss',dict(c=1,rho=0,margin=1)),
                          ('learned',dict(model,margin=1)),('learned_margin',model)]:
            row = rollout(prepared[(name,12)],model=mm)
            row['policy'] = policy
            policy_runs.append(row)
    (args.out/'heldout-policy-rollouts.json').write_text(json.dumps(policy_runs))
    policy_summary = {}
    for policy in ['conservative','rss','learned','learned_margin']:
        points = [r for r in policy_runs if r['policy']==policy]
        policy_summary[policy] = dict(cases=len(points),
            H_failures=sum(r['H']<.999 for r in points), min_H=min(r['H'] for r in points),
            max_norm_deviation=max(abs(r['O']-1) for r in points),
            mean_final_integer_bits=float(np.mean([r['quantization_proxy']['mean_integer_bits']
                if r['quantization_proxy'] else 32.0 for r in points])),
            median_final_epsilon=float(np.median([r['final_epsilon'] for r in points])))
    frozen = fit_model(data)
    n_inference = 20000
    tick = time.perf_counter()
    for _ in range(n_inference):
        propose_next(.005,.000005,0,.001,1e-7,1e-5,6,.999,frozen)
    inference_us = (time.perf_counter()-tick)*1e6/n_inference
    summary = dict(schema='compqsim.direction4.research/1', status='CPU_RESEARCH_ONLY',
        production_source='5ee250ebd2c40f4fd35543010e2a63492717b99c',
        cases=len(select_cases()), training_trajectories=len(data),
        gate_only_max_L2=max(r['actual_l2'] for r in gate_only),
        leave_one_circuit_out=cv_case['summary'], leave_one_family_out=cv_family['summary'],
        policy_rollouts=policy_summary, frozen_candidate_model=frozen,
        python_proposal_mean_us=inference_us, inference_iterations=n_inference,
        elapsed_s=time.perf_counter()-started,
        environment=dict(python=sys.version,numpy=np.__version__,
                         cpu_affinity=sorted(os.sched_getaffinity(0)),
                         OPENBLAS_NUM_THREADS=os.environ.get('OPENBLAS_NUM_THREADS'),
                         OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS')),
        scope='QAOA, QFT, VQE_SU2 and VQE_RealAmp; BV excluded',
        limitations=['12q CPU-only; no production native planner or codec execution',
            'nearest-grid quantizer proxy is not bit-identical PFPL',
            'integer bit widths are compression proxies, not serialized bytes or compression ratios',
            'no GPU or end-to-end speedup was measured',
            'model and empirical margin are predictions, not deterministic/probabilistic certificates',
            'all policy proposals commit once without retries; heldout failures are retained',
            'stage cuts are explicit research cuts, not production planner modifications'])
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
