#!/usr/bin/env python3
"""CPU-only low-rank error-certificate experiment; never calls a GPU codec.

Runtime tracker: E_hat = L @ R.T and ||E-E_hat||_F <= radius.
The complete error/reference is used only by the offline audit in run_case().
Each cross-cut CX doubles rank before a small-core QR/SVD truncation. Every
discarded tail is added to radius. Local quantization defects are fitted by
three row-streaming passes, without a persistent dense defect/reference.

The certificate is an exact-arithmetic theorem, checked here with complex128
arithmetic and explicit numerical cushions; this is not interval arithmetic
or a formal floating-point proof. CPU timing is not a DCU speed prediction.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np

EPS = np.finfo(np.float64).eps
CORPUS = Path('/workspace/Quantum_Circuits_DCU_20261028/dataset/circuits')
CASES = ('qaoa_regular3_n12_p2_s29', 'vqe_scaling_vqe_su2_n12_r3_s29',
         'vqe_scaling_vqe_real_amp_n12_r3_s29')


def read_qasm(path):
    n = None
    gates = []
    for line in path.read_text().splitlines():
        line = line.split('//')[0].strip()
        if not line or line.startswith(('OPENQASM', 'include', 'barrier')):
            continue
        match = re.fullmatch(r'qreg q\[(\d+)\];', line)
        if match:
            n = int(match[1])
            continue
        match = re.fullmatch(r'(h|x|rx|ry|rz)(?:\(([-+0-9.eE]+)\))? q\[(\d+)\];', line)
        if match:
            gates.append((match[1], int(match[3]), float(match[2] or 0)))
            continue
        match = re.fullmatch(r'cx q\[(\d+)\],q\[(\d+)\];', line)
        if match:
            gates.append(('cx', int(match[1]), int(match[2])))
            continue
        raise ValueError(f'Unsupported QASM statement: {line}')
    if n is None or n % 2:
        raise ValueError('An even qubit count is required by this experiment')
    return n, gates


def one_matrix(name, theta=0):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return {
        'h': np.array([[1, 1], [1, -1]]) / math.sqrt(2),
        'x': np.array([[0, 1], [1, 0]]),
        'rx': np.array([[c, -1j*s], [-1j*s, c]]),
        'ry': np.array([[c, -s], [s, c]]),
        'rz': np.diag([np.exp(-.5j*theta), np.exp(.5j*theta)]),
    }[name].astype(np.complex128)


def apply_columns(a, gate):
    """Apply a gate independently to columns; index bit q means 2**q."""
    name, q, arg = gate
    idx = np.arange(a.shape[0])
    if name == 'cx':
        selected = idx[((idx >> q) & 1 == 1) & ((idx >> arg) & 1 == 0)]
        other = selected ^ (1 << arg)
        a[selected], a[other] = a[other].copy(), a[selected].copy()
    else:
        selected = idx[(idx >> q) & 1 == 0]
        other = selected ^ (1 << q)
        u = one_matrix(name, arg)
        x, y = a[selected].copy(), a[other].copy()
        a[selected] = u[0, 0]*x + u[0, 1]*y
        a[other] = u[1, 0]*x + u[1, 1]*y


def quantize_components(x, eb):
    """PFPL ABS float32 quantization model, including FP32 conversion.

    Corresponds to f32_abs_comp_gpu.cu roundf/recon/maxbin/error guard.
    Inputs here stay far below any amplitude escape threshold. This does not
    execute PFPL entropy coding and makes no compressed-byte claim.
    """
    original = x.astype(np.float32)
    bound = np.float32(eb)
    scaled = original * np.float32(.5 / bound)
    bins = np.copysign(np.floor(np.abs(scaled).astype(np.float64) + .5), scaled)
    reconstructed = bins.astype(np.float32) * np.float32(2 * bound)
    escape = (np.abs(bins) >= 2**22) | (np.abs(original-reconstructed) > bound)
    return np.where(escape, original, reconstructed).astype(np.float64)


def quantize_row(x, eb):
    return quantize_components(x.real, eb) + 1j*quantize_components(x.imag, eb)


def numerical_cushion(scale, length):
    # A declared engineering cushion; not a substitute for interval analysis.
    return 128 * EPS * max(1, length) * max(float(scale), 1e-30)


class Tracker:
    def __init__(self, n, rank, seed=99):
        self.n, self.rank = n, rank
        self.side = 1 << (n//2)
        self.left = np.empty((self.side, 0), dtype=np.complex128)
        self.right = self.left.copy()
        self.radius = 0.
        self.gate_tail = 0.
        self.injection_tail = 0.
        self.fit_tail = 0.
        self.fp_cushion = 0.
        self.max_expanded_rank = 0
        rng = np.random.default_rng(seed)
        omega = rng.normal(size=(self.side, rank)) + 1j*rng.normal(size=(self.side, rank))
        self.omega = np.linalg.qr(omega, mode='reduced')[0]

    def model_norm(self):
        if not self.left.shape[1]:
            return 0.
        # ||L R^T||_F^2 = sum((L* L) elementwise (R* R)).
        return math.sqrt(max(0., float(np.sum((self.left.conj().T @ self.left) *
                                               (self.right.conj().T @ self.right)).real)))

    def truncate(self, left, right):
        self.max_expanded_rank = max(self.max_expanded_rank, left.shape[1])
        ql, rl = np.linalg.qr(left, mode='reduced')
        qr, rr = np.linalg.qr(right, mode='reduced')
        core = rl @ rr.T
        u, s, vh = np.linalg.svd(core, full_matrices=False)
        keep = min(self.rank, len(s))
        new_left = ql @ (u[:, :keep] * s[:keep])
        new_right = qr @ vh[:keep].T
        # Account for the actual small-core residual and measured QR defects,
        # rather than using discarded singular values alone. The final cushion
        # still is an engineering roundoff allowance, not interval certification.
        core_error = np.linalg.norm(core - (u[:, :keep]*s[:keep]) @ vh[:keep])
        ql_norm = math.sqrt(1+float(np.linalg.norm(ql.conj().T @ ql-np.eye(ql.shape[1]))))
        qr_norm = math.sqrt(1+float(np.linalg.norm(qr.conj().T @ qr-np.eye(qr.shape[1]))))
        left_qr_error = np.linalg.norm(left-ql @ rl)
        right_qr_error = np.linalg.norm(right-qr @ rr)
        tail = float(core_error*ql_norm*qr_norm + left_qr_error*np.linalg.norm(right) +
                     np.linalg.norm(ql @ rl)*right_qr_error)
        cushion = numerical_cushion(np.linalg.norm(left)*np.linalg.norm(right),
                                     self.side + left.shape[1])
        self.left, self.right = new_left, new_right
        self.radius += tail + cushion
        self.fp_cushion += cushion
        return tail

    def gate(self, gate):
        if not self.left.shape[1]:
            return
        name, q, arg = gate
        half = self.n//2
        scale = np.linalg.norm(self.left)*np.linalg.norm(self.right)
        if name != 'cx' or (q < half) == (arg < half):
            target = self.right if q < half else self.left
            local = (name, q % half, arg % half if name == 'cx' else arg)
            apply_columns(target, local)
            cushion = numerical_cushion(scale, 8)
            self.radius += cushion
            self.fp_cushion += cushion
            return
        left, right = self.left, self.right
        idx = np.arange(self.side)
        if q >= half:
            mask = ((idx >> (q-half)) & 1)[:, None]
            l0, l1 = left*(1-mask), left*mask
            r0, r1 = right, right[idx ^ (1 << arg)]
        else:
            mask = ((idx >> q) & 1)[:, None]
            r0, r1 = right*(1-mask), right*mask
            l0, l1 = left, left[idx ^ (1 << (arg-half))]
        self.gate_tail += self.truncate(np.concatenate((l0, l1), axis=1),
                                       np.concatenate((r0, r1), axis=1))

    def inject(self, state, eb):
        """Three row passes; write back only after fitting and residual check."""
        matrix = state.reshape(self.side, self.side)
        y = np.empty((self.side, self.rank), dtype=np.complex128)
        for i, row in enumerate(matrix):
            delta = quantize_row(row, eb) - row
            y[i] = delta @ self.omega
        q = np.linalg.qr(y, mode='reduced')[0]
        c = np.zeros((q.shape[1], self.side), dtype=np.complex128)
        for i, row in enumerate(matrix):
            delta = quantize_row(row, eb) - row
            c += q[i].conj()[:, None] * delta[None, :]
        tail2 = norm2 = delta2 = output2 = 0.
        overlap = 0j
        for i, row in enumerate(matrix):
            output = quantize_row(row, eb)
            delta = output-row
            tail2 += float(np.vdot(delta-q[i] @ c, delta-q[i] @ c).real)
            norm2 += float(np.vdot(row, row).real)
            output2 += float(np.vdot(output, output).real)
            delta2 += float(np.vdot(delta, delta).real)
            overlap += np.vdot(row, output)
            matrix[i] = output
        tail = math.sqrt(max(0., tail2))
        self.radius += tail
        self.fit_tail += tail
        self.injection_tail += self.truncate(np.concatenate((self.left, q), axis=1),
                                             np.concatenate((self.right, c.T), axis=1))
        # residual/norm angle in production is the same projective angle.
        cosine2 = min(1., max(0., abs(overlap)**2 / (norm2*output2)))
        alpha = math.asin(math.sqrt(max(0., 1-cosine2)))
        return dict(alpha=alpha, delta_norm=math.sqrt(delta2), norm2=output2,
                    log_norm=math.log(output2/norm2), fit_tail=tail,
                    fitted_local_energy_fraction=max(0., 1-tail2/delta2) if delta2 else 1.)

    def bound_metrics(self, state, alpha_sum, triangle_radius):
        norm2 = float(np.vdot(state, state).real)
        radius = self.model_norm() + self.radius
        overlap_low_from_l2 = max(0., .5*(1+norm2-radius*radius))
        l2_h = min(overlap_low_from_l2**2, 2-norm2)
        projection = 0j
        for i, row in enumerate(state.reshape(self.side, self.side)):
            model_row = self.left[i] @ self.right.T
            projection += np.vdot(model_row, row)
        center = abs(norm2-projection)
        low = max(0., center-self.radius*math.sqrt(norm2))
        high = min(math.sqrt(norm2), center+self.radius*math.sqrt(norm2))
        projection_h = min(low*low, 2-high*high)
        old_h = min(norm2*math.cos(min(alpha_sum, math.pi/2))**2, 2-norm2)
        fallback_radius = min(radius, triangle_radius)
        fallback_h = min(max(0., .5*(1+norm2-fallback_radius**2))**2, 2-norm2)
        return dict(model_norm=self.model_norm(), residual_radius=self.radius,
                    error_l2_bound=radius, old_angle_sum=alpha_sum,
                    old_norm_angle_H_lower=old_h, lowrank_l2_H_lower=l2_h,
                    lowrank_projection_H_lower=projection_h,
                    lowrank_or_triangle_l2_bound=fallback_radius,
                    lowrank_or_triangle_H_lower=fallback_h,
                    best_H_lower=max(old_h, l2_h, projection_h, fallback_h))


def run_case(case, rank, stage_gates, eb, output_dir):
    path = CORPUS / case / 'circuit.qasm'
    n, gates = read_qasm(path)
    state = np.zeros(1 << n, dtype=np.complex128)
    state[0] = 1
    reference = state.copy()  # OFFLINE ORACLE ONLY; never passed to Tracker.
    tracker = Tracker(n, rank)
    rows = []
    alpha_sum = delta_sum = gate_ms = update_ms = simulator_ms = 0.
    since = 0
    for index, gate in enumerate(gates):
        start = time.perf_counter()
        apply_columns(state[:, None], gate)
        simulator_ms += (time.perf_counter()-start)*1000
        apply_columns(reference[:, None], gate)
        start = time.perf_counter()
        tracker.gate(gate)
        gate_ms += (time.perf_counter()-start)*1000
        since += 1
        if since < stage_gates and index+1 != len(gates):
            continue
        start = time.perf_counter()
        local = tracker.inject(state, eb)
        alpha_sum += local['alpha']
        delta_sum += local['delta_norm']
        metrics = tracker.bound_metrics(state, alpha_sum, delta_sum)
        elapsed = (time.perf_counter()-start)*1000
        update_ms += elapsed
        # Full errors are constructed only here for audit, never for tracking.
        true_error = state-reference
        model = (tracker.left @ tracker.right.T).reshape(-1)
        residual = float(np.linalg.norm(true_error-model))
        error = float(np.linalg.norm(true_error))
        overlap2 = float(abs(np.vdot(reference, state))**2)
        actual_h = 1-abs(overlap2-1)
        tolerance = 2e-10
        checks = dict(residual_covered=bool(residual <= tracker.radius+tolerance),
                      l2_covered=bool(error <= metrics['error_l2_bound']+tolerance),
                      H_covered=bool(metrics['best_H_lower'] <= actual_h+tolerance))
        if not all(checks.values()):
            raise AssertionError((case, rank, index, checks, residual, tracker.radius))
        rows.append(dict(stage=len(rows), last_gate=index, local=local, **metrics,
                         oracle_error_l2=error, oracle_residual_l2=residual,
                         actual_H=actual_h, sum_local_l2=delta_sum,
                         factor_complex_entries=tracker.left.size+tracker.right.size,
                         factor_bytes_complex128=tracker.left.nbytes+tracker.right.nbytes,
                         factor_bytes_if_complex64=8*(tracker.left.size+tracker.right.size),
                         persistent_omega_bytes_complex128=tracker.omega.nbytes,
                         expanded_factor_pair_max_bytes_complex128=32*tracker.side*tracker.max_expanded_rank,
                         expanded_factor_pair_max_bytes_if_complex64=16*tracker.side*tracker.max_expanded_rank,
                         memory_note='expanded pair excludes old live factors, QR/SVD and other workspaces',
                         update_ms=elapsed, accumulated_gate_tracker_ms=gate_ms,
                         gate_tail_total=tracker.gate_tail, fit_tail_total=tracker.fit_tail,
                         injection_tail_total=tracker.injection_tail,
                         numerical_cushion_total=tracker.fp_cushion, checks=checks))
        since = 0
    result = dict(case=case, n=n, rank=rank, gate_count=len(gates), stages=rows,
                  source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  stage_policy=f'every {stage_gates} QASM gates: experimental, not native planner',
                  abs_eb=eb, tracker_gate_ms=gate_ms, tracker_update_ms=update_ms,
                  simulator_gate_ms_without_oracle=simulator_ms,
                  tracker_to_dense_gate_time_ratio=(gate_ms+update_ms)/simulator_ms,
                  max_expanded_rank=tracker.max_expanded_rank,
                  full_state_bytes_complex128=state.nbytes,
                  final=rows[-1], status='PASS')
    (output_dir/f'{case}.r{rank}.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def positive_control(rank):
    """A deliberately structured signed cancellation case; not circuit evidence."""
    tracker = Tracker(12, rank)
    rng = np.random.default_rng(7)
    left = rng.normal(size=(64, 1))+1j*rng.normal(size=(64, 1))
    right = rng.normal(size=(64, 1))+1j*rng.normal(size=(64, 1))
    left *= .001/(np.linalg.norm(left)*np.linalg.norm(right))
    tracker.truncate(left, right)
    for gate in [('ry', 0, .4), ('rz', 9, -.7), ('cx', 2, 3)]:
        tracker.gate(gate)
    # The second defect is the exact negative of this transported rank-one mode.
    tracker.truncate(np.concatenate((tracker.left, -tracker.left), axis=1),
                     np.concatenate((tracker.right, tracker.right), axis=1))
    bound = tracker.model_norm()+tracker.radius
    assert bound < 1e-10
    return dict(rank=rank, sum_local_l2=.002, lowrank_error_bound=bound,
                model_norm=tracker.model_norm(), residual_radius=tracker.radius,
                status='PASS', interpretation='controlled rank-one cancellation only')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('build/research-directions/direction3'))
    parser.add_argument('--stage-gates', type=int, default=24)
    parser.add_argument('--eb', type=float, default=2e-5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = [run_case(case, rank, args.stage_gates, args.eb, args.output)
               for case in CASES for rank in (1, 4, 16)]
    summary = dict(schema='compqsim.direction3-lowrank/1',
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_commit='5ee250ebd2c40f4fd35543010e2a63492717b99c',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        command=sys.argv, numpy_version=np.__version__,
        threads={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
        scope='CPU algorithm prototype; no GPU, no production controller, no packet compression',
        precision='complex128 gates/tracker; FP32 local quantization, conversion included in defect',
        certification='exact-arithmetic recurrence; floating-point audit and declared cushion, not interval proof',
        tracker_storage='2*r*sqrt(N) complex factors; r*sqrt(N) persistent Omega; O(r*sqrt(N)+r*r) additional workspaces',
        projection_cost='3 row scans of the local quantization defect, O(N*r) work, no stored dense defect',
        gate_cost='side-local O(r*sqrt(N)); cross-cut CX doubles rank, QR/SVD O(r*r*sqrt(N)+r**3)',
        oracle='one extra full uncompressed state and dense audit errors only in the offline harness',
        comparison='old norm+sum(local projective angles), sum local L2, model norm+residual, projected ball',
        records=[dict(case=r['case'],rank=r['rank'],gate_count=r['gate_count'],
                      stage_count=len(r['stages']),final=r['final'],
                      tracker_gate_ms=r['tracker_gate_ms'],tracker_update_ms=r['tracker_update_ms'],
                      tracker_to_dense_gate_time_ratio=r['tracker_to_dense_gate_time_ratio'],
                      max_expanded_rank=r['max_expanded_rank']) for r in results],
        positive_controls=[positive_control(rank) for rank in (1,4,16)],
        memory_extrapolation=[dict(n=n,rank=r,
            factor_bytes_if_complex64=16*r*(1 << (n//2)),
            persistent_omega_bytes_if_complex64=8*r*(1 << (n//2)),
            expanded_rank=2*r,expanded_factor_pair_bytes_if_complex64=32*r*(1 << (n//2)),
            note='storage formula only; not a run or full peak workspace estimate')
            for n in (24,28) for r in (1,4,16)],
        status='PASS')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    for r in summary['records']:
        f=r['final']
        print(r['case'],r['rank'],f['old_norm_angle_H_lower'],f['lowrank_l2_H_lower'],
              f['best_H_lower'],f['actual_H'],r['tracker_to_dense_gate_time_ratio'])


if __name__ == '__main__':
    main()
