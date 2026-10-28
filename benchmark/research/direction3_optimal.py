#!/usr/bin/env python3
"""Offline SVD diagnosis of the last local defect; not a runtime tracker."""
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from direction3_lowrank import CASES, CORPUS, Tracker, apply_columns, quantize_row, read_qasm


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = Path('build/research-directions/direction3')
    original_paths = [base/f'{case}.r{rank}.json' for case in CASES for rank in (1,4,16)]
    original_paths.extend([base/'summary.json', base/'audit.json'])
    before = {str(path):sha(path) for path in original_paths}
    records = []
    for case in CASES:
        previous = json.loads((base/f'{case}.r1.json').read_text())
        path = CORPUS/case/'circuit.qasm'
        assert sha(path) == previous['source_sha256']
        n, gates = read_qasm(path)
        stages = {row['last_gate'] for row in previous['stages']}
        state = np.zeros(1 << n, dtype=np.complex128)
        state[0] = 1
        reference = state.copy()  # Full offline oracle, never a runtime input.
        delta = None
        for index, gate in enumerate(gates):
            apply_columns(state[:,None], gate)
            apply_columns(reference[:,None], gate)
            if index in stages:
                output = quantize_row(state, previous['abs_eb'])
                if index+1 == len(gates):
                    delta = output-state  # Dense last defect is offline-only.
                state = output
        assert delta is not None
        actual_h = 1-abs(float(abs(np.vdot(reference,state))**2)-1)
        assert abs(actual_h-previous['final']['actual_H']) < 2e-12
        matrix = delta.reshape(1 << (n//2), -1)
        singular = np.linalg.svd(matrix, compute_uv=False)
        total = float(np.vdot(delta,delta).real)
        assert abs(math.sqrt(total)-previous['final']['local']['delta_norm']) < 2e-14
        assert abs(float(np.sum(singular**2))-total) < 2e-14*total
        curve = np.cumsum(singular**2)/total
        fits = []
        for rank in (1,4,16):
            prior = json.loads((base/f'{case}.r{rank}.json').read_text())
            measured = prior['final']['local']['fitted_local_energy_fraction']
            omega = Tracker(n,rank).omega
            q = np.linalg.qr(matrix @ omega, mode='reduced')[0]
            residual = matrix-q @ (q.conj().T @ matrix)
            reproduced = 1-float(np.linalg.norm(residual)**2)/total
            optimal = float(curve[rank-1])
            assert abs(measured-reproduced) < 2e-12
            assert optimal+2e-12 >= measured
            fits.append(dict(rank=rank, measured_fit_energy_fraction=measured,
                replayed_fit_energy_fraction=reproduced,
                optimal_svd_energy_fraction=optimal,
                energy_gap_percentage_points=100*(optimal-measured),
                measured_fit_tail_over_delta_norm=math.sqrt(max(0.,1-measured)),
                optimal_svd_tail_over_delta_norm=math.sqrt(max(0.,1-optimal))))
        records.append(dict(case=case,n=n,last_gate=len(gates)-1,
            source_sha256=sha(path),last_delta_sha256=hashlib.sha256(delta.tobytes()).hexdigest(),
            matrix_shape=list(matrix.shape),delta_norm=math.sqrt(total),actual_H=actual_h,
            singular_values=[float(value) for value in singular],
            optimal_rank_for_90pct_energy=int(np.searchsorted(curve,.9)+1),
            optimal_rank_for_95pct_energy=int(np.searchsorted(curve,.95)+1),
            ranks=fits,status='PASS'))
    assert before == {str(path):sha(path) for path in original_paths}
    result = dict(schema='compqsim.direction3-optimal-rank-audit/1',status='PASS',
        created_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=sha(Path(__file__)),numpy_version=np.__version__,
        scope='Offline exact dense SVD of the final local defect in each 12q trajectory; '
              'not a runtime change, not a new full-trajectory certificate experiment.',
        interpretation='Exact SVD gives the optimal local rank-r approximation in Frobenius norm. '
            'A better local fit does not by itself establish a better cumulative certificate; '
            'cross-cut gate and model-merging truncation tails remain.',
        precision='complex128 mathematical gates and SVD; same FP32 local quantization model as original runs',
        original_result_sha256=before,original_results_unchanged=True,records=records)
    (base/'optimal-rank-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for row in records:
        print(row['case'],'rank90',row['optimal_rank_for_90pct_energy'],
              'rank95',row['optimal_rank_for_95pct_energy'])
        for fit in row['ranks']:
            print(fit)


if __name__ == '__main__':
    main()
