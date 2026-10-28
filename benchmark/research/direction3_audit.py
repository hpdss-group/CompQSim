#!/usr/bin/env python3
"""Read-only result checks followed by a direction3-local audit artifact."""
import hashlib
import json
from pathlib import Path
import numpy as np

from direction3_lowrank import CASES, CORPUS

BASE = Path('build/research-directions/direction3')
summary = json.loads((BASE/'summary.json').read_text())
assert summary['script_sha256'] == hashlib.sha256(
    Path('benchmark/research/direction3_lowrank.py').read_bytes()).hexdigest()
assert len(summary['records']) == 9
rows = []
checks = 0
for case in CASES:
    invariants = []
    for rank in (1, 4, 16):
        path = BASE/f'{case}.r{rank}.json'
        result = json.loads(path.read_text())
        assert result['source_sha256'] == hashlib.sha256(
            (CORPUS/case/'circuit.qasm').read_bytes()).hexdigest()
        assert result['status'] == 'PASS'
        for stage in result['stages']:
            assert all(stage['checks'].values())
            assert stage['lowrank_or_triangle_l2_bound'] <= stage['sum_local_l2']
            assert stage['best_H_lower'] <= stage['actual_H']+2e-10
            assert stage['oracle_residual_l2'] <= stage['residual_radius']+2e-10
            assert stage['oracle_error_l2'] <= stage['lowrank_or_triangle_l2_bound']+2e-10
            assert np.isfinite(stage['best_H_lower'])
            checks += 1
        final = result['final']
        invariants.append((final['actual_H'], final['oracle_error_l2'],
                           final['old_norm_angle_H_lower']))
        rows.append(dict(case=case, rank=rank, stages=len(result['stages']),
            old_H_lower=final['old_norm_angle_H_lower'],
            best_H_lower=final['best_H_lower'],
            raw_lowrank_H_lower=final['lowrank_l2_H_lower'],
            measured_H=final['actual_H'],
            lowrank_to_triangle_radius=final['error_l2_bound']/final['sum_local_l2'],
            fallback_equals_triangle=final['lowrank_or_triangle_l2_bound']==final['sum_local_l2'],
            final_local_energy_captured=final['local']['fitted_local_energy_fraction'],
            tracker_update_ms_per_stage=result['tracker_update_ms']/len(result['stages']),
            tracker_gate_ms_per_stage=result['tracker_gate_ms']/len(result['stages']),
            factor_bytes_if_complex64=final['factor_bytes_if_complex64'],
            expanded_factor_pair_max_bytes_if_complex64=final['expanded_factor_pair_max_bytes_if_complex64'],
            file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert len(set(invariants)) == 1, 'The tracker must not alter the measured trajectory'
assert all(p['status']=='PASS' for p in summary['positive_controls'])
audit = dict(status='PASS', independent_records=9, audited_stages=checks,
    successful_final_H_improvements=sum(r['best_H_lower']>r['old_H_lower']+1e-12 for r in rows),
    formula_proof='e_next=U e+delta; radius_next=radius+certified representation defect in exact arithmetic',
    numeric_boundary='Tail uses small-core residual, QR residuals, and an explicit floating-point cushion. '
        'Oracle coverage is empirical numerical evidence, not a formal machine-arithmetic proof.',
    gate_boundary='Both trajectories use complex128 mathematical gates; no FP32 gate error is simulated. '
        'FP32 conversion plus quantizer error are included together in every injected defect.',
    results=rows)
(BASE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2))
