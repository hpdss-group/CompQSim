#!/usr/bin/env python3
"""Recompute online-only features and audit frozen offline learning evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import signed_correction_learning as m


def main():
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);a=ap.parse_args();p=a.directory
    manifest=json.loads((p/'manifest.json').read_text());summary=json.loads((p/'summary.json').read_text())
    for path,digest in manifest['source_sha256'].items():assert m.sha(m.ROOT/path)==digest
    assert m.sha(manifest['helper'])==manifest['helper_sha256']
    rows=[];hashsets={};native=raw=zero=0
    for item in manifest['cases']:
        hashsets.setdefault(item['split'],set()).add(item['qasm_sha256'])
        path=m.d4.CORPUS/item['case']/'circuit.qasm';assert m.sha(path)==item['qasm_sha256']
        n,gates=m.d4.read_circuit(path);assert n==item['qubits']
        for K in [6,12]:
            bounds=np.linspace(0,len(gates),K+1,dtype=int).tolist()
            chunks=[gates[x:y] for x,y in zip(bounds,bounds[1:]) if y>x]
            for power in [-16,-15,-14]:
                exponent=power-(n-12)//2
                row=json.loads((p/f"{item['case']}.k{K}.e{exponent}.json").read_text());rows.append(row)
                assert row['split']==item['split'] and row['qasm_sha256']==item['qasm_sha256']
                assert len(row['trace'])==len(chunks)==K
                Q=S=Q4=L=0.
                for t,chunk in zip(row['trace'],chunks):
                    alpha=t['local_angle'];Q+=alpha**2;S+=alpha;Q4+=alpha**4;L+=t['local_log_norm']
                    assert math.isclose(t['Q'],Q,rel_tol=1e-13,abs_tol=1e-25)
                    expected=m.features(t['stage'],K,n,2.**exponent,Q,S,Q4,alpha,L,t['local_log_norm'],chunk)
                    np.testing.assert_allclose(expected,t['features'],rtol=1e-13,atol=1e-14)
                    assert math.isclose(t['target'],(t['theta_squared']-Q)/max(Q,m.FLOOR),rel_tol=1e-13,abs_tol=1e-14)
                    native+=t['native_blocks'];raw+=t['raw_blocks'];zero+=t['zero_blocks']
    for k,v in hashsets.items():
        for other,w in hashsets.items():
            if k!=other:assert not v&w
    assert len(rows)==210
    model=json.loads((p/'model.json').read_text());assert m.fit(rows)==model
    evals=[]
    for kind in ['square_sum','constant','ridge']:
        margin,_=m.calibrate(rows,model,kind)
        for split in ['test','transfer16']:
            for value in [0.,margin] if margin else [0.]:
                e=m.evaluate(rows,model,kind,split,value)
                evals.append({k:v for k,v in e.items() if k!='predictions'})
    assert evals==summary['evaluations']
    result=dict(status='PASS',trajectories=210,recorded_stages=1890,features_recomputed_without_reference=True,
        circuit_hash_splits_disjoint=True,fitted_coefficients_reproduced=True,
        native_blocks=native,raw_blocks=raw,zero_blocks=zero,
        audit_sha256=m.sha(__file__),test_sha256=m.sha(Path(__file__).with_name('signed_correction_learning_test.py')))
    m.save(p/'final-audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
