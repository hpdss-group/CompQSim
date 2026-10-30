#!/usr/bin/env python3
"""Audit frozen labels, selection, and no-margin model evidence without GPU reruns."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import signed_direction_features as m


def main():
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);a=ap.parse_args();p=a.directory
    manifest=json.loads((p/'manifest.json').read_text());summary=json.loads((p/'summary.json').read_text())
    for name,h in manifest['source_sha256'].items():assert m.sha(m.ROOT/name)==h
    helper=m.ROOT/'build/dtk-hip-release/compqsim_research_roundtrip';assert m.sha(helper)==manifest['helper_sha256']
    prior={x['qasm_sha256'] for x in m.old.selection()};seen=set();rows=[];native=raw=zero=0
    frozen_time=(p/'models-frozen-before-test.json').stat().st_mtime_ns
    for item in manifest['cases']:
        assert item['qasm_sha256'] not in seen;seen.add(item['qasm_sha256'])
        assert m.sha(m.d4.CORPUS/item['case']/'circuit.qasm')==item['qasm_sha256']
        if item['split']!='train':assert item['qasm_sha256'] not in prior
        for K in [6,12]:
            for power in [-16,-15,-14]:
                exponent=power-(item['qubits']-12)//2
                f=p/f"{item['case']}.k{K}.e{exponent}.json";r=json.loads(f.read_text());rows.append(r)
                if item['split']!='train':assert f.stat().st_mtime_ns>frozen_time
                assert r['split']==item['split'] and len(r['trace'])==K and r['qasm_sha256']==item['qasm_sha256']
                Q=0.;previous=0.
                for t in r['trace']:
                    Q+=t['local_angle']**2
                    assert math.isclose(Q,t['Q'],rel_tol=1e-13,abs_tol=1e-25)
                    assert math.isclose(t['target_R'],(t['theta_squared']-Q)/max(Q,m.old.FLOOR),rel_tol=1e-13,abs_tol=1e-14)
                    assert math.isclose(t['cross_term'],2*t['error_defect_inner_real'],rel_tol=1e-13,abs_tol=1e-25)
                    assert math.isclose(t['gate_error_energy_change'],t['pre_error_l2_sq']-previous,rel_tol=1e-13,abs_tol=1e-25)
                    if t['target_rho'] is not None:
                        rho=t['error_defect_inner_real']/math.sqrt(t['pre_error_l2_sq']*t['defect_l2_sq'])
                        assert math.isclose(rho,t['target_rho'],rel_tol=1e-13,abs_tol=1e-15)
                    assert len(t['features'])==len(m.FEATURES) and np.isfinite(t['features']).all()
                    previous=t['post_error_l2_sq'];native+=t['native_blocks'];raw+=t['raw_blocks'];zero+=t['zero_blocks']
    assert len(rows)==300
    models=json.loads((p/'models-frozen-before-test.json').read_text())
    for target in ['rho','R']:
        model=models[target];again=m.fit([r for r in rows if r['split']=='train'],target,model['indices'],model['penalty'])
        np.testing.assert_allclose(again['beta'],model['beta'],rtol=1e-12,atol=1e-14)
        for split in ['test','transfer16']:
            actual=m.metrics([r for r in rows if r['split']==split],target,model)
            assert actual==summary['evaluations'][split][target]['learned']
    clarification=dict(spatial_statistics='16 equally sized index-space regions, not native PFPL codec blocks',
        cost='extra statistics evaluated on CPU offline only; production fused reductions and overhead NOT_RUN',
        timing='features use current candidate before/after compression; next-stage proposal reuse not evaluated',
        history='lag defect means are not transported by quantum gates and are not measurements of old error direction',
        gate='failed predeclared independent no-margin gate; closed-loop integration NOT_RUN',
        holdout='new test is now spent; posthoc feature correlations must not be used to retune and relabel the same data independent')
    m.save(p/'scope-clarification.json',clarification)
    result=dict(status='PASS',circuits=50,trajectories=300,stages=2700,fresh_QASM_hashes_disjoint=True,
        models_written_before_holdout_trajectories=True,labels_and_energy_identity_components_recomputed=True,
        coefficients_reproduced=True,native_blocks=native,raw_blocks=raw,zero_blocks=zero,
        audit_sha256=m.sha(__file__),test_sha256=m.sha(Path(__file__).with_name('signed_direction_features_test.py')))
    m.save(p/'final-audit.json',result);print(json.dumps(result))


if __name__=='__main__':main()
