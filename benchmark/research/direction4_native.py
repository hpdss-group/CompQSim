#!/usr/bin/env python3
"""Frozen direction-4 models, real guarded PFPLraw adapter, CPU gates.

Eight 12q diagnostic circuits, no BV, no retries, no retraining. This is neither
the production planner nor production end-to-end timing. Existing helper owns
serialization accounting and device guards. Native artifacts are separate from
the CPU proxy attempts. Any bridge exception stops the run and is retained.
"""
import json
import math
import time
from pathlib import Path

import numpy as np

import direction4_model as d4
import direction4_joint as joint
from pfpl_bridge import Bridge

ROOT=d4.REPO/'build/research-directions/direction4/attempt-no-bv-01'
OUT=ROOT/'native'
HELPER=d4.REPO/'build/dtk-hip-release/compqsim_research_roundtrip'
CASES=[
    ('QAOA','qaoa_regular3_n12_p1_s11'),
    ('QAOA','qaoa_regular3_n12_p2_s29'),
    ('QFT','qft_exact_forward_product_seed11_n12'),
    ('QFT','qft_exact_inverse_ghz_n12'),
    ('VQE_SU2','vqe_scaling_vqe_su2_n12_r1_s11'),
    ('VQE_SU2','vqe_scaling_vqe_su2_n12_r3_s29'),
    ('VQE_RealAmp','vqe_scaling_vqe_real_amp_n12_r1_s11'),
    ('VQE_RealAmp','vqe_scaling_vqe_real_amp_n12_r3_s29'),
]


def rollout(case,policy,model,envelope,bridge,target=.999):
    state=np.zeros(1<<case['qubits'],np.complex64)
    state[0]=1
    indices=np.arange(state.size)
    a=q=log_norm=0.0
    if policy=='conservative':
        epsilon=.5*math.sqrt(1-target)/case['stages']/math.sqrt(2*state.size)
        model=dict(c=1,rho=1,margin=1)
    else:
        epsilon=joint.propose_joint(0,0,0,0,None,case['stages'],target,state.size,model,envelope)
    trace=[]
    start=time.perf_counter()
    for k,(chunk,reference) in enumerate(zip(case['chunks'],case['references'])):
        for gate in chunk:
            d4.candidate_gate(state,gate,indices)
        restored,info=bridge.roundtrip(state,epsilon)
        quality=d4.measure(state,restored)
        actual=d4.measure(reference,restored)
        a+=quality['angle']
        q+=quality['angle']**2
        log_norm+=quality['log_norm']
        u=epsilon*math.sqrt(2*state.size/quality['input_norm'])
        trace.append(dict(stage=k,epsilon=epsilon,**quality,**info,
            sum_alpha=a,sum_alpha2=q,sum_log_norm=log_norm,
            effective_angle=actual['angle'],H=1-abs(1-actual['overlap_squared']),
            G2=actual['overlap_squared'],O=actual['output_norm'],
            reference_norm=actual['input_norm'],actual_l2=actual['relative_l2'],
            norm_envelope_violation=(policy!='conservative' and
                abs(quality['log_norm'])>envelope['norm_b']*u+1e-14)))
        state=restored
        remaining=case['stages']-k-1
        if policy=='conservative':
            epsilon=d4.propose_next(a,q,log_norm,quality['angle'],quality['log_norm'],
                                   epsilon,remaining,target,model)
        else:
            epsilon=joint.propose_joint(a,q,log_norm,quality['angle'],epsilon,
                                       remaining,target,state.size,model,envelope)
    end=trace[-1]
    return dict(status='success',case=case['case'],family=case['family'],policy=policy,
        qubits=case['qubits'],stages=case['stages'],qasm_sha256=case['qasm_sha256'],
        target=target,model=model,envelope=envelope,physical_gpu=2,
        raw_state_bytes=state.nbytes,serialized_bytes=end['serialized_bytes'],
        compression_ratio=state.nbytes/end['serialized_bytes'],H=end['H'],O=end['O'],G2=end['G2'],
        final_epsilon=end['epsilon'],effective_angle=end['effective_angle'],
        native_blocks_total=sum(s['native_blocks'] for s in trace),
        raw_blocks_total=sum(s['raw_blocks'] for s in trace),
        zero_blocks_total=sum(s['zero_blocks'] for s in trace),
        encode_decode_ms=sum(s['encode_decode_ms'] for s in trace),
        transfer_ms=sum(s['transfer_ms'] for s in trace),
        research_wall_ms=(time.perf_counter()-start)*1000,
        trace=trace)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    assert len(CASES)==8 and all(f!='BV' and not name.startswith('bv_') for f,name in CASES)
    folds=json.loads((ROOT/'joint-envelope-folds.json').read_text())
    results=[]
    with (OUT/'bridge.stderr').open('w') as stderr:
        with Bridge(HELPER,block=4096,physical_gpu=2,stderr=stderr) as bridge:
            for index,(family,name) in enumerate(CASES):
                case=d4.prepare_case(family,name,12)
                assert name not in folds[family]['training_cases']
                policies=['conservative','learned_joint_envelope']
                if index%2:policies.reverse()
                for policy in policies:
                    try:
                        result=rollout(case,policy,folds[family]['model'],
                                       folds[family]['envelope'],bridge)
                    except Exception as error:
                        (OUT/'failure.json').write_text(json.dumps(dict(case=name,policy=policy,
                            status='FAIL',error=str(error),completed=len(results)),indent=2))
                        raise
                    results.append(result)
                    (OUT/f'{name}.{policy}.json').write_text(json.dumps(result))
                    print(json.dumps({k:result[k] for k in ['case','policy','H',
                        'serialized_bytes','compression_ratio','encode_decode_ms']}),flush=True)
    summary=dict(scope='real PFPLraw AoS adapter; CPU FP32 gates; 12 research cuts; not production E2E',
        point_count=len(results),qubits=12,physical_gpu=2,
        models_frozen_from=str(ROOT/'joint-envelope-folds.json'),
        serialized_scope='complete final state: 21-byte block envelope + native payload + 8-byte ABS parameter for PFPL',
        timing_scope='sum helper encode+decode wall milliseconds; excludes H2D/D2H, pipe IO, process setup, CPU gates and reference verification; one measurement, no warmup claim',
        policies={policy:dict(cases=sum(r['policy']==policy for r in results),
            H_failures=sum(r['policy']==policy and r['H']<.999 for r in results),
            envelope_violations=sum(s['norm_envelope_violation'] for r in results
                                    if r['policy']==policy for s in r['trace']))
            for policy in ['conservative','learned_joint_envelope']},
        results=[{k:r[k] for k in ['case','family','policy','H','O','G2','serialized_bytes',
            'compression_ratio','encode_decode_ms','transfer_ms','final_epsilon',
            'raw_blocks_total','native_blocks_total']} for r in results])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
