#!/usr/bin/env python3
"""One predeclared follow-up: train-only norm envelope, no heldout tuning.

Uses max training |log_norm| / u times FIXED 1.25, where
u=epsilon*sqrt(2N)/sqrt(input norm). An angle-only envelope cannot cover radial
errors (alpha=0, log_norm!=0). This envelope remains empirical, not a guarantee.
Initial and subsequent proposals reserve both norm directions over all remaining
stages. One proposal per stage, no retry. First-run artifacts are not overwritten.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import direction4_model as d4

ENVELOPE_FACTOR = 1.25
OUT = d4.REPO/'build/research-directions/direction4/attempt-no-bv-01'


def train_envelope(rows):
    norm_max = angle_max = 0.0
    for row in rows:
        size = 1 << row['qubits']
        for stage in row['trace']:
            u = stage['epsilon']*math.sqrt(2*size/stage['input_norm'])
            if u <= 0:
                continue
            norm_max = max(norm_max,abs(stage['log_norm'])/u)
            angle_max = max(angle_max,stage['angle']/u)
    return dict(norm_b=ENVELOPE_FACTOR*norm_max,
                initial_angle_slope=ENVELOPE_FACTOR*angle_max,
                predeclared_margin=ENVELOPE_FACTOR)


def propose_joint(a,q,log_norm,last_alpha,last_epsilon,remaining,target,size,model,envelope):
    if remaining <= 0:
        return 0.0
    # A norm lower budget (not actual reference norm) sets the dimension scale.
    norm_floor=min(math.exp(log_norm),target)
    dimension_scale=math.sqrt(2*size/norm_floor)
    if last_epsilon is None:
        alpha_slope=envelope['initial_angle_slope']*dimension_scale
        hi=.5*math.sqrt(1-target)/remaining/math.sqrt(2*size)
    else:
        if last_epsilon == 0:
            return 0.0
        alpha_slope=last_alpha/last_epsilon
        hi=2*last_epsilon
    def feasible(epsilon):
        alpha=alpha_slope*epsilon
        theta=math.sqrt(d4.angle_squared(a+remaining*alpha,q+remaining*alpha*alpha,model))
        norm_reserve=remaining*envelope['norm_b']*dimension_scale*epsilon
        return (theta < math.pi/2 and
                log_norm-norm_reserve+2*math.log(math.cos(theta)) >= math.log(target) and
                log_norm+norm_reserve <= math.log(2-target))
    if not feasible(0):
        return 0.0
    lo=0.0
    for _ in range(16):
        mid=(lo+hi)/2
        if feasible(mid):lo=mid
        else:hi=mid
    return lo


def rollout_joint(case,model,envelope,target=.999):
    state=np.zeros(1<<case['qubits'],np.complex64)
    state[0]=1
    indices=np.arange(state.size)
    a=q=log_norm=0.0
    epsilon=propose_joint(0,0,0,0,None,case['stages'],target,state.size,model,envelope)
    trace=[]
    for k,(chunk,ref) in enumerate(zip(case['chunks'],case['references'])):
        for gate in chunk:
            d4.candidate_gate(state,gate,indices)
        restored,bits=d4.quantize(state,epsilon)
        quality=d4.measure(state,restored)
        a+=quality['angle']
        q+=quality['angle']**2
        log_norm+=quality['log_norm']
        actual=d4.measure(ref,restored)
        u=epsilon*math.sqrt(2*state.size/quality['input_norm'])
        trace.append(dict(stage=k,epsilon=epsilon,**quality,sum_alpha=a,sum_alpha2=q,
            sum_log_norm=log_norm,effective_angle=actual['angle'],
            H=1-abs(1-actual['overlap_squared']),G2=actual['overlap_squared'],
            O=actual['output_norm'],reference_norm=actual['input_norm'],
            actual_l2=actual['relative_l2'],quantization_proxy=bits,
            norm_envelope_violation=abs(quality['log_norm'])>envelope['norm_b']*u+1e-14))
        state=restored
        epsilon=propose_joint(a,q,log_norm,quality['angle'],epsilon,case['stages']-k-1,
                              target,state.size,model,envelope)
    final=trace[-1]
    return dict(case=case['case'],family=case['family'],policy='learned_joint_envelope',
        model=model,envelope=envelope,target=target,qubits=case['qubits'],stages=case['stages'],
        **{key:final[key] for key in ['sum_alpha','sum_alpha2','sum_log_norm',
            'effective_angle','H','G2','O','reference_norm','actual_l2','quantization_proxy']},
        final_epsilon=final['epsilon'],trace=trace)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    out=args.out
    rows=json.loads((out/'training-trajectories.json').read_text())
    assert all(r['family']!='BV' and not r['case'].startswith('bv_') for r in rows)
    folds={}
    for family in sorted({r['family'] for r in rows}):
        training=[r for r in rows if r['family']!=family]
        heldout=[r for r in rows if r['family']==family]
        assert not ({r['qasm_sha256'] for r in training}&{r['qasm_sha256'] for r in heldout})
        folds[family]=dict(model=d4.fit_model(training),envelope=train_envelope(training),
                           training_cases=sorted({r['case'] for r in training}),
                           heldout_cases=sorted({r['case'] for r in heldout}))
    runs=[]
    for family,name in d4.select_cases():
        runs.append(rollout_joint(d4.prepare_case(family,name,12),**{
            key:folds[family][key] for key in ['model','envelope']}))
    (out/'joint-envelope-rollouts.json').write_text(json.dumps(runs))
    (out/'joint-envelope-folds.json').write_text(json.dumps(folds,indent=2))
    last=runs[-1]
    tick=time.perf_counter()
    for _ in range(20000):
        propose_joint(.005,5e-6,0,.001,1e-5,6,.999,4096,last['model'],last['envelope'])
    inference_us=(time.perf_counter()-tick)*1e6/20000
    summary=dict(policy='learned_joint_envelope',predeclared_factor=ENVELOPE_FACTOR,
        H_failures=sum(r['H']<.999 for r in runs),cases=len(runs),
        min_H=min(r['H'] for r in runs),max_norm_deviation=max(abs(r['O']-1) for r in runs),
        norm_envelope_violations=sum(s['norm_envelope_violation'] for r in runs for s in r['trace']),
        stage_samples=sum(len(r['trace']) for r in runs),
        mean_final_integer_bits=float(np.mean([r['quantization_proxy']['mean_integer_bits']
            if r['quantization_proxy'] else 32 for r in runs])),
        median_final_epsilon=float(np.median([r['final_epsilon'] for r in runs])),
        python_proposal_mean_us=inference_us,
        limitations=['empirical envelope; no deterministic or probabilistic certificate',
            'no production planner, codec, real compression ratio or speedup measured',
            'one new follow-up, no heldout-based retuning; original results retained'])
    (out/'joint-envelope-summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
