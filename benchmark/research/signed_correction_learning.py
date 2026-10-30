#!/usr/bin/env python3
"""Offline signed angular-correction learning with real PFPLraw and grouped holdouts.
CPU FP32 gates + independent FP64 tensor references at fixed research cuts.
This is NOT a native planner benchmark or an online fidelity certificate.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
import direction4_model as d4
from pfpl_bridge import Bridge
from stochastic_diagnostic import error_terms

ROOT=d4.REPO
FEATURES=['progress','log2_stages','log10_Q_floor','last_energy_fraction',
          'effective_terms_fraction','energy_concentration','norm_drift_scaled',
          'local_norm_drift_scaled','log2_scaled_abs','cx_fraction','phase_gate_fraction','real_gate_fraction']
FLOOR=1e-14


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def selection():
    cases=d4.select_cases()+[('VQE_TwoLocal',f'vqe_scaling_vqe_two_local_n12_r{r}_s{s}')
                            for r in [1,3] for s in [11,29,47]]
    result=[]
    for family in sorted({f for f,_ in cases}):
        group=sorted([name for f,name in cases if f==family],key=lambda s:hashlib.sha256(s.encode()).hexdigest())
        assert len(group)==6
        for i,name in enumerate(group):
            split='train' if i<3 else 'calibration' if i==3 else 'test'
            path=d4.CORPUS/name/'circuit.qasm'
            result.append(dict(family=family,case=name,split=split,qubits=12,qasm_sha256=sha(path)))
    # A separate 16q transfer test uses an unseen 12q-test template from each family.
    for family in sorted({f for f,_ in cases}):
        origin=next(x for x in result if x['family']==family and x['split']=='test')
        name=origin['case'].replace('n12','n16');path=d4.CORPUS/name/'circuit.qasm'
        result.append(dict(family=family,case=name,split='transfer16',qubits=16,qasm_sha256=sha(path)))
    assert len({r['qasm_sha256'] for r in result})==len(result),'duplicate QASM would leak split'
    return result


def features(stage,stages,n,epsilon,Q,S,Q4,alpha,log_norm,local_log_norm,chunk):
    """Only codec-local measurements and known gate descriptors; no reference inputs."""
    D=max(Q,FLOOR);count=max(1,len(chunk));names=[g[0] for g in chunk]
    x=[(stage+1)/stages,math.log2(stages),math.log10(D),alpha*alpha/D,
       S*S/(D*(stage+1)),Q4/(D*D),float(np.clip(log_norm/math.sqrt(D),-5,5)),
       float(np.clip(local_log_norm/math.sqrt(D),-5,5)),math.log2(epsilon*math.sqrt(1<<n)),
       names.count('cx')/count,sum(z in ('rz','u1') for z in names)/count,
       sum(z in ('h','x','ry') for z in names)/count]
    assert len(x)==len(FEATURES) and np.isfinite(x).all()
    return x


def trajectory(case,split,epsilon,bridge):
    state=np.zeros(1<<case['qubits'],np.complex64);state[0]=1
    indices=np.arange(state.size);Q=S=Q4=L=0.;trace=[]
    for k,(chunk,ref) in enumerate(zip(case['chunks'],case['references'])):
        for gate in chunk:d4.candidate_gate(state,gate,indices)
        restored,codec=bridge.roundtrip(state,epsilon)
        if np.max(np.abs((restored.astype(np.complex128)-state).view(np.float64)))>epsilon:
            raise AssertionError('native PFPL scalar ABS exceeded')
        local=d4.measure(state,restored);actual=d4.measure(ref,restored)
        terms=error_terms(ref,state,restored)
        den=max(terms['pre_error_l2_sq']+terms['defect_l2_sq']+abs(terms['cross_term']),1e-300)
        assert abs(terms['identity_residual'])<=1e-10*den
        alpha=local['angle'];Q+=alpha*alpha;S+=alpha;Q4+=alpha**4;L+=local['log_norm']
        x=features(k,case['stages'],case['qubits'],epsilon,Q,S,Q4,alpha,L,local['log_norm'],chunk)
        theta2=actual['angle']**2;D=max(Q,FLOOR)
        trace.append(dict(stage=k,features=x,Q=Q,scale=D,theta_squared=theta2,
            signed_correction=theta2-Q,target=(theta2-Q)/D,
            local_angle=alpha,local_log_norm=local['log_norm'],sum_log_norm=L,
            H=1-abs(actual['overlap_squared']-1),output_norm=actual['output_norm'],
            cross_term=terms['cross_term'],**codec))
        state=restored
    return dict(case=case['case'],family=case['family'],split=split,qubits=case['qubits'],
        qasm_sha256=case['qasm_sha256'],stages=case['stages'],epsilon=epsilon,trace=trace)


def flattened(rows,split):
    return [(r,t) for r in rows if r['split']==split for t in r['trace']]


def fit(rows):
    train=flattened(rows,'train');X=np.array([t['features'] for _,t in train]);y=np.array([t['target'] for _,t in train])
    counts={r['case']:sum(len(v['trace']) for v in rows if v['case']==r['case']) for r,_ in train}
    w=np.array([1/counts[r['case']] for r,_ in train]);w/=w.sum()
    mean=(X*w[:,None]).sum(axis=0);std=np.sqrt(((X-mean)**2*w[:,None]).sum(axis=0));std=np.maximum(std,1e-9)
    A=np.column_stack([np.ones(len(X)),(X-mean)/std]);penalty=np.eye(A.shape[1])*.01;penalty[0,0]=0
    beta=np.linalg.solve(A.T@(w[:,None]*A)+penalty,A.T@(w*y))
    return dict(features=FEATURES,mean=mean.tolist(),std=std.tolist(),beta=beta.tolist(),
                ridge_penalty=.01,constant=float(w@y),target='(theta_squared-Q)/max(Q,1e-14)',
                fitted_on='train circuits only; equal total weight per circuit',floor=FLOOR)


def predict(model,x,kind):
    if kind=='square_sum':return 0.
    if kind=='constant':return model['constant']
    z=(np.array(x)-model['mean'])/model['std']
    return float(np.dot(np.r_[1.,z],model['beta']))


def calibrate(rows,model,kind):
    # Whole-circuit maxima cover ALL cuts/epsilons/prefixes in the calibration set.
    worst={}
    for r,t in flattened(rows,'calibration'):
        residual=t['target']-predict(model,t['features'],kind)
        worst[r['case']]=max(worst.get(r['case'],-math.inf),residual)
    return max(0.,max(worst.values())),worst


def evaluate(rows,model,kind,split,margin):
    points=flattened(rows,split);by_case={};signed=[];errors=[];misses=credits=bad_credits=0;final=[]
    predictions=[]
    for r,t in points:
        pred=predict(model,t['features'],kind);upper=max(0.,t['Q']+(pred+margin)*t['scale'])
        covered=t['theta_squared']<=upper+1e-14
        credit=upper<t['Q']-1e-14
        misses+=not covered;credits+=credit;bad_credits+=credit and not covered
        by_case[r['case']]=by_case.get(r['case'],True) and covered
        errors.append(abs(pred-t['target']));signed.append((pred,t['target']))
        rec=dict(case=r['case'],stage=t['stage'],stages=r['stages'],epsilon=r['epsilon'],
                 truth=t['target'],prediction=pred,Q=t['Q'],theta_squared=t['theta_squared'],
                 upper_angle_squared=upper,covered=bool(covered),cancellation_credit=bool(credit))
        predictions.append(rec)
        if t['stage']==r['stages']-1:final.append(rec)
    guessed=[(p,y) for p,y in signed if p<-.02]
    return dict(split=split,model=kind,margin=margin,points=len(points),circuits=len(by_case),
        circuit_coverage_count=sum(by_case.values()),prefix_coverage_count=len(points)-misses,
        prefix_coverage_fraction=1-misses/len(points),normalized_MAE=float(np.mean(errors)),
        predicted_cancellation_points=len(guessed),cancellation_sign_precision=(sum(y<0 for _,y in guessed)/len(guessed) if guessed else None),
        credited_cancellation_points=credits,incorrect_credited_points=bad_credits,
        final_coverage_count=sum(p['covered'] for p in final),final_points=len(final),
        predictions=predictions)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    out=a.out.resolve();assert not out.exists();out.mkdir(parents=True)
    os.sched_setaffinity(0,set(range(168,176)))
    cases=selection();helper=ROOT/'build/dtk-hip-release/compqsim_research_roundtrip'
    save(out/'manifest.json',dict(cases=cases,stages=[6,12],base_epsilons=[2**-16,2**-15,2**-14],
        physical_gpu=3,cpu_affinity=list(range(168,176)),features=FEATURES,
        source_sha256={p:sha(ROOT/p) for p in ['benchmark/research/signed_correction_learning.py',
            'benchmark/research/direction4_model.py','benchmark/research/stochastic_diagnostic.py','benchmark/research/pfpl_bridge.py']},
        helper=str(helper),helper_sha256=sha(helper),expected_trajectories=210,
        scope='CPU FP32 gates, independent FP64 tensor reference, real PFPLraw AoS, fixed OFFLINE research cuts; not native planner',
        claim='empirical offline regression only; no probability or online compression claim',
        policy='fixed epsilon; no model feedback; all stages and H failures retained'))
    rows=[]
    try:
        with (out/'bridge.stderr').open('w') as err:
            with Bridge(helper,block=4096,physical_gpu=3,stderr=err) as bridge:
                for item in cases:
                    for stages in [6,12]:
                        case=d4.prepare_case(item['family'],item['case'],stages)
                        assert case['qasm_sha256']==item['qasm_sha256']
                        for power in [-16,-15,-14]:
                            epsilon=2.**(power-(item['qubits']-12)/2)
                            row=trajectory(case,item['split'],epsilon,bridge);rows.append(row)
                            name=f"{item['case']}.k{stages}.e{int(math.log2(epsilon))}.json"
                            save(out/name,row)
                    print(json.dumps(dict(status='DATA',case=item['case'],split=item['split'],completed=len(rows))),flush=True)
    except BaseException as e:
        save(out/'failure.json',dict(error=repr(e),completed=len(rows)));raise
    assert len(rows)==210
    model=fit(rows);save(out/'model.json',model)
    evaluations=[];calibration={}
    for kind in ['square_sum','constant','ridge']:
        margin,worst=calibrate(rows,model,kind);calibration[kind]=dict(margin=margin,circuit_max_residual=worst)
        for split in ['test','transfer16']:
            for m in ([0.,margin] if margin else [0.]):
                result=evaluate(rows,model,kind,split,m)
                save(out/f'{kind}.{split}.margin{m:.8g}.json',result)
                evaluations.append({k:v for k,v in result.items() if k!='predictions'})
    save(out/'calibration.json',calibration)
    save(out/'summary.json',dict(status='COMPLETE',circuits=35,trajectories=len(rows),
        split_circuits={s:sum(c['split']==s for c in cases) for s in ['train','calibration','test','transfer16']},
        recorded_stages=sum(len(r['trace']) for r in rows),evaluations=evaluations,
        observed_H_failed_trajectories=sum(r['trace'][-1]['H']<.999 for r in rows),
        interpretation='H is descriptive for fixed-epsilon data collection, not model-controlled acceptance; no online guarantee'))
    print(json.dumps(dict(status='COMPLETE',trajectories=len(rows))),flush=True)


if __name__=='__main__':main()
