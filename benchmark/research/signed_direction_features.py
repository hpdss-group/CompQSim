#!/usr/bin/env python3
"""Offline signed-direction study with causal codec features and fresh QASM holdouts.
No production controller, no normalized-H replacement, no probability claim.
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
import signed_correction_learning as old
from pfpl_bridge import Bridge
from stochastic_diagnostic import error_terms

ROOT=d4.REPO
EXTRA=['defect_mean_real','defect_mean_imag','defect_real_energy_fraction',
       'defect_real_sign_bias','defect_imag_sign_bias','defect_mean_energy_fraction',
       'block_energy_concentration','block_mean_energy_fraction','block_mean_real_std','block_mean_imag_std',
       'state_defect_real_cosine','state_defect_imag_cosine','previous_mean_real','previous_mean_imag',
       'mean_history_alignment','gate_span_log2','input_mean_real','input_mean_imag']
FAMILIES=['QAOA','QFT','VQE_RealAmp','VQE_SU2','VQE_TwoLocal']
FEATURES=old.FEATURES+EXTRA+[f'family_{f}' for f in FAMILIES]


def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected():
    prior=old.selection()
    items=[dict(x,split='train') for x in prior if x['qubits']==12]
    new=[('QAOA',f'qaoa_regular3_n12_p3_s{s}') for s in [11,29,47]]
    new += [(f,v) for f,kind in [('VQE_SU2','su2'),('VQE_RealAmp','real_amp'),('VQE_TwoLocal','two_local')]
            for v in [f'vqe_scaling_vqe_{kind}_n12_r6_s{s}' for s in [11,29,47]]]
    new += [('QFT',name) for name in ['qft_exact_forward_basis_alternating_n12',
               'qft_exact_inverse_basis_alternating_n12','qft_approx_forward_max_distance_6_product_seed11_n12']]
    for family,name in new:
        items.append(dict(family=family,case=name,split='test',qubits=12,
                          qasm_sha256=sha(d4.CORPUS/name/'circuit.qasm')))
    for family in FAMILIES:
        origin=next(x for x in items if x['family']==family and x['split']=='test')
        name=origin['case'].replace('n12','n16')
        items.append(dict(family=family,case=name,split='transfer16',qubits=16,
                          qasm_sha256=sha(d4.CORPUS/name/'circuit.qasm')))
    old_hashes={x['qasm_sha256'] for x in prior}
    assert all(x['qasm_sha256'] not in old_hashes for x in items if x['split']!='train')
    assert len({x['qasm_sha256'] for x in items})==50
    for family in FAMILIES:
        group=sorted([x for x in items if x['family']==family and x['split']=='train'],key=lambda x:x['case'])
        for i,x in enumerate(group):x['fold']=i%3
    return items


def cheap_features(before,after,chunk,history):
    """Current local defect only. Lag means are heuristics, not propagated directions."""
    u=np.asarray(before,np.complex128);e=np.asarray(after,np.complex128)-u
    n=u.size;energy=float(np.vdot(e,e).real);rms=math.sqrt(energy/n)
    den=max(rms,1e-30);means=e.mean()/den
    real_energy=float(np.dot(e.real,e.real))/max(energy,1e-60)
    blocks=e.reshape(16,-1);be=np.sum(abs(blocks)**2,axis=1);bm=blocks.mean(axis=1)/den
    input_energy=float(np.vdot(u,u).real);input_rms=math.sqrt(input_energy/n)
    dot=np.vdot(u,e)/max(math.sqrt(input_energy*energy),1e-30)
    prev=history if history is not None else (0.,0.)
    values=[float(means.real),float(means.imag),real_energy,float(np.sign(e.real).mean()),
        float(np.sign(e.imag).mean()),float(abs(means)**2),float(np.dot(be,be))/max(energy**2,1e-60),
        float(np.mean(abs(bm)**2)),float(bm.real.std()),float(bm.imag.std()),
        float(dot.real),float(dot.imag),prev[0],prev[1],
        float(means.real*prev[0]+means.imag*prev[1]),math.log2(max(1,len(chunk))),
        float(u.mean().real/max(input_rms,1e-30)),float(u.mean().imag/max(input_rms,1e-30))]
    assert np.isfinite(values).all()
    return values,(float(means.real),float(means.imag))


def trajectory(case,item,epsilon,bridge):
    state=np.zeros(1<<case['qubits'],np.complex64);state[0]=1
    indices=np.arange(state.size);Q=S=Q4=L=0.;history=None;previous_error2=0.;trace=[]
    for k,(chunk,ref) in enumerate(zip(case['chunks'],case['references'])):
        for gate in chunk:d4.candidate_gate(state,gate,indices)
        restored,codec=bridge.roundtrip(state,epsilon)
        defect=restored.astype(np.complex128)-state
        assert np.max(abs(defect.view(np.float64)))<=epsilon
        local=d4.measure(state,restored);actual=d4.measure(ref,restored)
        terms=error_terms(ref,state,restored)
        scale=max(terms['pre_error_l2_sq']+terms['defect_l2_sq']+abs(terms['cross_term']),1e-300)
        assert abs(terms['identity_residual'])<=1e-10*scale
        alpha=local['angle'];Q+=alpha**2;S+=alpha;Q4+=alpha**4;L+=local['log_norm']
        base=old.features(k,case['stages'],case['qubits'],epsilon,Q,S,Q4,alpha,L,local['log_norm'],chunk)
        extra,history=cheap_features(state,restored,chunk,history)
        x=base+extra+[float(case['family']==f) for f in FAMILIES]
        D=max(Q,old.FLOOR);theta2=actual['angle']**2
        rho_valid=k>0 and terms['pre_error_l2_sq']>1e-16 and terms['defect_l2_sq']>1e-24
        trace.append(dict(stage=k,features=x,Q=Q,scale=D,theta_squared=theta2,
            target_R=(theta2-Q)/D,target_rho=(terms['real_cosine'] if rho_valid else None),
            rho_excluded_reason=('first_stage' if k==0 else 'low_signal') if not rho_valid else None,
            local_angle=alpha,local_log_norm=local['log_norm'],sum_log_norm=L,
            gate_error_energy_change=terms['pre_error_l2_sq']-previous_error2,
            H=1-abs(actual['overlap_squared']-1),output_norm=actual['output_norm'],
            **terms,**codec))
        previous_error2=terms['post_error_l2_sq'];state=restored
    return dict(case=case['case'],family=case['family'],split=item['split'],fold=item.get('fold'),
        qubits=case['qubits'],qasm_sha256=case['qasm_sha256'],stages=case['stages'],epsilon=epsilon,trace=trace)


def points(rows,target):
    return [(r,t) for r in rows for t in r['trace'] if t['target_'+target] is not None]


def fit(rows,target,indices,penalty):
    data=points(rows,target);X=np.array([[t['features'][j] for j in indices] for _,t in data]);y=np.array([t['target_'+target] for _,t in data])
    counts={r['case']:sum(rr['case']==r['case'] for rr,_ in data) for r,_ in data}
    w=np.array([1/counts[r['case']] for r,_ in data]);w/=w.sum()
    mean=np.sum(X*w[:,None],axis=0);std=np.maximum(np.sqrt(np.sum((X-mean)**2*w[:,None],axis=0)),1e-9)
    A=np.column_stack([np.ones(len(X)),(X-mean)/std]);reg=np.eye(A.shape[1])*penalty;reg[0,0]=0
    beta=np.linalg.solve(A.T@(w[:,None]*A)+reg,A.T@(w*y))
    return dict(target=target,indices=indices,mean=mean.tolist(),std=std.tolist(),beta=beta.tolist(),penalty=penalty)


def predict(model,t):
    z=(np.array([t['features'][j] for j in model['indices']])-model['mean'])/model['std']
    y=float(np.dot(np.r_[1.,z],model['beta']))
    return float(np.clip(y,-1,1)) if model['target']=='rho' else max(-1.,y)


def metrics(rows,target,model=None):
    data=points(rows,target);truth=np.array([t['target_'+target] for _,t in data]);pred=np.array([predict(model,t) if model else 0. for _,t in data])
    error=pred-truth;negative=truth<-.02;positive=truth>.02;guessed=pred<-.02
    tpr=float(np.mean(pred[negative]<-.02)) if negative.any() else None
    tnr=float(np.mean(pred[positive]>=-.02)) if positive.any() else None
    worst={};over_credit=credit=0;family={};weights=[]
    for i,(r,t) in enumerate(data):
        key=f"{r['case']}.k{r['stages']}.e{r['epsilon']}"
        worst[key]=max(worst.get(key,0.),float(truth[i]-pred[i]))
        family.setdefault(r['family'],[]).append(float(abs(error[i])))
        if target=='R':
            up=max(0.,t['Q']+pred[i]*t['scale']);credit+=up<t['Q']-1e-14
            over_credit+=(up<t['Q']-1e-14 and t['theta_squared']>up+1e-14)
            weights.append(t['scale'])
        else:weights.append(2*math.sqrt(t['pre_error_l2_sq']*t['defect_l2_sq']))
    weights=np.array(weights);weights/=weights.sum()
    return dict(points=len(data),circuits=len({r['case'] for r,_ in data}),MAE=float(abs(error).mean()),
        RMSE=float(np.sqrt(np.mean(error**2))),contribution_weighted_MAE=float(weights@abs(error)),
        negative_base_rate=float(np.mean(truth<0)),strong_negative_base_rate=float(negative.mean()),
        predicted_negative_count=int(guessed.sum()),negative_precision=(float(np.mean(truth[guessed]<0)) if guessed.any() else None),
        strong_negative_recall=tpr,positive_specificity=tnr,balanced_accuracy=((tpr+tnr)/2 if tpr is not None and tnr is not None else None),
        trajectory_worst_underprediction_max=max(worst.values()),trajectory_worst_underprediction_p95=float(np.quantile(list(worst.values()),.95)),
        correction_credit_points=int(credit),incorrect_credit_points=int(over_credit),
        family_MAE={f:float(np.mean(v)) for f,v in family.items()})


def select_model(train,target):
    candidates=[]
    groups=[('base',list(range(len(old.FEATURES)))),('rich',list(range(len(FEATURES))))]
    for name,indices in groups:
        for penalty in [.01,.1,1.]:
            folds=[]
            for fold in range(3):
                fitting=[r for r in train if r['fold']!=fold];validation=[r for r in train if r['fold']==fold]
                model=fit(fitting,target,indices,penalty);folds.append(metrics(validation,target,model)['MAE'])
            candidates.append(dict(feature_set=name,indices=indices,penalty=penalty,fold_MAE=folds,mean_MAE=float(np.mean(folds))))
    best=min(candidates,key=lambda x:x['mean_MAE'])
    zero=float(np.mean([metrics([r for r in train if r['fold']==fold],target)['MAE'] for fold in range(3)]))
    return fit(train,target,best['indices'],best['penalty']),dict(candidates=candidates,selected=best,zero_CV_MAE=zero)


def persistence(rows):
    out={}
    for family in FAMILIES:
        pairs=[];values=[]
        for r in rows:
            if r['family']!=family:continue
            tr=r['trace']
            values += [t['target_rho'] for t in tr if t['target_rho'] is not None]
            pairs += [(a['target_rho'],b['target_rho']) for a,b in zip(tr,tr[1:])
                      if a['target_rho'] is not None and b['target_rho'] is not None and abs(a['target_rho'])>.02 and abs(b['target_rho'])>.02]
        out[family]=dict(defined=len(values),strong_adjacent_pairs=len(pairs),
            same_sign_fraction=(sum(a*b>0 for a,b in pairs)/len(pairs) if pairs else None),
            mean_rho=float(np.mean(values)),rho_p05=float(np.quantile(values,.05)),rho_p95=float(np.quantile(values,.95)))
    return out


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out.resolve()
    assert not out.exists();out.mkdir(parents=True);os.sched_setaffinity(0,set(range(168,176)))
    cases=selected();helper=ROOT/'build/dtk-hip-release/compqsim_research_roundtrip'
    manifest=dict(status='PLANNED',cases=cases,features=FEATURES,physical_gpu=3,stages=[6,12],epsilon_powers=[-16,-15,-14],
        helper_sha256=sha(helper),source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(old.__file__),Path(d4.__file__)]},
        scope='CPU FP32 gates and fixed research cuts, true PFPLraw AoS, independent FP64 tensor oracle; NOT native planner',
        selection='Old 30 circuits are now exploration/training. 15 entirely new 12q QASM hashes and 5 new 16q hashes locked before collection.',
        model_policy='ridge base/rich x penalties .01/.1/1, select by 3-fold circuit CV on old train only; no margins',
        closed_loop_gate='R/Q MAE improves by >=5% on BOTH fresh test and transfer, max underprediction does not exceed zero baseline, and >=3/5 family MAEs improve on each split',
        no_online_oracle='No true old error length or previous true rho is a feature; historical defect means are not propagated error directions')
    save(out/'manifest.json',manifest);rows=[]
    try:
        with (out/'bridge.stderr').open('w') as err:
            with Bridge(helper,block=4096,physical_gpu=3,stderr=err) as bridge:
                # Freeze selected coefficients before even generating fresh holdout trajectories.
                for split in ['train','test','transfer16']:
                    for item in [c for c in cases if c['split']==split]:
                        for K in [6,12]:
                            case=d4.prepare_case(item['family'],item['case'],K);assert case['qasm_sha256']==item['qasm_sha256']
                            for power in [-16,-15,-14]:
                                ep=2.**(power-(item['qubits']-12)/2);row=trajectory(case,item,ep,bridge);rows.append(row)
                                save(out/f"{item['case']}.k{K}.e{int(math.log2(ep))}.json",row)
                        print(json.dumps(dict(status='DATA',case=item['case'],split=split,completed=len(rows))),flush=True)
                    if split=='train':
                        models={};cv={}
                        for target in ['rho','R']:models[target],cv[target]=select_model(rows,target)
                        save(out/'models-frozen-before-test.json',models);save(out/'train-cv.json',cv)
                        print(json.dumps(dict(status='MODELS_FROZEN',selected={k:v['selected'] for k,v in cv.items()})),flush=True)
    except BaseException as e:save(out/'failure.json',dict(error=repr(e),completed=len(rows)));raise
    evaluations={};gate=True
    for split in ['test','transfer16']:
        data=[r for r in rows if r['split']==split];evaluations[split]={}
        for target in ['rho','R']:
            zero=metrics(data,target);learned=metrics(data,target,models[target]);evaluations[split][target]=dict(zero=zero,learned=learned)
            if target=='R':
                gate &= learned['MAE']<=.95*zero['MAE'] and learned['trajectory_worst_underprediction_max']<=zero['trajectory_worst_underprediction_max']
                gate &= sum(learned['family_MAE'][f]<zero['family_MAE'][f] for f in FAMILIES)>=3
    save(out/'summary.json',dict(status='COMPLETE',circuits=50,trajectories=len(rows),recorded_stages=sum(len(r['trace']) for r in rows),
        split_circuits={s:sum(c['split']==s for c in cases) for s in ['train','test','transfer16']},evaluations=evaluations,
        rho_excluded=sum(t['target_rho'] is None for r in rows for t in r['trace']),
        rho_exclusion_reasons={k:sum(t['rho_excluded_reason']==k for r in rows for t in r['trace']) for k in ['first_stage','low_signal']},
        persistence=persistence(rows),closed_loop_gate_pass=bool(gate),closed_loop_status='ELIGIBLE_FOR_REVIEW' if gate else 'NOT_RUN_GATE_FAILED',
        fixed_epsilon_H_failed_trajectories=sum(r['trace'][-1]['H']<.999 for r in rows),
        minimum_observed_H=min(r['trace'][-1]['H'] for r in rows),
        claim='Empirical prediction only; rho_E is not substituted for angular correction; H is descriptive fixed-epsilon sampling'))
    print(json.dumps(dict(status='COMPLETE',trajectories=len(rows),gate=bool(gate))),flush=True)


if __name__=='__main__':main()
