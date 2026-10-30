#!/usr/bin/env python3
"""Fixed-ABS native PFPL versus subtractive dither, CPU front/back ends.
Native GPU packing of exact integer indices; no production controller changes.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
import numpy as np
import direction4_model as d4
import dither_quantization as dq
from pfpl_bridge import Bridge
from stochastic_diagnostic import error_terms

ROOT=d4.REPO
CASES=[('QAOA','qaoa_regular3_n12_p2_s29'),('QFT','qft_exact_inverse_ghz_n12'),
       ('VQE_SU2','vqe_scaling_vqe_su2_n12_r3_s29'),('VQE_RealAmp','vqe_scaling_vqe_real_amp_n12_r3_s29')]
SEEDS=[11,29,47,71]
MODES=['native_pfpl','naive','guarded']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def elapsed(t):return (time.perf_counter()-t)*1000


def roundtrip(state,epsilon,mode,key,bridge):
    prep=post=0.;header=b'';info={}
    if mode=='native_pfpl':
        restored,codec=bridge.roundtrip(state,epsilon)
    else:
        start=time.perf_counter();q,header,info=dq.encode_indices(state,epsilon,mode,key);prep=elapsed(start)
        decoded,codec=bridge.roundtrip(q,.5)
        dq.require_exact_indices(q,decoded)
        start=time.perf_counter();restored=dq.decode_indices(decoded,header);post=elapsed(start)
    error=abs((restored.astype(np.complex128)-state).view(np.float64))
    return restored,dict(**codec,codec_packet_bytes=codec['serialized_bytes'],
        packet_bytes=codec['serialized_bytes']+len(header),dither_header_bytes=len(header),header_hex=header.hex(),
        cpu_encode_frontend_ms=prep,cpu_decode_postprocess_ms=post,
        max_scalar_abs_error=float(error.max()),abs_violating_scalars=int(np.count_nonzero(error>epsilon)),
        index_bitwise_preserved=(True if mode!='native_pfpl' else None),frontend=info)


def rollout(case,epsilon,mode,seed,bridge,capture=False):
    n=case['qubits'];state=np.zeros(1<<n,np.complex64);state[0]=1;indices=np.arange(state.size)
    Q=S=L=previous=0.;trace=[];frozen=None;start=time.perf_counter()
    for k,(chunk,ref) in enumerate(zip(case['chunks'],case['references'])):
        for gate in chunk:d4.candidate_gate(state,gate,indices)
        key=dq.stage_key(case['qasm_sha256'],epsilon,mode,seed or 0,k)
        restored,packet=roundtrip(state,epsilon,mode,key,bridge)
        terms=error_terms(ref,state,restored);den=max(terms['pre_error_l2_sq']+terms['defect_l2_sq']+abs(terms['cross_term']),1e-300)
        assert abs(terms['identity_residual'])<=1e-10*den
        local=d4.measure(state,restored);actual=d4.measure(ref,restored)
        Q+=local['angle']**2;S+=local['angle'];L+=local['log_norm']
        trace.append(dict(stage=k,stage_key=list(key) if mode!='native_pfpl' else None,
            local_angle=local['angle'],sum_alpha2=Q,sum_alpha=S,sum_log_norm=L,
            effective_angle=actual['angle'],H=1-abs(actual['overlap_squared']-1),
            G2=actual['overlap_squared'],output_norm=actual['output_norm'],reference_norm=actual['input_norm'],
            gate_error_energy_change=terms['pre_error_l2_sq']-previous,**terms,**packet))
        if capture and k>=case['stages']//2 and frozen is None and terms['pre_error_l2_sq']>1e-16:
            frozen=dict(before=state.copy(),reference=ref.copy(),stage=k,native_cross=terms['cross_term'],
                        old_error_energy=terms['pre_error_l2_sq'])
        previous=terms['post_error_l2_sq'];state=restored
    end=trace[-1];sum_defect=sum(t['defect_l2_sq'] for t in trace);sum_cross=sum(t['cross_term'] for t in trace)
    gate_change=sum(t['gate_error_energy_change'] for t in trace)
    assert abs(end['post_error_l2_sq']-sum_defect-sum_cross-gate_change)<=1e-10*max(sum_defect+abs(sum_cross)+abs(gate_change),1e-300)
    return dict(case=case['case'],family=case['family'],qubits=n,stages=case['stages'],mode=mode,seed=seed,
        qasm_sha256=case['qasm_sha256'],epsilon=epsilon,trace=trace,H=end['H'],H_pass=end['H']>=.999,
        output_norm=end['output_norm'],G2=end['G2'],reference_norm=end['reference_norm'],
        packet_bytes=end['packet_bytes'],raw_state_bytes=state.nbytes,compression_ratio=state.nbytes/end['packet_bytes'],
        sum_defect_energy=sum_defect,sum_cross_term=sum_cross,cross_over_defect_energy=sum_cross/sum_defect if sum_defect else None,
        angle_squared_over_rss=end['effective_angle']**2/Q if Q else None,
        abs_violating_scalars=sum(t['abs_violating_scalars'] for t in trace),
        maximum_abs_error_ratio=max(t['max_scalar_abs_error']/epsilon for t in trace),
        total_cpu_encode_frontend_ms=sum(t['cpu_encode_frontend_ms'] for t in trace),
        total_cpu_decode_postprocess_ms=sum(t['cpu_decode_postprocess_ms'] for t in trace),
        total_gpu_codec_ms=sum(t['encode_decode_ms'] for t in trace),total_transfer_ms=sum(t['transfer_ms'] for t in trace),
        research_wall_ms=elapsed(start),final_state_sha256=hashlib.sha256(state.tobytes()).hexdigest()),frozen


def conditional_probe(case,epsilon,frozen,bridge):
    assert frozen['old_error_energy']>1e-16
    before,ref=frozen['before'],frozen['reference'];results=[];mean_error=np.zeros(2*before.size,np.float64)
    for seed in range(10000,10064):
        key=dq.stage_key(case['qasm_sha256'],epsilon,'guarded',seed,frozen['stage'])
        restored,packet=roundtrip(before,epsilon,'guarded',key,bridge)
        terms=error_terms(ref,before,restored);error=(restored.astype(np.complex128)-before).view(np.float64)
        mean_error+=error
        results.append(dict(seed=seed,key=list(key),cross=terms['cross_term'],rho=terms['real_cosine'],
            defect_energy=terms['defect_l2_sq'],mean_scalar_error=float(error.mean()),abs_violating_scalars=packet['abs_violating_scalars']))
    cross=np.array([r['cross'] for r in results]);means=np.array([r['mean_scalar_error'] for r in results]);mean_error/=len(results)
    return dict(case=case['case'],qubits=case['qubits'],epsilon=epsilon,stage=frozen['stage'],samples=64,
        old_error_energy=frozen['old_error_energy'],native_deterministic_cross=frozen['native_cross'],
        dither_cross_mean=float(cross.mean()),dither_cross_std=float(cross.std(ddof=1)),
        dither_cross_standard_error=float(cross.std(ddof=1)/8),
        mean_scalar_error=float(means.mean()),mean_scalar_error_standard_error=float(means.std(ddof=1)/8),
        mean_error_vector_l2=float(np.linalg.norm(mean_error)),
        average_defect_energy=float(np.mean([r['defect_energy'] for r in results])),
        normalized_mean_cross=float(cross.mean()/np.mean([r['defect_energy'] for r in results])),
        scope='fixed precompression state and propagated nonzero old error; 64 finite PRNG stage keys; descriptive standard error, not a probability certificate',results=results)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();out=a.out.resolve()
    assert not out.exists();out.mkdir(parents=True);os.sched_setaffinity(0,set(range(168,176)))
    helper=ROOT/'build/dtk-hip-release/compqsim_research_roundtrip'
    cases=[d4.prepare_case(f,name.replace('n12',f'n{n}'),12) for n in [12,16] for f,name in CASES]
    manifest=dict(status='PLANNED',cases=[{k:c[k] for k in ['case','family','qubits','stages','qasm_sha256']} for c in cases],
        physical_gpu=3,cpu_affinity=list(range(168,176)),modes=MODES,seeds=SEEDS,base_epsilon_powers=[-16,-15,-14],
        epsilon_scaling='multiply by 2^(-(n-12)/2) for equal relative scale across n; all arms at a given n share advertised ABS',
        expected_trajectories=216,conditional_probes=8,conditional_seeds=64,
        sources={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(dq.__file__),Path(d4.__file__),ROOT/'benchmark/research/pfpl_bridge.py']},
        helper=str(helper),helper_sha256=sha(helper),python=platform.python_version(),numpy=np.__version__,
        decoder='40-byte DTHR v1 header: count, 128-bit Philox key, actual float64 Delta; PRNG is NumPy Philox raw uint64 top24 midpoint; rounding np.rint; no random access contract',
        packing='FP32 exact integer indices packed by unchanged GPU PFPLraw ABS .5; bitwise uint32 verification before subtraction',
        guard='full FP32 ULP at upward neighbor of max|input|+ABS, selected before dither; actual Delta=2(ABS-guard); g>=ABS unsupported',
        zero_policy='No skipping: zero index payload still subtracts regenerated dither, including zero codec blocks',
        precision='finite discrete PRNG, FP64 front/back arithmetic, final FP32 cast; empirical strict ABS checks, no continuous-uniform guarantee',
        packet_scope='underlying complete codec packet bytes plus one real 40-byte serialized dither header per entire state packet',
        timing='CPU encode frontend, CPU decode postprocess, GPU encode+decode, transfers separately; pipe/CPU gates/oracle in research_wall, NOT native simulate E2E',
        policy='fixed advertised ABS chosen before sampling; no rejection/conditioning/filtering; all H/ABS failures retained',
        scope='CPU FP32 gates at12 research cuts, independent FP64 reference, native GPU PFPL packer; not production native planner/controller')
    save(out/'manifest.json',manifest);rows=[];probes=[];current=None
    try:
        with (out/'bridge.stderr').open('w') as err:
            with Bridge(helper,block=4096,physical_gpu=3,stderr=err) as bridge:
                # One explicit excluded smoke warmup removes helper startup from measured codec sums.
                warm=np.ones(4096,np.complex64)*np.complex64(.001+.002j);bridge.roundtrip(warm,2**-16)
                for case in cases:
                    for power in [-16,-15,-14]:
                        epsilon=2.**(power-(case['qubits']-12)/2)
                        for mode in MODES:
                            for seed in ([None] if mode=='native_pfpl' else SEEDS):
                                current=dict(case=case['case'],epsilon=epsilon,mode=mode,seed=seed)
                                row,frozen=rollout(case,epsilon,mode,seed,bridge,capture=mode=='native_pfpl' and power==-15)
                                rows.append(row);save(out/f"{case['case']}.{mode}.e{int(math.log2(epsilon))}.s{seed}.json",row)
                                if frozen is not None:
                                    np.savez(out/f"{case['case']}.frozen.npz",before=frozen['before'],reference=frozen['reference'])
                                    probes.append((case,epsilon,frozen))
                        print(json.dumps(dict(status='DATA',case=case['case'],epsilon=epsilon,completed=len(rows))),flush=True)
                assert len(probes)==8,'nonzero current-frame conditional probes required'
                for case,epsilon,frozen in probes:
                    result=conditional_probe(case,epsilon,frozen,bridge)
                    save(out/f"{case['case']}.conditional.json",result)
                    print(json.dumps(dict(status='PROBE',case=case['case'],mean_cross=result['dither_cross_mean'],se=result['dither_cross_standard_error'])),flush=True)
    except BaseException as e:save(out/'failure.json',dict(error=repr(e),active=current,completed=len(rows)));raise
    assert len(rows)==216
    summaries=[]
    for case in cases:
        for power in [-16,-15,-14]:
            epsilon=2.**(power-(case['qubits']-12)/2)
            for mode in MODES:
                rr=[r for r in rows if r['case']==case['case'] and r['epsilon']==epsilon and r['mode']==mode]
                baseline=next(r for r in rows if r['case']==case['case'] and r['epsilon']==epsilon and r['mode']=='native_pfpl')
                summaries.append(dict(case=case['case'],family=case['family'],qubits=case['qubits'],epsilon=epsilon,mode=mode,samples=len(rr),
                    H_min=min(r['H'] for r in rr),H_mean=float(np.mean([r['H'] for r in rr])),H_failures=sum(not r['H_pass'] for r in rr),
                    mean_packet_bytes=float(np.mean([r['packet_bytes'] for r in rr])),
                    mean_packet_change_pct=100*(np.mean([r['packet_bytes'] for r in rr])/baseline['packet_bytes']-1),
                    compression_ratio=baseline['raw_state_bytes']/float(np.mean([r['packet_bytes'] for r in rr])),
                    mean_cross_over_defect_energy=float(np.mean([r['cross_over_defect_energy'] for r in rr])),
                    max_abs_cross_over_defect_energy=max(abs(r['cross_over_defect_energy']) for r in rr),
                    mean_angle_squared_over_rss=float(np.mean([r['angle_squared_over_rss'] for r in rr])),
                    abs_violating_scalars=sum(r['abs_violating_scalars'] for r in rr),
                    maximum_abs_error_ratio=max(r['maximum_abs_error_ratio'] for r in rr),
                    **{k:float(np.median([r[k] for r in rr])) for k in ['total_cpu_encode_frontend_ms','total_cpu_decode_postprocess_ms','total_gpu_codec_ms','total_transfer_ms','research_wall_ms']}))
    save(out/'summary.json',dict(status='COMPLETE',trajectories=216,recorded_stages=2592,conditional_probes=8,conditional_draws=512,
        fixed_abs_H_failures=sum(not r['H_pass'] for r in rows),abs_violating_scalars=sum(r['abs_violating_scalars'] for r in rows),
        results=summaries,claim='fixed-ABS component experiment, not same-H comparison or online fidelity guarantee'))
    print(json.dumps(dict(status='COMPLETE',trajectories=len(rows))),flush=True)


if __name__=='__main__':main()
