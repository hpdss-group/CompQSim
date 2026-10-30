#!/usr/bin/env python3
"""New 24q native-planner fixed-cap2 triangle/RSS pairs; no policy changes."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
from types import SimpleNamespace
import square_sum_native_ab as b
from corpus_bench import ensure_reference

ROOT=b.ROOT
CORPUS=Path('/workspace/Quantum_Circuits_DCU_20261028/dataset/circuits')
EXPORTER=Path('/workspace/CompQSim/build/benchmark-tools/large-reference/compqsim_reference_export_large')
CASES=[
 ('QAOA','qaoa_regular3_n24_p2_s47'),
 ('QAOA','qaoa_regular3_n24_p5_s11'),
 ('QAOA','qaoa_regular4_n24_p2_s29'),
 ('QAOA','qaoa_regular4_n24_p3_s47'),
 ('QAOA','qaoa_regular5_n24_p2_s11'),
 ('QAOA','qaoa_dense_n24_p3_s29'),
 ('QFT','qft_exact_inverse_product_seed11_n24'),
 ('QFT','qft_exact_forward_ghz_n24'),
 ('QFT','qft_exact_inverse_basis_alternating_n24'),
 ('QFT','qft_approx_forward_max_distance_6_product_seed11_n24'),
 ('QFT','qft_approx_forward_max_distance_6_ghz_n24'),
 ('QFT','qft_approx_forward_max_distance_6_basis_alternating_n24'),
 ('VQE','vqe_scaling_vqe_su2_n24_r1_s47'),
 ('VQE','vqe_scaling_vqe_su2_n24_r6_s11'),
 ('VQE','vqe_scaling_vqe_real_amp_n24_r1_s29'),
 ('VQE','vqe_scaling_vqe_real_amp_n24_r6_s47'),
 ('VQE','vqe_scaling_vqe_two_local_n24_r3_s47'),
 ('VQE','vqe_scaling_vqe_two_local_n24_r6_s29'),
]


def plan_cases(out):
    old=json.loads((ROOT/'build/research-growth-cap/expanded-01/manifest.json').read_text())['cases']
    old.append(json.loads((ROOT/'build/research-growth-cap/supplement-01/manifest.json').read_text())['case'])
    old_names={c['case'] for c in old};old_hashes={c['qasm_sha256'] for c in old}
    cases=[]
    for family,name in CASES:
        qasm=CORPUS/name/'circuit.qasm';checksum=b.sha(qasm)
        b.require(name not in old_names and checksum not in old_hashes,'new case duplicates old panel')
        cmd=[str(EXPORTER),'--qasm',str(qasm),'--plan-only'];dest=out/'selection-plans'/name
        dest.parent.mkdir(exist_ok=True)
        rc,timeout,_,stdout,_=b.run_process(cmd,60,dest)
        b.require(rc==0 and not timeout,'native plan failed')
        plan=json.loads(stdout)
        b.require(plan['num_qubits']==24 and plan['stages']>=3,'selection needs >=3 native stages')
        b.require(plan['block_qubits']==16 and plan['group_qubits']==22,'unexpected native plan')
        sidecar=out/'metadata'/f'{name}.meta';sidecar.parent.mkdir(exist_ok=True)
        sidecar.write_text(f'qasm_sha256: {checksum}\nfamily: {family}\ncase: {name}\n')
        cases.append(dict(case=name,family=family,qubits=24,qasm=str(qasm),qasm_sha256=checksum,
            source_metadata_sha256=b.sha(qasm.parent/'metadata.json'),
            sidecar=str(sidecar),sidecar_sha256=b.sha(sidecar),plan=plan))
    b.require(len({c['qasm_sha256'] for c in cases})==18,'duplicate new QASM')
    return cases


def reference(c,out):
    job=dict(case=c['case'],family=c['family'],qubits=24,gates=c['plan']['num_ops'],
        global_phase=c['plan']['global_phase'],absolute_qasm=c['qasm'],qasm_sha256=c['qasm_sha256'])
    args=SimpleNamespace(results=str(out),reference_dir=None,reference_exporter=str(EXPORTER),reference_timeout=300)
    path,meta=ensure_reference(job,args)
    b.require(meta['identity']['qasm_sha256']==c['qasm_sha256'],'reference identity')
    return dict(c,reference=str(path),reference_sha256=meta['sha256'],reference_metadata=meta)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    out=a.out.resolve();b.require(not out.exists(),'retain previous attempts');out.mkdir(parents=True)
    os.environ.update(ROCR_VISIBLE_DEVICES='2',HIP_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1')
    os.environ['LD_LIBRARY_PATH']=':'.join(['/opt/dtk-26.04/hip/lib','/opt/dtk-26.04/lib','/opt/dtk-26.04/.hyhal/hydm/lib','/opt/mpi/lib','/workspace/CompQSim/third-party/hipSZ/install/lib'])
    os.sched_setaffinity(0,set(range(152,160)))
    old=json.loads((ROOT/'build/research-growth-cap/native-01/manifest.json').read_text())
    runners={v:old['runners'][v+'.cap2'] for v in ['triangle','square_sum']}
    for v,i in runners.items():
        b.require(b.sha(i['path'])==i['sha256'],'frozen cap2 binary changed')
        cache=Path(i['path']).with_name('CMakeCache.txt').read_text()
        b.require('COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP:STRING=2' in cache,'not cap2')
        b.require('COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH:BOOL=ON' not in cache,'budget search forbidden')
    cases=plan_cases(out)
    manifest=dict(status='REFERENCES',created_utc=b.utc(),cases=cases,runners=runners,
        source_sha256=b.sha(__file__),base_validator_sha256=b.sha(Path(b.__file__)),
        exporter=str(EXPORTER),exporter_sha256=b.sha(EXPORTER),physical_gpu=2,cpu_affinity=list(range(152,160)),
        reference_workers=2,ordinary_growth_cap=2,terminal_policy='original conditional x4 unchanged',
        initial_abs=b.ABS_INITIAL,warmup=1,repeats=3,expected_points=36,expected_formal_samples=108,
        planner='native automatic no block/group/checkpoint overrides',
        scope='18 new 24q circuits; no BV or 30q; new QASM hashes disjoint from old panel',
        guarantee='RSS is empirical, no deterministic or probabilistic certificate')
    b.save(out/'manifest.json',manifest)
    print(json.dumps(dict(status='PLANNED',cases=[(c['case'],c['plan']['stages']) for c in cases])),flush=True)
    completed={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(reference,c,out):c for c in cases}
        for f in as_completed(futures):
            c=f.result();completed[c['case']]=c
            b.save(out/'reference-progress.json',dict(completed=len(completed),expected=18))
            print(json.dumps(dict(status='REFERENCE',case=c['case'],completed=len(completed))),flush=True)
    cases=[completed[c['case']] for c in cases];manifest['cases']=cases;manifest['status']='RUNNING';b.save(out/'manifest.json',manifest)
    rows=[];current=None
    try:
        for ci,c in enumerate(cases):
            variants=['triangle','square_sum'] if ci%2==0 else ['square_sum','triangle']
            for variant in variants:
                current=dict(case=c['case'],variant=variant);print(json.dumps(dict(status='RUN',**current)),flush=True)
                i=runners[variant];b.require(b.sha(i['path'])==i['sha256'],'binary changed')
                dest=out/'runs'/c['case']/variant;dest.mkdir(parents=True);output=dest/'runner.jsonl'
                cmd=b.command_for(c,i['path'],variant,output);b.save(dest/'command.json',cmd)
                rc,timeout,seconds,stdout,_=b.run_process(cmd,180,dest/'run');b.require(not timeout,'native timeout')
                record=b.read_runner_record(output,stdout)
                b.require(record['config']['research_fidelity_growth_cap']==2,'cap differs')
                b.require(record['config'].get('research_fidelity_parameter_search','fixed_growth_cap')=='fixed_growth_cap','unexpected budget search')
                row=b.validate_result(record,c,variant,rc);row.update(return_code=rc,process_wall_seconds=seconds)
                b.save(dest/'validated.json',row);rows.append(row)
                b.save(out/'summary.json',dict(points=len(rows),formal_samples=3*len(rows),rows=rows))
                print(json.dumps({k:row[k] for k in ['case','variant','status','compression_ratio','median_wall_ms','H_min']}),flush=True)
    except BaseException as e:
        b.save(out/'failure.json',dict(active=current,completed_points=len(rows),error=repr(e)));raise
    b.require(len(rows)==36,'incomplete matrix')
    b.save(out/'completion.json',dict(status='COMPLETE',points=36,formal_samples=108,
        H_failed_points=sum(r['status']!='success' for r in rows),finished_utc=b.utc()))


if __name__=='__main__':main()
