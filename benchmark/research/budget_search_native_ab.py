#!/usr/bin/env python3
"""Four-case native A/B for default-off modeled-budget ABS parameter search."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import square_sum_native_ab as b

ROOT=b.ROOT
BUILD=ROOT/'build/dtk-hip-budget-research'
OLD=ROOT/'build/research-growth-cap/native-01'
CASES=['qaoa_regular3_n24_p2_s29','qft_exact_forward_product_seed11_n24',
       'vqe_scaling_vqe_su2_n24_r3_s29','vqe_scaling_vqe_real_amp_n24_r3_s29']


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    out=a.out.resolve();b.require(not out.exists(),'new evidence directory required');out.mkdir(parents=True)
    old=json.loads((OLD/'manifest.json').read_text())
    bank=json.loads((ROOT/'build/research-growth-cap/expanded-01/manifest.json').read_text())
    cases=[next(c for c in bank['cases'] if c['case']==name) for name in CASES]
    for c in cases:
        b.require(b.sha(c['qasm'])==c['qasm_sha256'],'QASM changed')
        b.require(Path(c['reference']).stat().st_size==16*(1<<24) and b.sha(c['reference'])==c['reference_sha256'],'reference changed')
    runners={}
    for variant in ['triangle','square_sum']:
        runners[variant+'.fixed']=old['runners'][variant+'.cap2']
        b.require(b.sha(runners[variant+'.fixed']['path'])==runners[variant+'.fixed']['sha256'],'baseline changed')
    manifest=dict(cases=cases,runners=runners,physical_gpu=2,cpu_affinity=list(range(152,160)),
        warmup=1,repeats=3,expected_points=16,formal_samples=48,
        search='stable norm-root endpoint; geometric shells with 64 samples; first sampled local boundary, 48 refinements',
        limitations='not a global maximum; may miss narrow holes; does not chase remote phase-flip reentry; numerical infeasibility can truncate search',
        retained='utilization .8, terminal norm and angular reservation, real acceptance/retry/exact fallback, native planner, original PFPLraw',
        source_sha256={p:b.sha(ROOT/p) for p in ['CMakeLists.txt','src/compression/error_control.cpp',
            'benchmark/circuit/circuit_bench.cpp','tests/unit/budget_search_research_tests.cpp',
            'benchmark/research/budget_search_native_ab.py']})
    b.save(out/'manifest.json',manifest)
    for variant in ['triangle','square_sum']:
        dest=out/'binaries'/variant;dest.mkdir(parents=True)
        cmds=[['cmake','-S',str(ROOT),'-B',str(BUILD),'-DCOMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=ON',
              '-DCOMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM='+('ON' if variant=='square_sum' else 'OFF')],
              ['cmake','--build',str(BUILD),'--target','compqsim_circuit_bench',
               'compqsim_budget_search_tests_0','compqsim_budget_search_tests_1','-j','4'],
              [str(BUILD/'compqsim_budget_search_tests_0')],[str(BUILD/'compqsim_budget_search_tests_1')]]
        for name,cmd in zip(['configure','build','unit-triangle','unit-square-sum'],cmds):
            with (dest/(name+'.log')).open('w') as log:
                subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=300,check=True)
        for f in ['compqsim_circuit_bench','CMakeCache.txt']:shutil.copy2(BUILD/f,dest/f)
        runners[variant+'.budget']=dict(path=str(dest/'compqsim_circuit_bench'),
            sha256=b.sha(dest/'compqsim_circuit_bench'),cache_sha256=b.sha(dest/'CMakeCache.txt'),variant=variant)
        b.save(out/'manifest.json',manifest)
    os.environ.update(ROCR_VISIBLE_DEVICES='2',HIP_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1')
    os.environ['LD_LIBRARY_PATH']=':'.join(['/opt/dtk-26.04/hip/lib','/opt/dtk-26.04/lib','/opt/dtk-26.04/.hyhal/hydm/lib','/opt/mpi/lib','/workspace/CompQSim/third-party/hipSZ/install/lib'])
    os.sched_setaffinity(0,set(range(152,160)))
    rows=[];current=None
    try:
        for ci,c in enumerate(cases):
            labels=['triangle.fixed','triangle.budget','square_sum.fixed','square_sum.budget']
            if ci%2:labels.reverse()
            for label in labels:
                current=dict(case=c['case'],label=label);print(json.dumps(dict(status='RUN',**current)),flush=True)
                i=runners[label];b.require(b.sha(i['path'])==i['sha256'],'binary changed')
                dest=out/'runs'/c['case']/label;dest.mkdir(parents=True);output=dest/'runner.jsonl'
                cmd=b.command_for(c,i['path'],label,output);b.save(dest/'command.json',cmd)
                rc,timeout,seconds,stdout,_=b.run_process(cmd,180,dest/'run');b.require(not timeout,'timeout')
                record=b.read_runner_record(output,stdout)
                variant=label.split('.')[0];mode=label.split('.')[1]
                b.require(record['config'].get('research_fidelity_parameter_search','fixed_growth_cap')==
                          ('budget_local_bracket' if mode=='budget' else 'fixed_growth_cap'),'search mode label')
                row=b.validate_result(record,c,variant,rc);row.update(search=mode,label=label,return_code=rc,process_wall_seconds=seconds)
                b.save(dest/'validated.json',row);rows.append(row)
                b.save(out/'summary.json',dict(points=len(rows),formal_samples=3*len(rows),rows=rows))
                print(json.dumps({k:row[k] for k in ['case','label','status','compression_ratio','median_wall_ms','H_min']}),flush=True)
    except BaseException as e:
        b.save(out/'failure.json',dict(active=current,completed_points=len(rows),error=repr(e)));raise
    b.require(len(rows)==16,'incomplete native matrix')
    b.save(out/'completion.json',dict(status='COMPLETE',points=16,formal_samples=48,
        H_failed_points=sum(r['status']!='success' for r in rows),finished_utc=b.utc()))


if __name__=='__main__':main()
