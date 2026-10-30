#!/usr/bin/env python3
"""Frozen five-case RSS cap2 / budget lambda1 / budget dynamic-lambda matrix."""
import argparse,json,os,shutil
from pathlib import Path
import square_sum_native_ab as b
ROOT=b.ROOT
CASES=['qaoa_regular3_n24_p2_s29','qft_exact_forward_product_seed11_n24',
 'vqe_scaling_vqe_su2_n24_r3_s29','vqe_scaling_vqe_real_amp_n24_r3_s29',
 'qft_approx_forward_max_distance_6_ghz_n24']
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 out=a.out.resolve();b.require(not out.exists(),'new output required');out.mkdir(parents=True)
 bank=[]
 for p in ['build/research-growth-cap/expanded-01/manifest.json','build/research-square-sum/expanded-01/manifest.json']:
  bank+=json.loads((ROOT/p).read_text())['cases']
 cases=[next(c for c in bank if c['case']==n) for n in CASES]
 for c in cases:
  b.require(b.sha(c['qasm'])==c['qasm_sha256'],'QASM hash');b.require(b.sha(c['reference'])==c['reference_sha256'],'reference hash')
 runners={}
 paths={'cap2':'build/research-growth-cap/native-01/binaries/square_sum.cap2',
 'lambda1':'build/research-budget-search/native-01/binaries/square_sum',
 'dynamic':'build/dtk-hip-budget-research'}
 for label,p in paths.items():
  dest=out/'binaries'/label;dest.mkdir(parents=True)
  for f in ['compqsim_circuit_bench','CMakeCache.txt']:shutil.copy2(ROOT/p/f,dest/f)
  runners[label]={'path':str(dest/'compqsim_circuit_bench'),'sha256':b.sha(dest/'compqsim_circuit_bench')}
 source=['CMakeLists.txt','src/compression/dynamic_lambda.hpp','src/runtime/window_driver.cpp',
 'src/compression/error_control.cpp','include/compqsim/result.hpp','benchmark/circuit/circuit_bench.cpp',
 'tests/unit/dynamic_lambda_research_tests.cpp','benchmark/research/dynamic_lambda_native_ab.py']
 manifest=dict(cases=cases,runners=runners,physical_gpu=2,cpu_affinity=list(range(152,160)),warmup=1,repeats=3,
  expected_points=15,formal_samples=45,policy='mismatch_ema_v1',initial_lambda=.25,
  target='1/(1+4*m)',update='accepted: .5*old+.5*target; rejected: min(.5*old+.5*target,.5*old); clamp [.05,1]',
  proposal='p uncapped budget search; growth a+lambda*(p-a); tightening p directly; invalid model a',
  limitation='heuristic constants frozen before this matrix; no optimality or probability guarantee',
  source_sha256={p:b.sha(ROOT/p) for p in source})
 b.save(out/'manifest.json',manifest)
 os.environ.update(ROCR_VISIBLE_DEVICES='2',HIP_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1')
 os.environ['LD_LIBRARY_PATH']=':'.join(['/opt/dtk-26.04/hip/lib','/opt/dtk-26.04/lib','/opt/dtk-26.04/.hyhal/hydm/lib','/opt/mpi/lib','/workspace/CompQSim/third-party/hipSZ/install/lib'])
 os.sched_setaffinity(0,set(range(152,160)))
 rows=[];current=None
 try:
  for ci,c in enumerate(cases):
   labels=['cap2','lambda1','dynamic'];labels=labels[ci%3:]+labels[:ci%3]
   for label in labels:
    current=dict(case=c['case'],label=label);print(json.dumps(dict(status='RUN',**current)),flush=True)
    info=runners[label];b.require(b.sha(info['path'])==info['sha256'],'binary hash')
    dest=out/'runs'/c['case']/label;dest.mkdir(parents=True);output=dest/'runner.jsonl'
    cmd=b.command_for(c,info['path'],'square_sum',output);b.save(dest/'command.json',cmd)
    rc,timeout,seconds,stdout,_=b.run_process(cmd,180,dest/'run');b.require(not timeout,'timeout')
    rec=b.read_runner_record(output,stdout)
    b.require(rec['config'].get('research_fidelity_parameter_search','fixed_growth_cap')==('fixed_growth_cap' if label=='cap2' else 'budget_local_bracket'),'search identity')
    b.require(rec['config'].get('research_fidelity_dynamic_lambda','off')==('mismatch_ema_v1' if label=='dynamic' else 'off'),'lambda identity')
    row=b.validate_result(rec,c,'square_sum',rc);row.update(label=label,return_code=rc,process_wall_seconds=seconds)
    if label=='dynamic':b.require(any(t.get('dynamic_p',0)>0 for t in row['all_trials_last_repeat']),'dynamic path not exercised')
    rows.append(row);b.save(dest/'validated.json',row);b.save(out/'summary.json',dict(points=len(rows),formal_samples=3*len(rows),rows=rows))
    print(json.dumps({k:row[k] for k in ['case','label','status','compression_ratio','median_wall_ms','H_min']}),flush=True)
 except BaseException as e:
  b.save(out/'failure.json',dict(active=current,completed_points=len(rows),error=repr(e)));raise
 b.save(out/'completion.json',dict(status='COMPLETE',points=len(rows),formal_samples=3*len(rows),H_failed_points=sum(r['status']!='success' for r in rows),finished_utc=b.utc()))
if __name__=='__main__':main()
