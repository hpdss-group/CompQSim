#!/usr/bin/env python3
"""Add one pre-existing four-stage QAOA; two-stage dense case remains diagnostic."""
import json
import os
from pathlib import Path
import square_sum_native_ab as b

ROOT=b.ROOT

def main():
    out=ROOT/'build/research-growth-cap/supplement-01';b.require(not out.exists(),'retain prior attempts');out.mkdir()
    src=Path('/workspace/CompQSim-fidelity-abs/build/quick-fidelity-abs/selection.json')
    d=json.loads(src.read_text());name='qaoa_regular3_n24_p2_s11'
    j=next(x for x in d['jobs'] if x['case']==name);r=next(x for x in d['references'] if x['case']==name)
    b.require(b.sha(j['absolute_qasm'])==j['qasm_sha256'],'qasm')
    b.require(b.sha(r['path'])==r['sha256'] and Path(r['path']).stat().st_size==16*(1<<24),'reference')
    b.require(r['metadata']['plan']['stages']>=3,'terminal cap eligibility')
    case=dict(case=name,family='QAOA',qubits=24,qasm=j['absolute_qasm'],qasm_sha256=j['qasm_sha256'],
        reference=r['path'],reference_sha256=r['sha256'],sidecar=r['sidecar'],plan=r['metadata']['plan'])
    m=json.loads((ROOT/'build/research-growth-cap/native-01/manifest.json').read_text());runners=m['runners']
    b.save(out/'manifest.json',dict(case=case,runners=runners,source_sha256=b.sha(__file__),physical_gpu=2,
        reason='two-stage dense QAOA has no eligible terminal x4; supplement the primary >=3-stage panel',
        initial_abs=b.ABS_INITIAL,terminal_cap=4,expected_points=6,formal_samples=18))
    os.environ.update(ROCR_VISIBLE_DEVICES='2',HIP_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1')
    os.environ['LD_LIBRARY_PATH']=':'.join(['/opt/dtk-26.04/hip/lib','/opt/dtk-26.04/lib','/opt/dtk-26.04/.hyhal/hydm/lib','/opt/mpi/lib','/workspace/CompQSim/third-party/hipSZ/install/lib'])
    os.sched_setaffinity(0,set(range(152,160)))
    rows=[]
    for label in ['square_sum.cap3','triangle.cap3','triangle.cap2','square_sum.cap2','square_sum.cap4','triangle.cap4']:
        i=runners[label];b.require(b.sha(i['path'])==i['sha256'],'binary')
        dest=out/'runs'/label;dest.mkdir(parents=True);output=dest/'runner.jsonl'
        cmd=b.command_for(case,i['path'],label,output);b.save(dest/'command.json',cmd)
        print(json.dumps(dict(status='RUN',label=label)),flush=True)
        rc,timeout,seconds,stdout,_=b.run_process(cmd,180,dest/'run');b.require(not timeout,'timeout')
        record=b.read_runner_record(output,stdout);row=b.validate_result(record,case,i['variant'],rc)
        b.require(record['config']['research_fidelity_growth_cap']==i['cap'],'cap')
        row.update(cap=i['cap'],label=label,return_code=rc,process_wall_seconds=seconds)
        b.save(dest/'validated.json',row);rows.append(row);b.save(out/'summary.json',dict(points=len(rows),formal_samples=3*len(rows),rows=rows))
        print(json.dumps({k:row[k] for k in ['label','status','compression_ratio','median_wall_ms','H_min']}),flush=True)
    b.save(out/'completion.json',dict(status='COMPLETE',points=6,formal_samples=18,H_failed_points=sum(r['status']!='success' for r in rows)))

if __name__=='__main__':main()
