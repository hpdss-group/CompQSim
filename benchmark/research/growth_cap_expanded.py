#!/usr/bin/env python3
"""Frozen six-binary native 24q cap study; preserve planner and full-state H."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import square_sum_native_ab as b
from corpus_bench import ensure_reference

ROOT=b.ROOT
OLD=ROOT/'build/research-growth-cap/native-01'
SELECTION=Path('/workspace/CompQSim-fidelity-abs/build/fidelity-abs-expanded-20261028/selection.json')
CORPUS=Path('/workspace/Quantum_Circuits_DCU_20261028/dataset/circuits')
EXPORTER=Path('/workspace/CompQSim/build/benchmark-tools/large-reference/compqsim_reference_export_large')
QFT=['qft_exact_forward_product_seed11_n24','qft_exact_inverse_ghz_n24']


def prepare(out):
    selection=json.loads(SELECTION.read_text())
    jobs={j['case']:j for j in selection['jobs']}
    cases=[]
    for r in selection['references']:
        j=jobs[r['case']]; plan=r['metadata']['plan']
        b.require(j['qubits']==24 and j['family']!='BV' and plan['stages']>1,'scope')
        b.require(b.sha(j['absolute_qasm'])==j['qasm_sha256'],'qasm hash')
        b.require(Path(r['path']).stat().st_size==16*(1<<24) and b.sha(r['path'])==r['sha256'],'reference hash')
        b.require(r['metadata']['identity']['qasm_sha256']==j['qasm_sha256'],'reference identity')
        cases.append(dict(case=j['case'],family=j['family'],qubits=24,qasm=j['absolute_qasm'],
            qasm_sha256=j['qasm_sha256'],reference=r['path'],reference_sha256=r['sha256'],
            sidecar=r['sidecar'],sidecar_sha256=b.sha(r['sidecar']),plan=plan))
    for name in QFT:
        qasm=CORPUS/name/'circuit.qasm'
        command=[str(EXPORTER),'--qasm',str(qasm),'--plan-only']
        log=out/'preflight'/name; log.parent.mkdir(exist_ok=True)
        rc,timeout,_,stdout,_=b.run_process(command,120,log)
        b.require(rc==0 and not timeout,'QFT preflight')
        plan=json.loads(stdout)
        b.require(plan['num_qubits']==24 and plan['stages']>1,'QFT native multistage')
        j=dict(case=name,family='QFT',qubits=24,gates=plan['num_ops'],
               global_phase=plan['global_phase'],absolute_qasm=str(qasm),qasm_sha256=b.sha(qasm))
        args=SimpleNamespace(results=str(out),reference_dir=None,reference_exporter=str(EXPORTER),reference_timeout=300)
        path,meta=ensure_reference(j,args)
        sidecar=out/'metadata'/f'{name}.meta';sidecar.parent.mkdir(exist_ok=True)
        sidecar.write_text(f"qasm_sha256: {j['qasm_sha256']}\nfamily: QFT\ncase: {name}\n")
        cases.append(dict(case=name,family='QFT',qubits=24,qasm=str(qasm),qasm_sha256=j['qasm_sha256'],
            reference=str(path),reference_sha256=meta['sha256'],sidecar=str(sidecar),
            sidecar_sha256=b.sha(sidecar),plan=meta['plan']))
    return cases


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    out=a.out.resolve();b.require(not out.exists(),'fresh evidence directory required');out.mkdir(parents=True)
    os.environ.update(ROCR_VISIBLE_DEVICES='2',HIP_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1')
    os.environ['LD_LIBRARY_PATH']=':'.join(['/opt/dtk-26.04/hip/lib','/opt/dtk-26.04/lib','/opt/dtk-26.04/.hyhal/hydm/lib','/opt/mpi/lib','/workspace/CompQSim/third-party/hipSZ/install/lib'])
    os.sched_setaffinity(0,set(range(152,160)))
    manifest=json.loads((OLD/'manifest.json').read_text());runners=manifest['runners']
    for i in runners.values():b.require(b.sha(i['path'])==i['sha256'],'frozen binary changed')
    print('PREPARING 12 native cases',flush=True)
    cases=prepare(out)
    b.save(out/'manifest.json',dict(status='PLANNED',cases=cases,runners=runners,
        source_sha256=b.sha(__file__),base_validator_sha256=b.sha(Path(b.__file__)),
        frozen_binary_manifest_sha256=b.sha(OLD/'manifest.json'),physical_gpu=2,cpu_affinity=list(range(152,160)),
        initial_abs=b.ABS_INITIAL,terminal_cap=4,ordinary_caps=[2,3,4],expected_points=72,expected_formal_samples=216,
        planner='native automatic, no overrides',timing='native simulate, external H excluded',
        guarantee='square sum is empirical, no probabilistic certificate'))
    rows=[];current=None
    try:
        for ci,case in enumerate(cases):
            labels=['triangle.cap2','square_sum.cap2','triangle.cap3','square_sum.cap3','triangle.cap4','square_sum.cap4']
            shift=ci%6;labels=labels[shift:]+labels[:shift]
            if ci%2:labels.reverse()
            for label in labels:
                current=dict(case=case['case'],label=label);i=runners[label]
                dest=out/'runs'/case['case']/label;dest.mkdir(parents=True);output=dest/'runner.jsonl'
                cmd=b.command_for(case,i['path'],label,output);b.save(dest/'command.json',cmd)
                print(json.dumps(dict(status='RUN',**current)),flush=True)
                rc,timeout,seconds,stdout,_=b.run_process(cmd,180,dest/'run')
                b.require(not timeout,'native run timeout')
                record=b.read_runner_record(output,stdout)
                row=b.validate_result(record,case,i['variant'],rc)
                b.require(record['config']['research_fidelity_growth_cap']==i['cap'],'cap label')
                row.update(cap=i['cap'],label=label,return_code=rc,process_wall_seconds=seconds)
                b.save(dest/'validated.json',row);rows.append(row)
                b.save(out/'summary.json',dict(points=len(rows),formal_samples=3*len(rows),rows=rows))
                print(json.dumps({k:row[k] for k in ['case','label','status','compression_ratio','median_wall_ms','H_min']}),flush=True)
    except BaseException as e:
        b.save(out/'failure.json',dict(active=current,completed_points=len(rows),error=repr(e)));raise
    b.require(len(rows)==72,'incomplete matrix')
    for i in runners.values():b.require(b.sha(i['path'])==i['sha256'],'frozen binary changed during run')
    b.save(out/'completion.json',dict(status='COMPLETE',points=72,formal_samples=216,
        H_failed_points=sum(r['status']!='success' for r in rows),finished_utc=b.utc()))


if __name__=='__main__':main()
