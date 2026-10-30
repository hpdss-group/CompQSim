#!/usr/bin/env python3
"""Isolated ordinary-cap 2/3/4 QAOA study; frozen terminal cap, native planner."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import square_sum_native_ab as base

ROOT = base.ROOT
BUILD = ROOT / 'build/dtk-hip-growth-research'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    base.require(not out.exists(), 'use a new output directory; do not overwrite evidence')
    out.mkdir(parents=True)
    case = base.selected_cases()[0]
    baseline = ROOT / 'build/dtk-hip-release/compqsim_circuit_bench'
    baseline_sha = base.sha(baseline)
    old = json.loads((ROOT / 'build/research-square-sum/native-01/summary.json').read_text())
    manifest = dict(created_utc=base.utc(), case=case, physical_gpu=2,
        ordinary_caps=[2, 3, 4], terminal_cap=4, initial_abs=base.ABS_INITIAL,
        planner='native automatic; no overrides', warmup=1, repeats=3,
        baseline_sha256=baseline_sha, guarantee='NONE for square sum',
        git_head=subprocess.check_output(['git','-c',f'safe.directory={ROOT}',
                                         'rev-parse','HEAD'], cwd=ROOT,text=True).strip(),
        sources={p:base.sha(ROOT/p) for p in ['CMakeLists.txt',
            'src/compression/error_control.cpp','src/runtime/window_driver.cpp',
            'benchmark/circuit/circuit_bench.cpp','tests/unit/square_sum_research_tests.cpp',
            'benchmark/research/square_sum_native_ab.py','benchmark/research/growth_cap_native_ab.py']},
        runners={}, status='BUILDING')
    base.save(out/'manifest.json',manifest)
    for variant, caps in [('triangle',[2,3,4]),('square_sum',[4,3,2])]:
        for cap in caps:
            label=f'{variant}.cap{cap}'
            dest=out/'binaries'/label
            dest.mkdir(parents=True)
            print(json.dumps(dict(status='BUILD',label=label)),flush=True)
            commands=[['cmake','-S',str(ROOT),'-B',str(BUILD),
                '-DCOMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM='+('ON' if variant=='square_sum' else 'OFF'),
                f'-DCOMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP={cap}'],
                ['cmake','--build',str(BUILD),'--target','compqsim_circuit_bench',
                 'compqsim_square_sum_research_tests','-j','4'],
                [str(BUILD/'compqsim_square_sum_research_tests')]]
            for name,command in zip(['configure','build','unit-tests'],commands):
                with (dest/f'{name}.log').open('w') as log:
                    subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                   check=True,timeout=300)
            for filename in ['compqsim_circuit_bench','CMakeCache.txt']:
                shutil.copy2(BUILD/filename,dest/filename)
            manifest['runners'][label]=dict(path=str(dest/'compqsim_circuit_bench'),
                sha256=base.sha(dest/'compqsim_circuit_bench'),
                cache_sha256=base.sha(dest/'CMakeCache.txt'),variant=variant,cap=cap)
            base.save(out/'manifest.json',manifest)
    os.environ.update(ROCR_VISIBLE_DEVICES='2',HIP_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1')
    os.environ['LD_LIBRARY_PATH']=':'.join(['/opt/dtk-26.04/hip/lib','/opt/dtk-26.04/lib',
        '/opt/dtk-26.04/.hyhal/hydm/lib','/opt/mpi/lib',
        '/workspace/CompQSim/third-party/hipSZ/install/lib'])
    os.sched_setaffinity(0,set(range(152,160)))
    manifest['status']='RUNNING'
    base.save(out/'manifest.json',manifest)
    rows=[]
    for label in ['triangle.cap2','square_sum.cap2','square_sum.cap3',
                  'triangle.cap3','triangle.cap4','square_sum.cap4']:
        identity=manifest['runners'][label]
        variant,cap=identity['variant'],identity['cap']
        base.require(base.sha(identity['path'])==identity['sha256'],'binary changed')
        dest=out/'runs'/label
        dest.mkdir(parents=True)
        output=dest/'runner.jsonl'
        print(json.dumps(dict(status='RUN',label=label)),flush=True)
        command=base.command_for(case,identity['path'],label,output)
        base.save(dest/'command.json',command)
        rc,timed_out,seconds,stdout,_=base.run_process(command,180,dest/'run')
        base.require(not timed_out,'benchmark timed out')
        record=base.read_runner_record(output,stdout)
        row=base.validate_result(record,case,variant,rc)
        base.require(record['config']['research_fidelity_growth_cap']==cap,'wrong growth cap')
        row.update(cap=cap,label=label,return_code=rc,process_wall_seconds=seconds)
        trace=row['accepted_trace_last_repeat']
        for i,trial in enumerate(trace[1:],1):
            allowed=4 if i==len(trace)-1 else cap
            base.require(trial['factor']<=trace[i-1]['factor']*allowed*(1+1e-12),
                         'observed growth exceeds configured cap')
        if cap==2:
            prior=next(r for r in old['rows'] if r['case']==case['case'] and r['variant']==variant)
            base.require(row['serialized_bytes_mean']==prior['serialized_bytes_mean'],
                         'cap2 packet differs from frozen earlier experiment')
            base.require(abs(row['H_min']-prior['H_min'])<1e-12,'cap2 H regression')
            row['matches_frozen_cap2_result']=True
        base.save(dest/'validated.json',row)
        rows.append(row)
        base.save(out/'summary.json',dict(rows=rows,points=len(rows),formal_samples=3*len(rows),
            timing_scope='native simulate including internal checks; external reference H excluded',
            packet_scope='complete serialized FP32 complex final state',
            guarantee='NONE for square sum; external H checks empirical outcome'))
        print(json.dumps({k:row[k] for k in ['label','status','compression_ratio',
                       'median_wall_ms','H_min']}),flush=True)
    base.require(base.sha(baseline)==baseline_sha,'production binary changed')
    base.save(out/'completion.json',dict(status='COMPLETE',finished_utc=base.utc(),
        points=len(rows),formal_samples=3*len(rows),
        H_failed_points=sum(r['status']!='success' for r in rows),baseline_unchanged=True))


if __name__=='__main__':
    main()
