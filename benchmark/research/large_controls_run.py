#!/usr/bin/env python3
"""One 28-bit and three 32-bit workers; a circuit retains one card for all arms."""
from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
import subprocess
import time

import large_controls_common as common
import large_controls_audit as audit


def idle_observation(card, policy):
    usage=float(card.get('HCU use (%)',card.get('GPU use (%)')))
    memory=float(card.get('vram Total Used Memory (MiB)',card.get('VRAM Total Used Memory (MiB)',float('inf'))))
    common.require(0<=usage<=100 and memory>=0, 'invalid device utilization/memory telemetry')
    return dict(utilization_percent=usage,vram_used_mib=memory,
        idle=usage<=policy['max_util_percent'] and memory<=policy['max_vram_used_mib'])


def telemetry(manifest):
    result=subprocess.run([manifest.get('rocm_smi_path','/opt/dtk/bin/rocm-smi'),'--showuse','--showmeminfo','vram','--json'],
                          capture_output=True,text=True,timeout=15)
    common.require(result.returncode==0,'read-only GPU telemetry failed: '+result.stderr[-400:])
    return json.loads(result.stdout)


def acquire_gpu(out,manifest,slot,case,required=None):
    policy=manifest.get('idle_policy',dict(max_util_percent=1,max_vram_used_mib=256,consecutive=3,interval_seconds=5))
    counts={g:0 for g in manifest['gpu_candidates']}
    observations=[]
    path=out/'device-preflight'/f'worker-{slot}.{case}.json'
    while True:
        common.check_stop()
        data=telemetry(manifest)
        for gpu in manifest['gpu_candidates']:
            if required is not None and gpu!=required:continue
            lock=(out/'gpu-locks'/f'gpu-{gpu}.lock').open('a')
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                counts[gpu]=0
                lock.close()
                continue
            observation=dict(checked_utc=common.utc(),physical_gpu=gpu,**idle_observation(data[f'card{gpu}'],policy))
            counts[gpu]=counts[gpu]+1 if observation['idle'] else 0
            observations.append(observation)
            common.save(path,dict(policy=policy,consecutive=counts,observations=observations[-100:]))
            if counts[gpu]>=policy['consecutive']:
                common.save(out/'workers'/f'worker-{slot}-lease.json',dict(state='LEASED',worker=common.process(os.getpid()),
                    case=case,physical_gpu=gpu,acquired_utc=common.utc(),policy=policy))
                return gpu,lock
            lock.close()
        time.sleep(policy['interval_seconds'])


def wait_same_gpu(out,manifest,slot,case,config,gpu):
    policy=manifest.get('idle_policy',dict(max_util_percent=1,max_vram_used_mib=256,consecutive=3,interval_seconds=5))
    observations=[]
    count=0
    while count<policy['consecutive']:
        common.check_stop()
        item=dict(checked_utc=common.utc(),physical_gpu=gpu,**idle_observation(telemetry(manifest)[f'card{gpu}'],policy))
        observations.append(item)
        count=count+1 if item['idle'] else 0
        common.save(out/'device-preflight'/f'worker-{slot}.{case}.{config}.json',
                    dict(policy=policy,consecutive=count,observations=observations[-100:]))
        if count<policy['consecutive']:time.sleep(policy['interval_seconds'])


def command(job,config,runner,dest):
    argv=['/opt/mpi/bin/mpirun','-np','1','--allow-run-as-root','--bind-to','none',runner,
        '--qasm',job['qasm'],'--meta',job['sidecar'],'--mode','blocked','--codec',config['codec'],
        '--error-control',config['error_control'],'--warmup','1','--repeats','3','--verify','ref-h',
        '--h-min','.999','--state-format','binary-fp64','--state-file',job['reference'],
        '--label',job['case']+'.'+config['id'],'--out',str(dest/'runner.jsonl')]
    if config['id']=='original_abs':
        argv+=['--epsilon',repr(job['absolute_bound']),'--hipsz-layout','interleaved']
    else:
        argv+=['--fidelity-target','.999','--fidelity-layout','interleaved','--fidelity-search','baseline']
        if config['id']=='initial_h':
            argv+=['--fidelity-proposal','rms','--fidelity-predictor','baseline']
        else:
            argv+=['--fidelity-proposal','abs','--fidelity-predictor','calibrated',
                   '--fidelity-abs-bound',repr(job['absolute_bound'])]
    return argv


def mark_consumed(out,job):
    proofs={}
    devices=set()
    for ident in job['config_ids']:
        path=out/'records'/f"{job['case']}.{ident}.json"
        if not path.exists():return False
        row=common.read(path)
        common.require(common.measured(row),'unmeasured protocol cannot consume reference')
        proofs[ident]=dict(path=str(path),sha256=common.sha(path),status=row['status'])
        devices.add(row['physical_gpu'])
    common.require(len(devices)==1,'same circuit protocols ran on different cards')
    marker=dict(schema='compqsim.large-controls-consumed/1',case=job['case'],reference=job['reference'],
        reference_sha256=job['reference_sha256'],reference_metadata_sha256=job['reference_metadata_sha256'],records=proofs)
    path=out/'reference-consumed'/f"{job['case']}.json"
    if path.exists():
        previous=common.read(path)
        common.require(all(previous.get(k)==v for k,v in marker.items()),'consumption proof changed')
    else:
        common.save(path,dict(marker,consumed_utc=common.utc()))
    return True


def run(out,slot):
    common.install_signals()
    common.bind_controller(out)
    manifest=common.read(out/'manifest.json')
    common.require(0<=slot<manifest['max_gpu_workers'],'worker outside fixed topology')
    configs={c['id']:c for c in manifest['configs']}
    qubits=manifest['gpu_worker_qubits'][slot]
    original={j['case']:j for j in manifest['jobs'] if j['qubits']==qubits}
    state_path=out/'workers'/f'worker-{slot}.json'
    state=dict(worker=common.process(os.getpid()),slot=slot,state='WAITING_FOR_REFERENCE')
    common.save(state_path,dict(state,updated_utc=common.utc()))
    try:
        while True:
            common.check_stop()
            if all(common.case_finished(out,j) for j in original.values()):break
            status=out/'preparation/status.json'
            if not status.exists():
                time.sleep(2)
                continue
            rows=common.read(status)['cases']
            common.require(not any(r['status']=='FAILED' for r in rows),'reference producer failed; preserve diagnostics')
            ready=[r for r in rows if r['qubits']==qubits and r['status']=='READY' and not common.case_finished(out,r)]
            progressed=False
            for job in ready:
                common.check_stop()
                name=job['case']
                claim=(out/'claims'/f'{name}.lock').open('a')
                try:
                    fcntl.flock(claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    claim.close()
                    continue
                gpu_lock=None
                try:
                    if common.case_finished(out,job):continue
                    common.require(job['qasm_sha256']==original[name]['qasm_sha256'] and
                        job['config_ids']==original[name]['config_ids'],'prepared selection changed')
                    prior=[]
                    for ident in job['config_ids']:
                        target=out/'records'/f'{name}.{ident}.json'
                        if target.exists():
                            existing=common.read(target)
                            common.require(common.measured(existing),'prior infrastructure failure retained')
                            prior.append(existing['physical_gpu'])
                    common.require(len(set(prior))<=1,'prior protocols used different devices')
                    state.update(state='WAITING_FOR_IDLE_GPU',case=name)
                    common.save(state_path,dict(state,updated_utc=common.utc()))
                    gpu,gpu_lock=acquire_gpu(out,manifest,slot,name,prior[0] if prior else None)
                    os.sched_setaffinity(0,set(manifest['gpu_cpus'][str(gpu)]))
                    env=dict(os.environ,ROCR_VISIBLE_DEVICES=str(gpu),HIP_VISIBLE_DEVICES='0',
                        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1',
                        LD_LIBRARY_PATH=manifest['runtime_library_path'])
                    metadata=common.read(job['reference_metadata'])
                    common.require(common.sha(job['reference_metadata'])==job['reference_metadata_sha256'],'reference metadata changed')
                    metadata['path']=job['reference']
                    permutations=list(itertools.permutations(job['config_ids']))
                    order=permutations[list(original).index(name)%len(permutations)]
                    for position,ident in enumerate(order):
                        common.check_stop()
                        target=out/'records'/f'{name}.{ident}.json'
                        if target.exists():continue
                        if position:wait_same_gpu(out,manifest,slot,name,ident,gpu)
                        config=configs[ident]
                        runner=manifest['runners'][config['runner']]
                        common.require(common.sha(runner['path'])==runner['sha256'],'frozen executable changed')
                        dest=out/'runs'/name/ident
                        state.update(state='RUNNING',physical_gpu=gpu,config_id=ident)
                        common.save(state_path,dict(state,updated_utc=common.utc()))
                        info=common.execute(command(job,config,runner['path'],dest),dest,
                            manifest['point_timeout_seconds'][str(job['qubits'])],env)
                        path=dest/'runner.jsonl'
                        record=common.read(path) if path.exists() else None
                        row=audit.validate_record(record,job,config,metadata,info['return_code'])
                        row.update(physical_gpu=gpu,run_directory=str(dest),process_wall_seconds=info['elapsed_seconds'])
                        common.save(target,row)
                        print(json.dumps(dict(event='RESULT',case=name,config_id=ident,gpu=gpu,status=row['status'],
                            H=row.get('H_min'),ms=row.get('wall_median_ms'),ratio=row.get('compression_ratio'))),flush=True)
                        common.require(common.measured(row),'unmeasured point retained: '+str(row.get('failure_reason')))
                    mark_consumed(out,job)
                    progressed=True
                finally:
                    if gpu_lock is not None:
                        gpu_lock.close()
                        common.save(out/'workers'/f'worker-{slot}-lease.json',dict(state='RELEASED',case=name,released_utc=common.utc()))
                    claim.close()
                if progressed:break
            if not progressed:
                state.update(state='WAITING_FOR_REFERENCE')
                common.save(state_path,dict(state,updated_utc=common.utc()))
                time.sleep(3)
        common.save(state_path,dict(state,state='COMPLETE',finished_utc=common.utc()))
        return 0
    except BaseException as exc:
        common.save(state_path,dict(state,state='INTERRUPTED' if isinstance(exc,common.StopRequested) else 'FAILED',
            error=repr(exc),finished_utc=common.utc()))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--worker',type=int,required=True)
    args=parser.parse_args()
    raise SystemExit(run(args.out.resolve(),args.worker))
