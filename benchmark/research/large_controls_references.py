#!/usr/bin/env python3
"""Bounded streaming FP64 reference producer; only consumed owned files are removed."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import shutil
import threading
import time

import large_controls_common as common


def memory_available():
    fields = dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
    available = int(fields['MemAvailable'].split()[0])*1024
    limit = Path('/sys/fs/cgroup/memory.max')
    used = Path('/sys/fs/cgroup/memory.current')
    if limit.exists() and used.exists() and limit.read_text().strip() != 'max':
        available = min(available,max(0,int(limit.read_text())-int(used.read_text())))
    return available


def expected_bytes(job):
    return 16*(1 << job['qubits'])


def capacity(rows, job, manifest, disk_free, mem_free):
    live = [r for r in rows if r['status']=='RUNNING' or
            (r['status']=='READY' and r.get('owned_reference',False))]
    needed = expected_bytes(job)
    reserved = sum(expected_bytes(r) for r in live)
    outstanding = 0
    running_memory = 0
    for row in live:
        if row['status']=='RUNNING':
            running_memory += expected_bytes(row)
            actual = max((Path(p).stat().st_size for p in (row['reference'],row['reference']+'.partial') if Path(p).exists()),default=0)
            outstanding += max(0,expected_bytes(row)-actual)
    # Existing allocations may already appear in MemAvailable; retaining the
    # full running reservation is deliberately conservative during startup.
    return len(live)<manifest['max_inflight_references'] and \
        reserved+needed<=manifest['max_owned_reference_bytes'] and \
        disk_free>=manifest['min_free_disk_bytes']+outstanding+needed and \
        mem_free>=manifest['min_mem_headroom_bytes']+running_memory+needed


def validate_plan(plan, job):
    common.require(plan['num_qubits']==job['qubits'] and plan['num_ops']==job['gates'], 'reference native plan mismatch')
    common.require(type(plan['stages']) is int and plan['stages']>=0 and
        0<plan['block_qubits']<=plan['group_qubits']<=job['qubits'], 'invalid native stage/block plan')
    common.require(plan.get('global_phase',0)==job.get('global_phase',0), 'reference phase mismatch')
    if 'plan' in job:
        for field in ('num_qubits','num_ops','block_qubits','group_qubits','stages'):
            common.require(plan[field]==job['plan'][field], 'frozen native plan changed: '+field)


def validate_existing(job, manifest):
    cache=job['existing_reference']
    path,meta=Path(cache['path']),Path(cache['metadata_path'])
    saved=common.read(meta)
    identity=saved['identity']
    accepted=set(manifest['accepted_reference_exporter_sha256'])
    common.require(identity['qasm_sha256']==job['qasm_sha256'] and identity['exporter_sha256'] in accepted and
        identity['format']=='binary-fp64-le-interleaved' and identity['amplitudes']==1<<job['qubits'], 'cache identity')
    common.require(path.stat().st_size==expected_bytes(job) and common.sha(path)==saved['sha256'], 'cache extent/hash')
    norm=saved['stats']['reference_norm_squared']
    common.require(math.isfinite(norm) and abs(norm-1)<=1e-9, 'cache norm')
    validate_plan(saved['plan'],job)
    return dict(reference=str(path),reference_sha256=saved['sha256'],reference_metadata=str(meta),
        reference_metadata_sha256=common.sha(meta),plan=saved['plan'],owned_reference=False,
        status='READY',reference_verified_utc=common.utc())


def consumed_marker(out, job):
    path=Path(out)/'reference-consumed'/f"{job['case']}.json"
    if not path.exists():return None
    marker=common.read(path)
    common.require(marker['schema']=='compqsim.large-controls-consumed/1' and
        marker['case']==job['case'] and marker['reference']==job['reference'] and
        marker['reference_sha256']==job['reference_sha256'] and
        marker['reference_metadata_sha256']==job['reference_metadata_sha256'], 'consumption identity mismatch')
    common.require(set(marker['records'])==set(job['config_ids']), 'all requested protocols required for release')
    common.require(common.sha(job['reference_metadata'])==job['reference_metadata_sha256'], 'reference metadata changed before release')
    for ident,proof in marker['records'].items():
        expected=Path(out)/'records'/f"{job['case']}.{ident}.json"
        common.require(Path(proof['path']).resolve()==expected.resolve() and common.sha(expected)==proof['sha256'], 'consumption record hash/path')
        row=common.read(expected)
        common.require(row['case']==job['case'] and row['config_id']==ident and
            row['qasm_sha256']==job['qasm_sha256'] and common.measured(row) and row['status']==proof['status'], 'unmeasured comparison cannot release reference')
    return path


def release_consumed(out, rows):
    changed=False
    prep=Path(out)/'preparation'
    for row in rows:
        if row['status']!='READY' or not row.get('owned_reference',False):continue
        marker=consumed_marker(out,row)
        if marker is None:continue
        path=Path(row['reference'])
        expected=prep/'references'/f"{row['case']}.f64"
        common.require(path==expected and not path.is_symlink() and
            row.get('created_by_preparation')==str(prep) and path.stat().st_size==expected_bytes(row), 'refuse deletion outside owned reference extent')
        path.unlink()
        row.update(status='RELEASED_COMPARISON_COMPLETE',released_utc=common.utc(),
            consumed_marker=str(marker),consumed_marker_sha256=common.sha(marker))
        changed=True
    return changed


def run(out):
    common.install_signals()
    common.bind_controller(out)
    manifest=common.read(out/'manifest.json')
    prep=out/'preparation'
    prep.mkdir(exist_ok=False)
    (prep/'references').mkdir()
    (prep/'logs').mkdir()
    lock=threading.Lock()
    stop=threading.Event()
    rows=[dict(j,status='NOT_RUN',owned_reference=not bool(j.get('existing_reference')),
        reference=str(prep/'references'/f"{j['case']}.f64"),created_by_preparation=str(prep)) for j in manifest['jobs']]

    def check():
        common.check_stop()
        if stop.is_set():raise common.StopRequested('reference peer failed')
        consumer=out/'consumer-completion.json'
        if consumer.exists() and common.read(consumer)['state']!='COMPLETE':
            raise common.StopRequested('consumer stopped; preserve unconsumed references')

    def publish():
        common.save(prep/'status.json',dict(schema='compqsim.large-controls-references/1',pid=os.getpid(),
            updated_utc=common.utc(),cases=rows,
            counts={s:sum(r['status']==s for r in rows) for s in ('NOT_RUN','RUNNING','READY','FAILED','RELEASED_COMPARISON_COMPLETE')},
            max_owned_reference_bytes=manifest['max_owned_reference_bytes'],
            min_free_disk_bytes=manifest['min_free_disk_bytes'],min_mem_headroom_bytes=manifest['min_mem_headroom_bytes']))

    publish()
    for row in rows:
        check()
        if row.get('existing_reference'):
            row.update(validate_existing(row,manifest))
            publish()

    def worker(slot):
        settings=manifest['reference_workers'][slot]
        cpus=','.join(map(str,settings['cpus']))
        exporter=manifest['reference_exporter']
        env=dict(os.environ,OMP_NUM_THREADS=str(len(settings['cpus'])),OMP_THREAD_LIMIT=str(len(settings['cpus'])),
            OMP_DYNAMIC='FALSE',OMP_PROC_BIND='TRUE',OMP_PLACES='cores',OPENBLAS_NUM_THREADS='1')
        while True:
            check()
            with lock:
                release_consumed(out,rows)
                pending=[r for r in rows if r['status']=='NOT_RUN']
                if not pending:
                    publish()
                    return
                pending.sort(key=lambda r:r['qubits']!=settings['preferred_qubits'])
                row=next((r for r in pending if capacity(rows,r,manifest,shutil.disk_usage(prep).free,memory_available())),None)
                if row is not None:
                    common.require(not Path(row['reference']).exists() and not Path(row['reference']+'.partial').exists(), 'unverified reference output retained')
                    row.update(status='RUNNING',worker=slot,started_utc=common.utc(),phase='plan',
                        reserved_reference_bytes=expected_bytes(row),cpu_list=settings['cpus'])
                publish()
            if row is None:
                stop.wait(3)
                continue
            try:
                common.require(common.sha(exporter['path'])==exporter['sha256'] and
                    common.sha(row['qasm'])==row['qasm_sha256'], 'exporter/source changed')
                base=['taskset','-c',cpus,exporter['path'],'--qasm',row['qasm'],
                      '--max-state-bytes',str(exporter['max_state_bytes'])]
                logdir=prep/'logs'/row['case']
                plan_info=common.execute(base+['--plan-only'],logdir/'plan',300,env,check)
                common.require(plan_info['return_code']==0, 'reference plan command failed')
                plan=common.read(logdir/'plan/stdout.log')
                validate_plan(plan,row)
                with lock:
                    row.update(phase='generate',plan=plan)
                    publish()
                info=common.execute(base+['--out',row['reference']],logdir/'generate',manifest['reference_timeout_seconds'],env,check)
                common.require(info['return_code']==0, 'reference exporter failed')
                stats=common.read(logdir/'generate/stdout.log')
                validate_plan(stats,row)
                binary=Path(row['reference'])
                common.require(stats['reference_bytes']==expected_bytes(row) and binary.stat().st_size==expected_bytes(row), 'reference extent')
                common.require(math.isfinite(stats['reference_norm_squared']) and abs(stats['reference_norm_squared']-1)<=1e-9, 'reference norm')
                digest=common.sha(binary)
                metadata=binary.with_suffix('.json')
                common.save(metadata,dict(identity=dict(qasm_sha256=row['qasm_sha256'],exporter_sha256=exporter['sha256'],
                    format='binary-fp64-le-interleaved',amplitudes=1<<row['qubits']),sha256=digest,plan=plan,stats=stats,
                    owned_reference=True,created_by_preparation=str(prep),finished_utc=common.utc()))
                with lock:
                    row.update(status='READY',reference_sha256=digest,reference_metadata=str(metadata),
                        reference_metadata_sha256=common.sha(metadata),reference_verified_utc=common.utc())
                    publish()
            except BaseException as error:
                stop.set()
                with lock:
                    row.update(status='FAILED',error=repr(error),finished_utc=common.utc())
                    publish()
                raise

    error=None
    try:
        with ThreadPoolExecutor(max_workers=len(manifest['reference_workers'])) as pool:
            futures=[pool.submit(worker,slot) for slot in range(len(manifest['reference_workers']))]
            for future in futures:future.result()
        while True:
            check()
            with lock:
                release_consumed(out,rows)
                publish()
                remaining=any(r['status']=='READY' and r.get('owned_reference') for r in rows)
            if not remaining:break
            stop.wait(3)
    except BaseException as exc:
        error=repr(exc)
    common.save(prep/'completion.json',dict(state='COMPLETE' if error is None else 'FAILED',error=error,finished_utc=common.utc()))
    return 0 if error is None else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    raise SystemExit(run(args.out.resolve()))
