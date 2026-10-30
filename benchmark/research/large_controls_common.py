#!/usr/bin/env python3
"""Shared persistence, identities and owned-child lifecycle for large matrices."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from datetime import datetime, timezone

STOP_SIGNAL = None
CONTROLLER = None
IDS = ('original_abs', 'initial_h', 'current')


class StopRequested(Exception):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    with temporary.open('w') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def process(pid):
    try:
        base = Path('/proc') / str(pid)
        text = (base / 'stat').read_text()
        fields = text[text.rfind(')') + 2:].split()
        return dict(pid=pid, state=fields[0], ppid=int(fields[1]), pgid=int(fields[2]),
                    session_id=int(fields[3]), start_ticks=fields[19],
                    argv=[x.decode(errors='replace') for x in (base / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0') if x])
    except (FileNotFoundError, ProcessLookupError):
        return None


def same_process(identity):
    now = process(identity['pid'])
    return now is not None and now['start_ticks'] == identity['start_ticks'] and now['state'] != 'Z'


def stop_requested(signum, _frame):
    global STOP_SIGNAL
    STOP_SIGNAL = signum


def install_signals():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)


def check_stop():
    if STOP_SIGNAL is not None:
        raise StopRequested(f'received signal {STOP_SIGNAL}')
    if CONTROLLER is not None and not same_process(CONTROLLER):
        raise StopRequested('detached matrix controller exited; stop only its owned work')


def bind_controller(out):
    """Internal child supervision, never the SSH/tool process that launched us."""
    global CONTROLLER
    CONTROLLER = read(Path(out)/'session.json')['controller']
    check_stop()


def group_members(pgid):
    members = []
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            item = process(int(entry.name))
            if item and item['pgid'] == pgid and item['state'] != 'Z':
                members.append(item)
    return members


def stop_child(child, group=True):
    """Only a Popen child started by this invocation can reach this function."""
    identity = getattr(child, 'owned_identity', None)
    now = process(child.pid)
    if now is not None and identity is not None:
        require(now['start_ticks'] == identity['start_ticks'], 'refuse reused child PID')
    if not group and child.poll() is not None:
        return
    if group:
        members = group_members(child.pid)
        require(all(p['session_id'] == child.pid and
                    (identity is None or int(p['start_ticks']) >= int(identity['start_ticks'])) for p in members),
                'refuse a process group outside the owned session')
        if not members:
            child.wait()
            return
    try:
        os.killpg(child.pid, signal.SIGTERM) if group else child.terminate()
    except ProcessLookupError:
        child.wait()
        return
    try:
        child.wait(timeout=30)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL) if group else child.kill()
        except ProcessLookupError:
            pass
        child.wait()
    if group:
        # MPI ranks can outlive their launcher. Its isolated process group is
        # still ours; never use a process-name or global-device cleanup.
        end = time.monotonic() + 2
        while time.monotonic() < end:
            if not group_members(child.pid):
                return
            time.sleep(.1)
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def stop_registered_group(identity):
    """Recover a child's own point/exporter session after its worker has died."""
    pid=identity['pid']
    now=process(pid)
    if now is not None and now['start_ticks']!=identity['start_ticks']:
        return dict(pid=pid,state='REUSED_PID_UNTOUCHED')
    members=group_members(pid)
    if not members:return dict(pid=pid,state='ALREADY_EXITED')
    require(identity['pgid']==identity['session_id']==pid and
            all(p['session_id']==pid and int(p['start_ticks'])>=int(identity['start_ticks']) for p in members),
            'registered group is outside its original session')
    os.killpg(pid,signal.SIGTERM)
    deadline=time.monotonic()+10
    while time.monotonic()<deadline and group_members(pid):
        time.sleep(.1)
    if group_members(pid):
        try:os.killpg(pid,signal.SIGKILL)
        except ProcessLookupError:pass
        deadline=time.monotonic()+3
        while time.monotonic()<deadline and group_members(pid):time.sleep(.1)
    require(not group_members(pid),'owned process group remains after cleanup')
    return dict(pid=pid,state='STOPPED_OWNED_GROUP')


def execute(argv, dest, timeout, env=None, check=check_stop):
    """A point or exporter owns a separate process group and persistent logs."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest / 'command.json', dict(argv=argv, timeout_seconds=timeout, started_utc=utc()))
    start = time.monotonic()
    with (dest / 'stdout.log').open('xb') as stdout, (dest / 'stderr.log').open('xb') as stderr:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                 start_new_session=True, close_fds=True, env=env)
        timed_out = interrupted = False
        try:
            # Registration can fail on NFS. The in-memory Popen still owns the
            # session and must be cleaned even before process.json exists.
            child.owned_identity = process(child.pid)
            save(dest / 'process.json', child.owned_identity)
            while child.poll() is None:
                check()
                if time.monotonic() - start >= timeout:
                    timed_out = True
                    stop_child(child)
                    break
                time.sleep(.25)
            code = 124 if timed_out else child.returncode
            if code != 0:
                stop_child(child)
        except BaseException:
            interrupted = True
            stop_child(child)
            save(dest / 'exit.json', dict(return_code=child.returncode, interrupted=True,
                 timed_out=timed_out, elapsed_seconds=time.monotonic()-start, finished_utc=utc()))
            raise
    result = dict(return_code=code, interrupted=interrupted, timed_out=timed_out,
                  elapsed_seconds=time.monotonic()-start, finished_utc=utc())
    save(dest / 'exit.json', result)
    return result


def validate_manifest(manifest, out, check_files=True):
    require(manifest['schema'] == 'compqsim.large-controls/1', 'manifest schema')
    jobs = manifest['jobs']
    require(jobs and len({j['case'] for j in jobs}) == len(jobs), 'empty or duplicate case selection')
    for job in jobs:
        n = job['qubits']
        require(n in (28, 32) and job['family'] in ('QAOA', 'QFT', 'VQE') and
                not job.get('is_alias', False) and 'qasmb_vqe_uccsd' not in job['case'], 'excluded circuit')
        expected = ['current'] if n == 28 else list(IDS)
        require(job['config_ids'] == expected, 'protocol scope differs from selected qubit count')
        require(isinstance(job['absolute_bound'], (float, int)) and
                math.isfinite(job['absolute_bound']) and job['absolute_bound'] > 0, 'invalid ABS bound')
        if check_files:
            for field in ('qasm', 'sidecar'):
                require(sha(job[field]) == job[field + '_sha256'], field + ' changed: ' + job['case'])
    require(manifest['expected_points'] == sum(len(j['config_ids']) for j in jobs) and
            manifest['expected_formal_samples'] == 3 * manifest['expected_points'], 'point counts')
    require(manifest['max_gpu_workers'] == 4 and manifest['gpu_worker_qubits']==[28,32,32,32] and
            manifest['gpu_candidates'] == [0, 1, 2, 3], 'device scope')
    require({c['id'] for c in manifest['configs']} == set(IDS), 'configuration set')
    require(len(manifest['reference_workers']) == 3 and
            [w['preferred_qubits'] for w in manifest['reference_workers']] == [28,32,32], 'reference worker scope')
    affinity = os.sched_getaffinity(0)
    cpu_sets = [set(w['cpus']) for w in manifest['reference_workers']]
    require(all(len(c) == 16 and c <= affinity for c in cpu_sets) and
            len(set.union(*cpu_sets))==sum(map(len,cpu_sets)),
            'reference CPU sets must be disjoint permitted sets of 16')
    require(all(set(manifest['gpu_cpus'][str(g)]) <= affinity and manifest['gpu_cpus'][str(g)]
                for g in manifest['gpu_candidates']), 'GPU CPU affinity')
    require(manifest['max_owned_reference_bytes'] >= 2 * 16 * (1 << 32) and
            manifest['min_free_disk_bytes'] >= 0 and manifest['min_mem_headroom_bytes'] >= 0 and
            manifest['max_inflight_references'] >= 2, 'reference resource budget')
    if check_files:
        for runner in manifest['runners'].values():
            require(sha(runner['path']) == runner['sha256'], 'frozen runner changed')
        exporter = manifest['reference_exporter']
        require(sha(exporter['path']) == exporter['sha256'], 'frozen exporter changed')
        for relative, digest in manifest['tooling_sha256'].items():
            require(sha(Path(out) / relative) == digest, 'frozen tooling changed: ' + relative)


def protocols(job):
    return job['config_ids']


def measured(row):
    return row.get('status') in ('success', 'accuracy_failed') and \
        [s.get('rep') for s in row.get('samples', [])] == [0, 1, 2] and \
        row.get('audit_checks', 0) > 0


def case_finished(out, job):
    return all((Path(out) / 'records' / f"{job['case']}.{ident}.json").exists() for ident in protocols(job))
