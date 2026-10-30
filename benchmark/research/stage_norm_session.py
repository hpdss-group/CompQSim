#!/usr/bin/env python3
"""Reserve one idle owned full28 worker, run checks and the prepared experiment.

Only the already-owned scheduler worker is stopped. Its GPU work must have
finished, and all other workers continue. A separate watchdog holds pidfds and
cleans registered experiment child groups before releasing the worker if this
coordinator disappears. No frozen full28 script or device setting is changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time

import stage_norm_native as bench

SELF = Path(__file__).resolve()
WAIT_STATES = ('WAITING_FOR_DEVICE', 'WAITING_FOR_READY_CASE')


def process(pid):
    root = Path('/proc')/str(pid)
    try:
        fields = (root/'stat').read_text().split(') ',1)[1].split()
        if fields[0] == 'Z':
            return None
        return dict(pid=pid, state=fields[0], ppid=int(fields[1]), pgid=int(fields[2]),
            session_id=int(fields[3]), start_ticks=fields[19], exe=os.readlink(root/'exe'),
            argv=[x.decode() for x in (root/'cmdline').read_bytes().split(b'\0') if x])
    except (FileNotFoundError, ProcessLookupError):
        return None


def same_process(expected):
    actual = process(expected['pid'])
    return actual is not None and all(actual[k] == expected[k] for k in ('start_ticks','exe','argv'))


def process_table():
    table = {}
    for path in Path('/proc').iterdir():
        if path.name.isdecimal():
            try:
                info = process(int(path.name))
                if info:
                    table[info['pid']] = info
            except PermissionError:
                continue
    return table


def descendants(pid):
    table = process_table()
    found = set()
    parents = {pid}
    while parents:
        children = {p for p,i in table.items() if i['ppid'] in parents and p not in found}
        found.update(children)
        parents = children
    return [table[p] for p in sorted(found)]


def group_members(identity):
    # The session was newly created for this child. A live member keeps its
    # process-group ID allocated even after the leader exits.
    return [i for i in process_table().values()
            if i['pgid'] == identity['pid'] and i['session_id'] == identity['pid'] and
            int(i['start_ticks']) >= int(identity['start_ticks'])]


def terminate_group(identity, grace=30.):
    for sig, duration in ((signal.SIGTERM,grace),(signal.SIGKILL,5.)):
        if not group_members(identity):
            return
        try:
            os.killpg(identity['pid'],sig)
        except ProcessLookupError:
            return
        limit=time.monotonic()+duration
        while time.monotonic()<limit:
            if not group_members(identity):
                return
            time.sleep(.05)
    bench.require(not group_members(identity),'owned child group did not terminate')


def cleanup_registered(owned_root):
    for path in sorted(owned_root.glob('*/identity.json')):
        identity = bench.read(path)
        # Capture private descendant sessions before notifying the runner. The
        # benchmark runner normally reaps its MPI children on SIGTERM; these
        # exact identities also cover an unresponsive runner.
        nested = {}
        for child in descendants(identity['pid']):
            leader = process(child['pgid'])
            if leader and leader['pgid'] == leader['pid'] and leader['session_id'] == leader['pid']:
                nested[leader['pid']] = leader
        actual=process(identity['pid'])
        if actual is not None:
            bench.require(actual['start_ticks']==identity['start_ticks'] and
                          actual['pgid']==identity['pid'] and actual['session_id']==identity['pid'],
                          'registered child identity changed; refusing signal')
        terminate_group(identity)
        for child in nested.values():
            actual = process(child['pid'])
            if actual is not None:
                bench.require(actual['start_ticks'] == child['start_ticks'], 'owned descendant PID changed')
            terminate_group(child)


class Lease:
    def __init__(self, expected, owner_pid):
        actual=process(expected['pid'])
        bench.require(actual is not None and same_process(expected) and actual['ppid']==owner_pid,
                      'worker is not the exact child of its verified supervisor')
        self.identity=expected
        self.fd=os.pidfd_open(expected['pid'])
        self.stopped=False
        bench.require(same_process(expected),'worker changed while opening pidfd')

    def stop_idle(self):
        bench.require(same_process(self.identity),'worker identity changed before reservation')
        if descendants(self.identity['pid']):
            return False
        signal.pidfd_send_signal(self.fd,signal.SIGSTOP)
        self.stopped=True
        limit=time.monotonic()+2
        while time.monotonic()<limit:
            actual=process(self.identity['pid'])
            if actual and actual['state'] in ('T','t'):
                if descendants(self.identity['pid']):
                    self.release()
                    return False
                return True
            time.sleep(.01)
        self.release()
        return False

    def release(self):
        if self.stopped:
            # pidfd targets the same process even if a numeric PID was reused.
            try:
                signal.pidfd_send_signal(self.fd,signal.SIGCONT)
            except ProcessLookupError:
                pass
            self.stopped=False

    def close(self):
        self.release()
        os.close(self.fd)


def candidate(full28, item, max_age=15.):
    session=bench.read(full28/'session.json')
    supervisor=process(session['runner_pid'])
    runner=str(full28/'tooling/full28_controls_run.py')
    bench.require(supervisor is not None and runner in supervisor['argv'] and
                  '--out' in supervisor['argv'] and
                  supervisor['argv'][supervisor['argv'].index('--out')+1]==str(full28),
                  'full28 supervisor identity missing')
    state=bench.read(full28/'workers'/f"gpu-{item['slot']}.json")
    stamp=datetime.fromisoformat(state['updated_utc'])
    age=(datetime.now(timezone.utc)-stamp).total_seconds()
    if not (0<=age<=max_age and state['state'] in WAIT_STATES):
        return None
    actual=process(item['pid'])
    if actual is None:
        return None
    expected_argv=[sys.executable,'-u',runner,'--out',str(full28),'--worker',str(item['slot'])]
    bench.require(actual['ppid']==supervisor['pid'] and actual['session_id']==supervisor['session_id'] and
                  Path(actual['exe']).resolve()==Path(sys.executable).resolve() and
                  actual['argv']==expected_argv and state['pid']==item['pid'] and
                  state['physical_gpu']==item['physical_gpu'], 'full28 worker identity mismatch')
    if descendants(actual['pid']):
        return None
    return actual,supervisor,state


def acquire(full28, out, check):
    while True:
        check()
        items=bench.read(full28/'worker-processes.json')
        available=set()
        try:
            telemetry=subprocess.run(['/opt/dtk/bin/rocm-smi','--showuse','--json'],capture_output=True,text=True,timeout=10)
            bench.require(telemetry.returncode==0,'device telemetry unavailable')
            usage=json.loads(telemetry.stdout)
            for item in items:
                card=usage[f"card{item['physical_gpu']}"]
                value=float(card.get('HCU use (%)',card.get('GPU use (%)')))
                if 0 <= value <= 5: available.add(item['physical_gpu'])
        except (OSError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired):
            pass
        for item in items:
            if item['physical_gpu'] not in available:
                continue
            selected=candidate(full28,item)
            if selected is None:
                continue
            actual,supervisor,state=selected
            lease=Lease(actual,supervisor['pid'])
            if not lease.stop_idle():
                lease.close()
                continue
            # A state change between the initial read and SIGSTOP means this
            # worker left its known boundary; release rather than guess.
            latest=bench.read(full28/'workers'/f"gpu-{item['slot']}.json")
            if latest['state'] not in WAIT_STATES or latest['pid']!=actual['pid'] or descendants(actual['pid']):
                lease.close()
                continue
            reservation=dict(mode='paused_idle_worker',physical_gpu=item['physical_gpu'],
                full28_run=str(full28),prior_state=latest['state'],worker=actual,
                supervisor=supervisor,reserved_utc=bench.utc(),controller=process(os.getpid()),
                descendants_after_stop=[])
            bench.save(out/'reservation.json',reservation)
            return lease,reservation
        bench.save(out/'session.json',dict(state='WAITING_FOR_OWN_IDLE_WORKER',pid=os.getpid(),updated_utc=bench.utc()))
        time.sleep(2)


def child_exec(spec_path, owner_pid, owner_ticks):
    spec=bench.read(spec_path)
    dest=spec_path.parent
    def owner_live():
        owner=process(owner_pid)
        return owner is not None and owner['start_ticks']==owner_ticks
    if not owner_live():
        return 125
    identity=process(os.getpid())
    bench.require(identity['pgid']==identity['pid'] and identity['session_id']==identity['pid'],
                  'owned command lacks a private process group')
    bench.save(dest/'identity.json',identity)
    while not (dest/'go.json').exists():
        if not owner_live():
            return 125
        time.sleep(.02)
    if not owner_live():
        return 125
    os.execvpe(spec['argv'][0],spec['argv'],os.environ)
    return 125


def watchdog(parent_fd, worker_fd, control):
    poll=select.poll()
    poll.register(parent_fd,select.POLLIN)
    while not (control/'released.json').exists():
        if poll.poll(500):
            failure=None
            try:
                cleanup_registered(control/'owned-children')
            except BaseException as exc:
                failure=repr(exc)
            # Child cleanup completes first. If cleanup cannot prove the GPU is
            # free, preserve the reservation and leave evidence for inspection.
            if failure is None:
                try: signal.pidfd_send_signal(worker_fd,signal.SIGCONT)
                except ProcessLookupError: pass
            bench.save(control/'watchdog-result.json',dict(state='RELEASED_AFTER_PARENT_EXIT' if failure is None else 'CLEANUP_FAILED',
                error=failure,finished_utc=bench.utc()))
            return 0 if failure is None else 1
    return 0


def start_watchdog(lease, control):
    parent_fd=os.pidfd_open(os.getpid())
    argv=[sys.executable,str(SELF),'--watchdog','--parent-fd',str(parent_fd),'--worker-fd',str(lease.fd),'--control',str(control)]
    with (control/'watchdog.log').open('xb') as log:
        child=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
            start_new_session=True,pass_fds=(parent_fd,lease.fd))
    os.close(parent_fd)
    bench.save(control/'watchdog-process.json',process(child.pid))
    return child


def launch_owned(argv, dest, control, env, timeout, check):
    dest.mkdir(parents=True,exist_ok=False)
    bench.save(dest/'command.json',dict(argv=argv,started_utc=bench.utc(),timeout_seconds=timeout))
    owner=process(os.getpid())
    wrapper=[sys.executable,str(SELF),'--child-exec',str(dest/'command.json'),
             '--owner-pid',str(owner['pid']),'--owner-ticks',owner['start_ticks']]
    start=time.monotonic()
    with (dest/'stdout.log').open('xb') as stdout,(dest/'stderr.log').open('xb') as stderr:
        proc=subprocess.Popen(wrapper,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                              start_new_session=True,env=env)
        error=None
        try:
            while not (dest/'identity.json').exists():
                check()
                bench.require(proc.poll() is None,'owned command exited before registering')
                bench.require(time.monotonic()-start<10,'owned command registration timed out')
                time.sleep(.02)
            ident=bench.read(dest/'identity.json')
            bench.require(ident['pid']==proc.pid,'owned command identity mismatch')
            bench.save(dest/'go.json',dict(released_utc=bench.utc()))
            while proc.poll() is None:
                check()
                if time.monotonic()-start>=timeout:
                    raise TimeoutError('owned command timed out')
                time.sleep(.5)
        except BaseException as exc:
            error=repr(exc)
            if (dest/'identity.json').exists():
                terminate_group(bench.read(dest/'identity.json'))
            else:
                proc.terminate()
            proc.wait(timeout=15)
            raise
        finally:
            bench.save(dest/'exit.json',dict(return_code=proc.returncode,error=error,
                elapsed_seconds=time.monotonic()-start,finished_utc=bench.utc()))
    return proc.returncode


def session(args):
    out=args.out.resolve()
    full28=args.full28.resolve()
    manifest=bench.read(out/'manifest.json')
    control=out/'reservation-session'
    control.mkdir(exist_ok=False)
    # Serialize this experiment's reservation attempts. This does not pretend
    # to be a lock understood by the frozen full28 scheduler.
    lock=(full28/'stage-norm-reservation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stopped=False
    lease=guard=reservation=None
    def handle(_signum,_frame):
        nonlocal stopped
        stopped=True
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):signal.signal(sig,handle)
    def check():
        if stopped:
            raise InterruptedError('stage norm session interrupted')
        if reservation is not None:
            bench.check_reservation(reservation)
        if guard is not None:
            bench.require(guard.poll() is None,'reservation watchdog exited unexpectedly')
    error=None
    try:
        lease,reservation=acquire(full28,control,check)
        guard=start_watchdog(lease,control)
        gpu=reservation['physical_gpu']
        os.sched_setaffinity(0,set(range(128+8*gpu,136+8*gpu)))
        env=dict(os.environ,ROCR_VISIBLE_DEVICES=str(gpu),HIP_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1',LD_LIBRARY_PATH=manifest['runtime_library_path'])
        bench.save(control/'session.json',dict(state='RESERVED',controller=process(os.getpid()),
            physical_gpu=gpu,reservation=str(control/'reservation.json'),started_utc=bench.utc()))
        commands=bench.read(args.preflight_command_json)
        bench.require(isinstance(commands,list) and all(isinstance(c,dict) and isinstance(c.get('argv'),list) and
                      c['argv'] and 0<c.get('timeout_seconds',c.get('timeout',600))<=1800 for c in commands),'invalid preflight commands')
        for index, command in enumerate(commands):
            check()
            bench.idle_twice(control/f'preflight-{index}-device.json',gpu,check)
            rc=launch_owned(command['argv'],control/'owned-children'/f'{index:03d}-preflight',control,env,
                            command.get('timeout_seconds',command.get('timeout',600)),check)
            bench.require(rc==0,'required HIP regression failed; experiment not launched')
        argv=[sys.executable,'-u',str(SELF.with_name('stage_norm_native.py')),'--run','--out',str(out),
              '--reservation',str(control/'reservation.json'),'--timeout',str(args.point_timeout)]
        rc=launch_owned(argv,control/'owned-children'/'999-experiment',control,env,args.timeout,check)
        bench.require(rc==0,'stage norm benchmark runner failed')
    except BaseException as exc:
        error=repr(exc)
        raise
    finally:
        cleanup_error=None
        try:
            cleanup_registered(control/'owned-children')
        except BaseException as exc:
            cleanup_error=repr(exc)
        if lease is not None and cleanup_error is None:
            lease.release()
            bench.save(control/'released.json',dict(state='RELEASED',worker=lease.identity,released_utc=bench.utc()))
            if guard is not None:
                guard.wait(timeout=5)
            lease.close()
        bench.save(control/'completion.json',dict(state='COMPLETE' if error is None and cleanup_error is None else 'INTERRUPTED_OR_FAILED',
            error=error,cleanup_error=cleanup_error,worker_released=lease is not None and cleanup_error is None,
            finished_utc=bench.utc()))
        if cleanup_error is not None:
            raise RuntimeError('owned cleanup could not complete: '+cleanup_error)
    return 0


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--full28',type=Path,default=bench.FULL28)
    ap.add_argument('--preflight-command-json',type=Path)
    ap.add_argument('--timeout',type=float,default=14400)
    ap.add_argument('--point-timeout',type=float,default=1800)
    ap.add_argument('--child-exec',type=Path)
    ap.add_argument('--owner-pid',type=int)
    ap.add_argument('--owner-ticks')
    ap.add_argument('--watchdog',action='store_true')
    ap.add_argument('--parent-fd',type=int)
    ap.add_argument('--worker-fd',type=int)
    ap.add_argument('--control',type=Path)
    args=ap.parse_args()
    if args.child_exec:
        return child_exec(args.child_exec,args.owner_pid,args.owner_ticks)
    if args.watchdog:
        return watchdog(args.parent_fd,args.worker_fd,args.control)
    bench.require(args.out is not None and args.preflight_command_json is not None,'out and preflight commands required')
    bench.require(0<args.timeout<=86400 and 0<args.point_timeout<=7200,'timeout outside allowed range')
    return session(args)


if __name__=='__main__':raise SystemExit(main())
