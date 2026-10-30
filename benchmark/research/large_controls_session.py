#!/usr/bin/env python3
"""Detach a persistent supervisor from SSH; never bind it to the launching PID."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import large_controls_common as common
import large_controls_audit as audit


def detach(argv, log, env=None):
    """No terminal descriptors or parent-death watchdog cross this boundary."""
    with Path(log).open('ab', buffering=0) as stream:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True, env=env)
    child.owned_identity = common.process(child.pid)
    return child


def launch(out):
    common.validate_manifest(common.read(out/'manifest.json'), out)
    prior = out/'session.json'
    if prior.exists():
        old = common.read(prior)
        common.require(not common.same_process(old['controller']), 'this matrix controller is already running')
        raise ValueError('prior session evidence exists; do not silently rerun interrupted work')
    logs = out/'logs'
    logs.mkdir(exist_ok=True)
    child = detach([sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--run', '--out', str(out)], logs/'controller.log')
    common.save(out/'launch.json', dict(controller=child.owned_identity, launched_utc=common.utc(),
        execution='detached setsid process; no terminal stdin/stdout/stderr and no launching-parent watchdog',
        log=str(logs/'controller.log')))
    end = time.monotonic()+10
    while not prior.exists() and time.monotonic() < end:
        common.require(child.poll() is None, 'detached controller exited; inspect controller.log')
        time.sleep(.1)
    common.require(prior.exists(), 'controller startup record not published; inspect saved process identity')
    print(common.read(prior), flush=True)


def run(out):
    common.install_signals()
    manifest = common.read(out/'manifest.json')
    common.validate_manifest(manifest, out)
    for name in ('records','logs','workers','claims','gpu-locks','reference-consumed','runs','device-preflight'):
        (out/name).mkdir(exist_ok=True)
    with (out/'session.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        common.require(not (out/'session.json').exists(), 'session evidence already exists')
        controller = common.process(os.getpid())
        session = dict(schema='compqsim.large-controls-session/1', state='STARTING', controller=controller,
            manifest_sha256=common.sha(out/'manifest.json'), started_utc=common.utc(),
            execution='independent persistent session; SIGHUP ignored; no external parent dependency')
        common.save(out/'session.json', session)
        children = {}
        error = None
        finished = False
        try:
            entries = [('references','large_controls_references.py',[])] + [
                (f'worker-{slot}','large_controls_run.py',['--worker',str(slot)]) for slot in range(manifest['max_gpu_workers'])]
            for label, script, extra in entries:
                child = detach([sys.executable,'-u','-B',str(Path(__file__).with_name(script)),
                                '--out',str(out),*extra],out/'logs'/f'{label}.log')
                children[label] = child
                common.save(out/'processes.json', {name:p.owned_identity for name,p in children.items()})
            session.update(state='RUNNING', children={name:p.owned_identity for name,p in children.items()})
            common.save(out/'session.json',session)
            while True:
                common.check_stop()
                codes = {name:child.poll() for name,child in children.items()}
                failed = {name:code for name,code in codes.items() if code not in (None,0)}
                common.require(not failed, 'owned child failed: '+repr(failed))
                rows = [common.read(p) for p in sorted((out/'records').glob('*.json'))]
                summary = audit.summarize(rows,manifest['jobs'])
                common.save(out/'summary.json',summary)
                common.save(out/'progress.json',dict(state='RUNNING',controller=controller,
                    updated_utc=common.utc(),recorded_points=summary['recorded_points'],
                    measured_points=summary['measured_points'],formal_samples=summary['formal_samples'],
                    expected_points=manifest['expected_points'],child_return_codes=codes,
                    quality_pass_samples=summary['quality_pass_samples'],quality_failed_samples=summary['quality_failed_samples']))
                if all(codes[f'worker-{slot}']==0 for slot in range(manifest['max_gpu_workers'])):
                    common.require(summary['complete'] and summary['measured_points']==manifest['expected_points'],
                                   'workers ended with missing/unmeasured points')
                    if not (out/'consumer-completion.json').exists():
                        common.save(out/'consumer-completion.json',dict(state='COMPLETE',finished_utc=common.utc()))
                    if codes['references'] == 0:
                        finished = True
                        break
                time.sleep(3)
        except BaseException as exc:
            error = repr(exc)
            common.save(out/'consumer-completion.json',dict(state='INTERRUPTED' if isinstance(exc,common.StopRequested) else 'FAILED',
                        error=error,finished_utc=common.utc()))
        finally:
            for child in children.values():
                if child.poll() is None:
                    common.stop_child(child)
            # A killed worker cannot clean a benchmark/exporter that started
            # its own session. Recover only identities durably registered by
            # this matrix, before reporting final resource release.
            cleanup=[]
            for pattern in ('runs/*/*/process.json','preparation/logs/*/*/process.json'):
                for path in sorted(out.glob(pattern)):
                    cleanup.append(dict(identity_file=str(path),**common.stop_registered_group(common.read(path))))
            common.save(out/'owned-group-cleanup.json',dict(checked_utc=common.utc(),groups=cleanup))
            rows = [common.read(p) for p in sorted((out/'records').glob('*.json'))]
            summary = audit.summarize(rows,manifest['jobs'])
            common.save(out/'summary.json',summary)
            state = 'COMPLETE' if finished else 'INTERRUPTED' if common.STOP_SIGNAL else 'FAILED'
            session.update(state=state,error=error,finished_utc=common.utc(),
                           child_return_codes={name:p.poll() for name,p in children.items()})
            common.save(out/'session.json',session)
            common.save(out/'completion.json',session)
            common.save(out/'progress.json',dict(state=state,error=error,updated_utc=common.utc(),
                recorded_points=summary['recorded_points'],measured_points=summary['measured_points'],
                formal_samples=summary['formal_samples'],quality_pass_samples=summary['quality_pass_samples'],
                quality_failed_samples=summary['quality_failed_samples'],expected_points=manifest['expected_points']))
        return 0 if finished else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--launch',action='store_true')
    mode.add_argument('--run',action='store_true')
    args=parser.parse_args()
    out=args.out.resolve()
    if args.launch:
        launch(out)
        return 0
    return run(out)


if __name__=='__main__':
    raise SystemExit(main())
