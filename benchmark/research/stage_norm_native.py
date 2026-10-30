#!/usr/bin/env python3
"""Frozen same-card comparison of current, rescue, and always norm policies.

Preparation is CPU-only. Execution requires a separately established reservation
of one full28 worker, plus two valid idle-device observations before each point.
The runner never pauses another process; optional release resumes only the exact
worker identified by the supplied reservation. All failures retain their logs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import stage_norm_audit as audit

ROOT = Path(__file__).resolve().parents[2]
PRIOR = Path('/workspace/CompQSim-fidelity-adaptive')
FULL28 = PRIOR/'build/benchmark-results/n28-three-controls-20261029-r2'
CASE_NAMES = ('qft_exact_forward_basis_seed11_n28',
              'qft_approx_forward_max_distance_6_ghz_n24',
              'qaoa_regular3_n24_p2_s29', 'vqe_scaling_vqe_su2_n24_r3_s29')
LABELS = audit.LABELS
CURRENT_SHA = '2184aa922b93882aa3b074c0e3aea37b7d531c7be54363d646479fe38d9beaac'
SOURCE_NAMES = ('CMakeLists.txt', 'include/compqsim/result.hpp', 'src/compression/error_control.hpp',
    'src/compression/error_control.cpp', 'src/compression/norm_gain.hpp', 'src/compression/dynamic_lambda.hpp',
    'src/runtime/window_driver.cpp', 'src/runtime/group_operation.cpp', 'src/runtime/group_operation.hpp',
    'src/backend/execution_context.hpp', 'src/backend/hip/execution_context.hip',
    'src/backend/hip/planar_codec.hip', 'src/state/compressed_state.hpp',
    'src/runtime/distributed_result.cpp', 'benchmark/circuit/circuit_bench.cpp',
    'benchmark/research/stage_norm_audit.py', 'benchmark/research/stage_norm_native.py')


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
    temporary = path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def cases():
    bank, provenance = {}, []
    for relative in ('build/research-growth-cap/expanded-01/manifest.json',
                     'build/research-square-sum/expanded-01/manifest.json'):
        path = PRIOR/relative
        provenance.append(dict(path=str(path), sha256=sha(path)))
        bank.update((c['case'], c) for c in read(path)['cases'])
    prepared = FULL28/'preparation/status.json'
    c = next(c for c in read(prepared)['cases'] if c['case'] == CASE_NAMES[0])
    bank[c['case']] = c
    result = []
    for name in CASE_NAMES:
        c = dict(bank[name])
        require(c['qubits'] in (24, 28) and c['family'] != 'BV' and c['plan']['stages'] > 1,
                'native multistage scope changed')
        for key in ('qasm', 'sidecar', 'reference'):
            require(sha(c[key]) == c[key+'_sha256'], key+' identity changed: '+name)
        require(Path(c['reference']).stat().st_size == 16*(1 << c['qubits']), 'FP64 reference size')
        require('qasm_sha256: '+c['qasm_sha256'] in Path(c['sidecar']).read_text().splitlines(),
                'reference sidecar identity')
        result.append({k:c[k] for k in ('case','family','qubits','qasm','qasm_sha256','sidecar',
                        'sidecar_sha256','reference','reference_sha256','plan')})
    return result, provenance


def cache_values(path):
    result = {}
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith(('#','//')) and ':' in line and '=' in line:
            result[line.split(':',1)[0]] = line.split('=',1)[1]
    return result


def binary_identity(path, label):
    path = path.resolve()
    cache = path.parent/'CMakeCache.txt'
    cfg = cache_values(cache)
    for suffix in ('SQUARE_SUM', 'BUDGET_SEARCH', 'DYNAMIC_LAMBDA', 'LOG_INTERPOLATION',
                   'BUDGET_FEEDBACK', 'TERMINAL_FEEDBACK', 'TERMINAL_NORM_GAIN'):
        require(cfg.get('COMPQSIM_RESEARCH_FIDELITY_'+suffix) == 'ON', 'required switch disabled: '+suffix)
    require(cfg.get('COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP') == '2' and
            cfg.get('COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP','0') == '0', 'growth settings changed')
    mode = cfg.get('COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN','0')
    require(mode == {'current':'0','rescue':'1','always':'2'}[label], 'stage norm build mode mismatch')
    if label == 'current':
        require(sha(path) == CURRENT_SHA, 'current arm must be exact frozen r2 current binary')
    else:
        require(Path(cfg['CMAKE_HOME_DIRECTORY']).resolve() == ROOT, 'candidate came from another worktree')
    require(Path(cfg['COMPQSIM_HIPPFPL_SOURCE_DIR']).resolve() == Path('/workspace/hipPFPL-quantizer-fix'),
            'quantizer source changed')
    return dict(original_path=str(path), original_cache=str(cache), sha256=sha(path),
                cache_sha256=sha(cache), research_flags={k:v for k,v in cfg.items() if k.startswith('COMPQSIM_RESEARCH_')})


def prepare(args):
    require(not args.out.exists(), 'new output directory required for preparation')
    selected, provenance = cases()
    runners = {label:binary_identity(getattr(args, label), label) for label in LABELS}
    require(len({r['sha256'] for r in runners.values()}) == 3, 'three distinct binaries required')
    args.out.mkdir(parents=True)
    for label, info in runners.items():
        dest = args.out/'binaries'/label
        dest.mkdir(parents=True)
        for source, filename in ((info['original_path'],'compqsim_circuit_bench'),
                                 (info['original_cache'],'CMakeCache.txt')):
            shutil.copy2(source, dest/filename)
        info['path'] = str((dest/'compqsim_circuit_bench').resolve())
    prior_manifest = read(FULL28/'manifest.json')
    source_names = set(SOURCE_NAMES)
    for pattern in ('src/**/*.cpp', 'src/**/*.hip', 'src/**/*.hpp', 'include/**/*.hpp', 'cmake/**/*.cmake'):
        source_names.update(str(p.relative_to(ROOT)) for p in ROOT.glob(pattern))
    dependency = Path('/workspace/hipPFPL-quantizer-fix')
    revision = subprocess.check_output(['git','-c','safe.directory='+str(dependency),'-C',str(dependency),'rev-parse','HEAD'],text=True).strip()
    require(revision == '7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8', 'quantizer dependency revision changed')
    manifest = dict(schema='compqsim.stage-norm-native/1', created_utc=utc(), cases=selected,
        case_banks=provenance, runners=runners, warmup=1, repeats=3, expected_points=12,
        expected_formal_samples=36, source_root=str(ROOT), source_sha256={n:sha(ROOT/n) for n in sorted(source_names)},
        dependency=dict(path=str(dependency), revision=revision),
        runtime_library_path=prior_manifest['runtime_library_path'],
        frozen_current_source_run=str(FULL28), order='rotated three-arm permutations by case index',
        planner='native automatic; no block, group or stage overrides',
        timing='simulate median; includes all real gain applications during simulation; full-reference queries excluded',
        packet='complete final FP32 AoS state; all envelopes and retained gain metadata counted',
        fidelity='full independent FP64 reference raw H, no verifier normalization',
        limitation='four selected cases; RSS remains empirical; no universal or probabilistic guarantee')
    save(args.out/'manifest.json', manifest)
    print(json.dumps(dict(state='PREPARED', cases=len(selected), points=12, formal_samples=36)), flush=True)


def identity(pid, proc_root=Path('/proc')):
    path = proc_root/str(pid)
    try:
        fields = (path/'stat').read_text().split(') ',1)[1].split()
        return dict(pid=pid, state=fields[0], start_ticks=fields[19],
                    argv=[x.decode() for x in (path/'cmdline').read_bytes().split(b'\0') if x])
    except FileNotFoundError:
        return None


def check_reservation(reservation, proc_root=Path('/proc')):
    require(reservation['physical_gpu'] in range(4), 'invalid physical GPU')
    require(reservation['mode'] == 'paused_idle_worker', 'explicit paused idle worker reservation required')
    require(reservation['prior_state'] in ('WAITING_FOR_DEVICE','WAITING_FOR_READY_CASE','WAITING_FOR_PILOT'),
            'reservation was not acquired at an idle worker boundary')
    expected = reservation['worker']
    actual = identity(expected['pid'], proc_root)
    require(actual is not None and all(actual[k] == expected[k] for k in ('pid','start_ticks','argv')),
            'reserved worker identity changed')
    require(actual['state'] in ('T','t'), 'reserved worker is not stopped')
    return actual


def idle_twice(out, gpu, check):
    good = 0
    history = []
    while good < 2:
        check()
        observation = dict(checked_utc=utc(), idle=False)
        try:
            r = subprocess.run(['/opt/dtk/bin/rocm-smi','--showuse','--json'],
                               capture_output=True, text=True, timeout=10)
            require(r.returncode == 0, 'device telemetry failed')
            data = json.loads(r.stdout)[f'card{gpu}']
            use = float(data.get('HCU use (%)',data.get('GPU use (%)')))
            require(math.isfinite(use) and 0 <= use <= 100, 'invalid device utilization')
            observation.update(utilization_percent=use, idle=use <= 5)
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            observation['error'] = repr(exc)
        good = good+1 if observation['idle'] else 0
        history.append(observation)
        save(out, dict(physical_gpu=gpu, consecutive_idle=good, observations=history[-24:]))
        if good < 2:
            time.sleep(5)


def command(case, binary, label, output):
    return ['/opt/mpi/bin/mpirun','-np','1','--allow-run-as-root','--bind-to','none',binary,
        '--qasm',case['qasm'],'--meta',case['sidecar'],'--mode','blocked','--codec','pfpl_raw',
        '--error-control','fidelity','--warmup','1','--repeats','3','--verify','ref-h','--h-min','.999',
        '--state-format','binary-fp64','--state-file',case['reference'],
        '--label',case['case']+'.'+label,'--out',str(output),'--fidelity-target','.999',
        '--fidelity-search','baseline','--fidelity-proposal','abs','--fidelity-layout','interleaved',
        '--fidelity-predictor','calibrated','--fidelity-abs-bound',repr(.001 * 2**(-case['qubits']/2))]


def terminate_owned(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=15)


def execute(argv, dest, timeout, env, check):
    save(dest/'command.json', dict(argv=argv, timeout_seconds=timeout, started_utc=utc()))
    start = time.monotonic()
    with (dest/'stdout.log').open('xb') as stdout, (dest/'stderr.log').open('xb') as stderr:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                   env=env, start_new_session=True)
        save(dest/'process.json', identity(process.pid))
        failed = None
        try:
            while process.poll() is None:
                check()
                if time.monotonic()-start >= timeout:
                    raise TimeoutError('benchmark point exceeded its retained timeout')
                time.sleep(.5)
        except BaseException as exc:
            failed = repr(exc)
            terminate_owned(process)
            raise
        finally:
            save(dest/'exit.json', dict(return_code=process.returncode, error=failed,
                elapsed_seconds=time.monotonic()-start, finished_utc=utc()))
    return process.returncode


def report(rows, manifest):
    indexed = {(r['case'],r['label']):r for r in rows}
    comparisons = []
    for case in manifest['cases']:
        old = indexed.get((case['case'],'current'))
        if old is None:
            continue
        for label in ('rescue','always'):
            new = indexed.get((case['case'],label))
            if new is None:
                continue
            comparisons.append(dict(case=case['case'], label=label, stages=old['stages'],
                current_ratio=old['compression_ratio'], candidate_ratio=new['compression_ratio'],
                packet_change_pct=100*(new['stored_bytes_mean']/old['stored_bytes_mean']-1),
                current_ms=old['median_wall_ms'], candidate_ms=new['median_wall_ms'],
                time_change_pct=100*(new['median_wall_ms']/old['median_wall_ms']-1),
                current_H_min=old['H_min'], candidate_H_min=new['H_min'],
                current_rejections=[s['codec_work']['rejected_trials'] for s in old['samples']],
                candidate_rejections=[s['codec_work']['rejected_trials'] for s in new['samples']],
                compensated_stages=[s['compensated_stages'] for s in new['samples']],
                intermediate_compensated_stages=[s['intermediate_compensated_stages'] for s in new['samples']],
                both_H_pass=old['status'] == new['status'] == 'success'))
    return dict(points=len(rows), formal_samples=3*len(rows), expected_points=manifest['expected_points'],
        H_failed_points=sum(r['status'] != 'success' for r in rows), rows=rows, comparisons=comparisons,
        complete=len(rows) == manifest['expected_points'], updated_utc=utc())


def run(args):
    manifest = read(args.out/'manifest.json')
    reservation = read(args.reservation)
    check_reservation(reservation)
    gpu = reservation['physical_gpu']
    stop = False
    def handler(_sig, _frame):
        nonlocal stop
        stop = True
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, handler)
    def check():
        if stop:
            raise InterruptedError('experiment interrupted')
        check_reservation(reservation)
    env = dict(os.environ, ROCR_VISIBLE_DEVICES=str(gpu), HIP_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HSA_FORCE_FINE_GRAIN_PCIE='1',
        LD_LIBRARY_PATH=manifest['runtime_library_path'])
    rows = []
    active = None
    try:
        os.sched_setaffinity(0, set(range(128+8*gpu,136+8*gpu)))
        for relative, expected in manifest['source_sha256'].items():
            require(sha(ROOT/relative) == expected, 'prepared source snapshot changed: '+relative)
        save(args.out/'reservation.json', reservation)
        save(args.out/'session.json', dict(pid=os.getpid(), started_utc=utc(), physical_gpu=gpu,
             state='RUNNING', reservation=str(args.reservation), resume_worker_on_exit=args.resume_reserved_worker))
        for i, case in enumerate(manifest['cases']):
            order = list(itertools.permutations(LABELS))[i % 6]
            for label in order:
                check()
                dest = args.out/'runs'/case['case']/label
                dest.mkdir(parents=True, exist_ok=False)
                active = dict(case=case['case'], label=label)
                idle_twice(dest/'device-preflight.json', gpu, check)
                runner = manifest['runners'][label]
                require(sha(runner['path']) == runner['sha256'], 'frozen executable changed')
                print(json.dumps(dict(state='RUN', **active)), flush=True)
                save(args.out/'progress.json', dict(state='RUNNING', active=active, completed_points=len(rows), updated_utc=utc()))
                rc = execute(command(case, runner['path'], label, dest/'runner.jsonl'), dest,
                             args.timeout, env, check)
                require(rc in (0,3), 'infrastructure/runtime failure; see retained point logs')
                record = read(dest/'runner.jsonl')
                row = audit.audit_record(record, label, case, rc)
                row.update(physical_gpu=gpu, return_code=rc, run_directory=str(dest))
                save(dest/'validated.json', row)
                rows.append(row)
                save(args.out/'summary.json', report(rows, manifest))
                print(json.dumps({k:row[k] for k in ('case','label','status','compression_ratio','median_wall_ms','H_min')}), flush=True)
        save(args.out/'completion.json', dict(state='COMPLETE', points=len(rows), formal_samples=3*len(rows), finished_utc=utc()))
        save(args.out/'progress.json', dict(state='COMPLETE', completed_points=len(rows), updated_utc=utc()))
    except BaseException as exc:
        save(args.out/'failure.json', dict(active=active, completed_points=len(rows), error=repr(exc), finished_utc=utc()))
        save(args.out/'progress.json', dict(state='INTERRUPTED_OR_FAILED', active=active, completed_points=len(rows), error=repr(exc), updated_utc=utc()))
        raise
    finally:
        if args.resume_reserved_worker:
            try:
                check_reservation(reservation)
                os.kill(reservation['worker']['pid'], signal.SIGCONT)
                save(args.out/'reservation-release.json', dict(state='RELEASED', worker=reservation['worker'], released_utc=utc()))
            except BaseException as exc:
                save(args.out/'reservation-release.json', dict(state='FAILED', error=repr(exc), worker=reservation['worker'], updated_utc=utc()))
                raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    for label in LABELS:
        ap.add_argument('--'+label, type=Path)
    ap.add_argument('--reservation', type=Path)
    ap.add_argument('--resume-reserved-worker', action='store_true')
    ap.add_argument('--timeout', type=float, default=1800)
    args = ap.parse_args()
    args.out = args.out.resolve()
    require(0 < args.timeout <= 7200, 'point timeout outside allowed range')
    if args.prepare:
        require(all(getattr(args,l) for l in LABELS), 'three binaries required')
        prepare(args)
    else:
        require(args.reservation is not None, 'run requires explicit worker reservation')
        run(args)


if __name__ == '__main__':
    main()
