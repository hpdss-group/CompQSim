#!/usr/bin/env python3
"""Frozen same-card old98 / compensated retry / dual response comparison.

Preparation is CPU-only. The existing stage-norm reservation/child lifecycle is
reused by response_session.py; this runner never acquires a device itself.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess

import response_audit as audit
import stage_norm_native as shared

ROOT, FULL28 = shared.ROOT, shared.FULL28
CASE_BANK = ROOT/'build/benchmark-results/stage-norm-20261029'
PRIOR_RUN = ROOT/'build/benchmark-results/angle-usage-20261029'
LABELS = audit.LABELS
CASE_NAMES = ('qft_approx_forward_max_distance_6_ghz_n24',
              'qft_exact_forward_basis_seed11_n28',
              'qaoa_regular3_n24_p2_s29', 'vqe_scaling_vqe_su2_n24_r3_s29')
ORDERS = tuple(LABELS[i % 3:] + LABELS[:i % 3] for i in range(4))
require, read, save, sha, utc = shared.require, shared.read, shared.save, shared.sha, shared.utc
check_reservation, idle_twice = shared.check_reservation, shared.idle_twice


def cases():
    manifest = read(CASE_BANK/'manifest.json')
    bank = {c['case']:c for c in manifest['cases']}
    selected = []
    for name in CASE_NAMES:
        case = bank[name]
        require(case['qubits'] in (24, 28) and case['family'] != 'BV' and case['plan']['stages'] > 1,
                'native multistage scope changed')
        for key in ('qasm', 'sidecar', 'reference'):
            require(sha(case[key]) == case[key+'_sha256'], key+' identity changed: '+name)
        require(Path(case['reference']).stat().st_size == 16*(1 << case['qubits']), 'FP64 reference size')
        require('qasm_sha256: '+case['qasm_sha256'] in Path(case['sidecar']).read_text().splitlines(),
                'reference sidecar identity')
        selected.append(case)
    return selected, manifest


def binary_identity(path, label):
    # All three arms are newly built from this worktree. Old rescue is retained
    # separately as a correctness witness, never used for cross-time timing.
    info = shared.binary_identity(path, 'rescue')
    cfg = shared.cache_values(path.resolve().parent/'CMakeCache.txt')
    require(cfg.get('COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT') == '98',
            'strict 98 percent build required: '+label)
    require(cfg.get('COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE') == str(audit.MODES[label]),
            'compensated response build mode mismatch: '+label)
    build_path = path.resolve().parent/'build-manifest.json'
    build = read(build_path)
    require(build['files']['compqsim_circuit_bench'] == info['sha256'] and
            build['files']['CMakeCache.txt'] == info['cache_sha256'], 'build identity mismatch: '+label)
    for relative, expected in build['sources'].items():
        require(sha(ROOT/relative) == expected, 'built source changed: '+relative)
    info.update(original_build_manifest=str(build_path), build_manifest_sha256=sha(build_path),
                built_source_sha256=build['sources'])
    return info


def check_prior_control(row, prior):
    require(row['case'] == prior['case'], 'prior rescue case mismatch')
    require(row['status'] == prior['status'], 'baseline98 changed prior raw-H status')
    require(len(row['samples']) == len(prior['samples']) == 3, 'prior rescue repeats changed')
    for new, old in zip(row['samples'], prior['samples']):
        for key in ('rep', 'stored_bytes', 'H', 'gain'):
            require(new[key] == old[key], 'baseline98 differs from frozen rescue98: '+key)
    return dict(state='PASS', compared=('rep', 'stored_bytes', 'H', 'gain'),
                use='correctness only; prior timing is not compared')


def prepare(args):
    require(not args.out.exists(), 'new output directory required for preparation')
    selected, previous = cases()
    runners = {label:binary_identity(getattr(args,label),label) for label in LABELS}
    require(len({r['sha256'] for r in runners.values()}) == 3, 'three distinct binaries required')
    flags = [{k:v for k,v in r['research_flags'].items()
              if k != 'COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE'} for r in runners.values()]
    require(all(f == flags[0] for f in flags), 'non-response research settings differ')
    maps = [r['built_source_sha256'] for r in runners.values()]
    require(all(s == maps[0] for s in maps), 'three variants came from different scientific sources')
    prior_rows = {}
    for case in selected[:2]:
        record = PRIOR_RUN/'runs'/case['case']/'rescue98'/'validated.json'
        prior_rows[case['case']] = dict(path=str(record), sha256=sha(record), record=read(record))
    source_names = set(shared.SOURCE_NAMES)
    source_names.update(('benchmark/research/response_native.py',
                         'benchmark/research/response_audit.py',
                         'benchmark/research/response_session.py',
                         'benchmark/research/angle_usage_native.py',
                         'benchmark/research/angle_usage_audit.py',
                         'benchmark/research/angle_usage_session.py',
                         'benchmark/research/stage_norm_session.py'))
    for pattern in ('src/**/*.cpp','src/**/*.hip','src/**/*.hpp','include/**/*.hpp','cmake/**/*.cmake'):
        source_names.update(str(p.relative_to(ROOT)) for p in ROOT.glob(pattern))
    dependency = Path('/workspace/hipPFPL-quantizer-fix')
    revision = subprocess.check_output(['git','-c','safe.directory='+str(dependency),'-C',str(dependency),
                                        'rev-parse','HEAD'],text=True).strip()
    require(revision == '7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8', 'quantizer revision changed')
    args.out.mkdir(parents=True)
    for label, info in runners.items():
        dest = args.out/'binaries'/label
        dest.mkdir(parents=True)
        for source, filename in ((info['original_path'],'compqsim_circuit_bench'),
                                 (info['original_cache'],'CMakeCache.txt'),
                                 (info['original_build_manifest'],'build-manifest.json')):
            shutil.copy2(source,dest/filename)
        info['path'] = str((dest/'compqsim_circuit_bench').resolve())
    manifest = dict(schema='compqsim.compensated-response-native/1',created_utc=utc(),cases=selected,
        runners=runners,warmup=1,repeats=3,expected_points=12,expected_formal_samples=36,
        source_root=str(ROOT),source_sha256={n:sha(ROOT/n) for n in sorted(source_names)},
        dependency=dict(path=str(dependency),revision=revision),
        runtime_library_path=previous['runtime_library_path'],
        prior_run=dict(path=str(PRIOR_RUN),manifest_sha256=sha(PRIOR_RUN/'manifest.json'),
                       rescue_binary=read(PRIOR_RUN/'manifest.json')['runners']['rescue98'],rows=prior_rows),
        orders=ORDERS,planner='native automatic; no block, group or stage overrides',
        timing='simulate median; includes actual gain applications and retries; independent reference excluded',
        packet='complete final FP32 AoS state including envelopes and retained whole-state gain',
        fidelity='full independent FP64 reference raw H >= .999; no verifier normalization or extra norm gate',
        angle_usage='all arms strict 98 percent: charge cumulative angle A as A/.98; preserve norm interval',
        response_modes=dict(baseline98=0,retry98=1,dual98=2),
        response_description=dict(baseline98='old98 unchanged numerical behavior',
            retry98='compensated rejection plus consistent response feedback',
            dual98='mode1 plus raw/compensated next-proposal banks'),
        limitation='four selected native multistage cases; RSS empirical; no universal or probabilistic guarantee')
    save(args.out/'manifest.json',manifest)
    print(json.dumps(dict(state='PREPARED',cases=4,points=12,formal_samples=36)),flush=True)


def report(rows, manifest):
    indexed = {(r['case'],r['label']):r for r in rows}
    comparisons = []
    for case in manifest['cases']:
        old = indexed.get((case['case'],'baseline98'))
        if old is None:
            continue
        for label in ('retry98','dual98'):
            new = indexed.get((case['case'],label))
            if new is None:
                continue
            comparisons.append(dict(case=case['case'],label=label,
                control_ratio=old['compression_ratio'],candidate_ratio=new['compression_ratio'],
                packet_change_pct=100*(new['stored_bytes_mean']/old['stored_bytes_mean']-1),
                control_ms=old['median_wall_ms'],candidate_ms=new['median_wall_ms'],
                time_change_pct=100*(new['median_wall_ms']/old['median_wall_ms']-1),
                control_H_min=old['H_min'],candidate_H_min=new['H_min'],
                control_norm=[s['norm'] for s in old['samples']],
                candidate_norm=[s['norm'] for s in new['samples']],
                control_rejections=[s['codec_work']['rejected_trials'] for s in old['samples']],
                candidate_rejections=[s['codec_work']['rejected_trials'] for s in new['samples']],
                both_H_pass=old['status']==new['status']=='success'))
    return dict(points=len(rows),formal_samples=3*len(rows),expected_points=12,
        H_failed_points=sum(r['status']!='success' for r in rows),rows=rows,comparisons=comparisons,
        complete=len(rows)==12,updated_utc=utc())


def run(args):
    manifest, reservation = read(args.out/'manifest.json'), read(args.reservation)
    check_reservation(reservation)
    gpu = reservation['physical_gpu']
    stopped = False
    def handler(_sig,_frame):
        nonlocal stopped
        stopped = True
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,handler)
    def check():
        if stopped:
            raise InterruptedError('compensated response experiment interrupted')
        check_reservation(reservation)
    env = dict(os.environ,ROCR_VISIBLE_DEVICES=str(gpu),HIP_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',HSA_FORCE_FINE_GRAIN_PCIE='1',LD_LIBRARY_PATH=manifest['runtime_library_path'])
    rows, active = [], None
    try:
        os.sched_setaffinity(0,set(range(128+8*gpu,136+8*gpu)))
        for relative, expected in manifest['source_sha256'].items():
            require(sha(ROOT/relative)==expected,'prepared source snapshot changed: '+relative)
        save(args.out/'reservation.json',reservation)
        save(args.out/'session.json',dict(pid=os.getpid(),started_utc=utc(),physical_gpu=gpu,
             state='RUNNING',reservation=str(args.reservation),resume_worker_on_exit=False))
        for index, case in enumerate(manifest['cases']):
            for label in manifest['orders'][index]:
                check()
                dest = args.out/'runs'/case['case']/label
                dest.mkdir(parents=True,exist_ok=False)
                active = dict(case=case['case'],label=label)
                idle_twice(dest/'device-preflight.json',gpu,check)
                runner = manifest['runners'][label]
                require(sha(runner['path'])==runner['sha256'],'frozen executable changed')
                print(json.dumps(dict(state='RUN',**active)),flush=True)
                save(args.out/'progress.json',dict(state='RUNNING',active=active,
                    completed_points=len(rows),updated_utc=utc()))
                rc = shared.execute(shared.command(case,runner['path'],label,dest/'runner.jsonl'),
                                    dest,args.timeout,env,check)
                require(rc in (0,3),'infrastructure/runtime failure; see retained point logs')
                row = audit.audit_record(read(dest/'runner.jsonl'),label,case,rc)
                row.update(physical_gpu=gpu,return_code=rc,run_directory=str(dest))
                if label == 'baseline98' and case['case'] in manifest['prior_run']['rows']:
                    prior = manifest['prior_run']['rows'][case['case']]
                    require(sha(prior['path'])==prior['sha256'],'prior rescue evidence changed')
                    row['prior_control_equivalence'] = check_prior_control(row,prior['record'])
                save(dest/'validated.json',row)
                rows.append(row)
                save(args.out/'summary.json',report(rows,manifest))
                print(json.dumps({k:row[k] for k in ('case','label','status','compression_ratio',
                                                    'median_wall_ms','H_min')}),flush=True)
        save(args.out/'completion.json',dict(state='COMPLETE',points=len(rows),formal_samples=3*len(rows),finished_utc=utc()))
        save(args.out/'progress.json',dict(state='COMPLETE',completed_points=len(rows),updated_utc=utc()))
    except BaseException as exc:
        save(args.out/'failure.json',dict(active=active,completed_points=len(rows),error=repr(exc),finished_utc=utc()))
        save(args.out/'progress.json',dict(state='INTERRUPTED_OR_FAILED',active=active,
             completed_points=len(rows),error=repr(exc),updated_utc=utc()))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare',action='store_true')
    mode.add_argument('--run',action='store_true')
    parser.add_argument('--out',type=Path,required=True)
    for label in LABELS:
        parser.add_argument('--'+label,type=Path)
    parser.add_argument('--reservation',type=Path)
    parser.add_argument('--timeout',type=float,default=1800)
    args = parser.parse_args()
    args.out = args.out.resolve()
    require(0<args.timeout<=7200,'point timeout outside allowed range')
    if args.prepare:
        require(all(getattr(args,label) for label in LABELS),'three binaries required')
        prepare(args)
    else:
        require(args.reservation is not None,'run requires explicit worker reservation')
        run(args)


if __name__ == '__main__':
    main()
