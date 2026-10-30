#!/usr/bin/env python3
"""CPU-only scientific audit for the frozen 28/32-bit protocol matrix."""
from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
import statistics
import struct

import large_controls_common as common
import retry_margin_audit

H_MIN = .999
_HASH_CACHE = {}


def harmonic_mean(values):
    if not values or any(value is None for value in values):
        return None
    common.require(all(isinstance(value,(int,float)) and math.isfinite(value) and value>0 for value in values),
                   'harmonic compression ratios must be finite and positive')
    return statistics.harmonic_mean(values)


def stage_ratios_from_bytes(stages):
    common.require(all(type(stage['raw_bytes']) is int and stage['raw_bytes']>0 and
                       type(stage['stored_bytes']) is int and stage['stored_bytes']>0 for stage in stages),
                   'invalid stage byte counts for harmonic mean')
    return [stage['raw_bytes']/stage['stored_bytes'] for stage in stages]


class Check:
    def __init__(self):
        self.count = 0

    def require(self, value, message):
        self.count += 1
        common.require(value, message)

    def close(self, actual, expected, message, rel=5e-11, absolute=2e-14):
        self.require(isinstance(actual, (int, float)) and math.isfinite(actual) and
                     math.isclose(actual, expected, rel_tol=rel, abs_tol=absolute), message)


def checked_hash(path):
    path = Path(path)
    s = path.stat()
    key = (str(path.resolve()), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
    if key not in _HASH_CACHE:
        _HASH_CACHE[key] = common.sha(path)
    return _HASH_CACHE[key]


def storage_summary(stages, trials, raw_bytes, final_bytes, plan_stages, check):
    check.require(isinstance(stages, list) and [s['stage'] for s in stages] == list(range(plan_stages)),
                  'accepted native stages missing, duplicated, or initialization included')
    check.require(all(type(s['raw_bytes']) is int and s['raw_bytes'] == raw_bytes and
                      type(s['stored_bytes']) is int and s['stored_bytes'] > 0 for s in stages), 'stage packet extent')
    check.require(not stages or stages[-1]['stored_bytes'] == final_bytes, 'last accepted stage differs from returned state')
    accepted = [t for t in trials if t['accepted']]
    if trials:
        check.require([(s['stage'], s['stored_bytes']) for s in stages] ==
                      [(t['stage'], t['stored_bytes']) for t in accepted], 'stage snapshots differ from accepted trials')
    rejected = [t for t in trials if not t['accepted']]
    packet_sum = sum(s['stored_bytes'] for s in stages)
    rejected_sum = sum(t['stored_bytes'] for t in rejected)
    ratios = stage_ratios_from_bytes(stages)
    return dict(stages=stages, stage_ratios=ratios,
        stage_compression_ratio_mean=harmonic_mean(ratios),
        stage_compression_ratio_mean_method='harmonic',
        accepted_stage_packet_sum_bytes=packet_sum,
        accepted_stage_packet_mean_bytes=packet_sum/len(stages) if stages else None,
        accepted_stage_packet_max_bytes=max((s['stored_bytes'] for s in stages), default=None),
        process_aggregate_compression_ratio=raw_bytes*len(stages)/packet_sum if packet_sum else None,
        all_attempt_packet_sum_bytes=packet_sum+rejected_sum,
        rejected_candidate_extra_packet_sum_bytes=rejected_sum,
        rejected_candidate_packets=[dict(stage=t['stage'], attempt=t['attempt'], stored_bytes=t['stored_bytes']) for t in rejected])


def validate_runner_stage_mean(rep, summary, check):
    # Frozen runners predate the method marker and emitted an arithmetic mean.
    # Check their original field without relabeling it, then publish the newly
    # requested harmonic statistic computed from the retained stage packets.
    method=rep.get('stage_compression_ratio_mean_method','arithmetic')
    check.require(method in ('arithmetic','harmonic'),'unknown runner stage mean method')
    ratios=summary['stage_ratios']
    expected=harmonic_mean(ratios) if method=='harmonic' else statistics.mean(ratios) if ratios else None
    if expected is None:
        check.require(rep['stage_compression_ratio_mean'] is None,'empty-plan stage mean')
    else:
        check.close(rep['stage_compression_ratio_mean'],expected,'runner stage mean differs from declared method')
    return method


def harmonic_row(row):
    """Recompute old/new audited rows without changing their saved evidence."""
    result=deepcopy(row)
    means=[]
    for sample in result.get('samples',[]):
        ratios=stage_ratios_from_bytes(sample['stages'])
        sample.setdefault('source_stage_compression_ratio_mean_method',
                          sample.get('stage_compression_ratio_mean_method','arithmetic'))
        sample.update(stage_ratios=ratios,stage_compression_ratio_mean=harmonic_mean(ratios),
                      stage_compression_ratio_mean_method='harmonic')
        means.append(sample['stage_compression_ratio_mean'])
    result.update(stage_compression_ratio_mean=harmonic_mean(means),
                  stage_compression_ratio_mean_method='harmonic')
    return result


def initial_trials(trials, plan, work, final, check):
    stage = attempt = rejected = exact = 0
    angle = norm = 0.
    for trial in trials:
        check.require(trial['stage'] == stage and trial['attempt'] == attempt, 'initial H trial chronology')
        check.require(trial['accepted'] is trial['feasible'] and trial['search_probe'] == 0 and
                      not trial.get('norm_gain_active', trial['terminal_norm_gain_active']) and
                      trial['reconstruction_gain'] == 1, 'initial H changed native control/gain')
        a, l = trial['angle'], trial['log_norm']
        valid = all(isinstance(v, (float, int)) and math.isfinite(v) for v in (a, l, trial['relative_l2']))
        delta = .99*(1-H_MIN)*(stage+1)/plan['stages']
        if valid and angle+a < math.pi/2:
            low = norm+l+2*math.log(math.cos(angle+a))
            high = norm+l
            feasible = low >= math.log1p(-delta)-2e-14 and high <= math.log1p(delta)+2e-14
            reject_allowed = low < math.log1p(-delta)+2e-14 or high > math.log1p(delta)-2e-14
        else:
            feasible = False
            reject_allowed = True
        if trial['accepted']:
            check.require(feasible, 'initial H accepted outside triangle ledger')
            angle += a
            norm += l
            check.close(trial['certificate_lower'], math.exp(low), 'initial H lower ledger')
            check.close(trial['certificate_upper'], math.exp(high), 'initial H upper ledger')
            if trial['exact']:
                check.require(a == l == trial['relative_l2'] == 0, 'initial H inexact fallback')
                exact += 1
            stage += 1
            attempt = 0
        else:
            check.require(reject_allowed and not trial['exact'], 'initial H rejected feasible/exact trial')
            check.close(trial['certificate_lower'], math.exp(norm)*math.cos(angle)**2, 'rejection debited angle')
            check.close(trial['certificate_upper'], math.exp(norm), 'rejection debited norm')
            rejected += 1
            attempt += 1
    check.require(stage == plan['stages'] and work['rejected_trials'] == rejected and
                  work['accepted_exact_trials'] == exact, 'initial H missing stage/retry')
    check.require(not trials or trials[-1]['stored_bytes'] == final, 'initial H terminal packet')
    return dict(control='triangle', rejected=rejected, accepted_exact=exact,
                cumulative_angle=angle, cumulative_log_norm=norm)


def validate_record(record, job, config, reference, return_code):
    row = {k:job.get(k) for k in ('case', 'qubits', 'family', 'domain', 'parameter_status', 'subfamily', 'structural_stratum', 'qasm_sha256')}
    row.update(config_id=config['id'], codec=config['codec'], error_control=config['error_control'],
               status='data_error', return_code=return_code, samples=[], audit_checks=0)
    if return_code not in (0, 3):
        row.update(status='timeout' if return_code == 124 else 'runtime_error', failure_reason=f'runner exited {return_code}')
        return row
    check = Check()
    try:
        plan, ident, n = reference['plan'], config['id'], job['qubits']
        check.require(record['circuit']['num_qubits'] == plan['num_qubits'] == n and
                      record['circuit']['num_ops'] == plan['num_ops'] == job['gates'], 'native plan/circuit identity')
        check.require(record['session']['ranks'] == 1 and job['family'] != 'BV' and
                      'qasmb_vqe_uccsd' not in job['case'], 'rank or excluded circuit')
        cfg = record['config']
        expected = dict(mode='blocked', codec='hipsz' if ident == 'original_abs' else 'pfpl_raw',
            error_control='abs' if ident == 'original_abs' else 'fidelity', requested_block_qubits=0,
            requested_group_qubits=0, block_qubits=plan['block_qubits'], group_qubits=plan['group_qubits'],
            warmup=1, repeats=3, verify_mode='ref-h', h_min=H_MIN, fidelity_min=None, norm_tol=None)
        if ident == 'original_abs':
            expected.update(hipsz_layout='interleaved', abs_error_bound=job['absolute_bound'],
                fidelity_accumulation='triangle', research_fidelity_dynamic_lambda='off',
                research_fidelity_terminal_norm_gain='off',research_fidelity_angle_usage_percent=100,
                research_fidelity_angle_usage_strict=False,research_fidelity_compensated_response=0)
        elif ident == 'initial_h':
            expected.update(fidelity_target=H_MIN, fidelity_layout='interleaved', fidelity_proposal='rms',
                fidelity_predictor='baseline', fidelity_search='baseline', fidelity_accumulation='triangle',
                research_fidelity_dynamic_lambda='off', research_fidelity_terminal_norm_gain='off',
                research_fidelity_angle_usage_percent=100,research_fidelity_angle_usage_strict=False,
                research_fidelity_compensated_response=0)
        else:
            expected.update(fidelity_target=H_MIN, fidelity_layout='interleaved', fidelity_proposal='abs',
                fidelity_predictor='calibrated', fidelity_search='baseline', fidelity_abs_error_bound=job['absolute_bound'],
                fidelity_accumulation='square_sum_research_no_guarantee',
                research_fidelity_dynamic_lambda='terminal_budget_feedback_v3',
                research_fidelity_parameter_search='budget_local_bracket', research_fidelity_interpolation='log_abs',
                research_fidelity_first_growth_cap=0, research_fidelity_stage_norm_gain='rescue',
                research_fidelity_compensated_response=2, research_fidelity_angle_usage_percent=98,
                research_fidelity_angle_usage_strict=True, research_fidelity_compensated_retry_percent=90)
        check.require(config['codec'] == expected['codec'] and config['error_control'] == expected['error_control'] and
                      config['layout'] == 'interleaved', 'protocol mislabeled')
        for key, value in expected.items():
            check.require(cfg.get(key) == value, 'configuration mismatch: '+key)
        source = record['source']
        for field in ('qasm', 'sidecar'):
            check.require(checked_hash(job[field]) == job[field+'_sha256'], field+' changed')
        check.require(source['qasm_sha256'] == job['qasm_sha256'] and
                      Path(source['meta_path']).resolve() == Path(job['sidecar']).resolve(), 'source sidecar identity')
        refpath = Path(reference['path'])
        check.require(refpath.resolve() == Path(source['reference_path']).resolve() and
                      refpath.stat().st_size == 16*(1 << n), 'reference extent/path')
        check.require(checked_hash(refpath) == source['reference_sha256'] == reference['sha256'], 'full reference hash')
        check.require(reference['identity']['qasm_sha256'] == job['qasm_sha256'] and
                      reference['identity']['amplitudes'] == 1 << n and
                      source['reference_format'] == 'binary-fp64', 'reference identity/format')
        reps = record['timing']['reps']
        check.require([r['rep'] for r in reps] == [0, 1, 2], 'three formal samples required')
        traces = []
        for rep in reps:
            store, ver, work, trials = rep['storage'], rep['verification'], rep['codec_work'], rep['compression_trials']
            raw = 8*(1 << n)
            blocks = 1 << (n-plan['block_qubits'])
            check.require(store['raw_state_bytes'] == raw and store['block_count'] == blocks and
                          store['planar_blocks'] == 0 and
                          store['raw_blocks']+store['zero_blocks']+store['interleaved_blocks'] == blocks, 'FP32 AoS packet extent')
            gain = store['reconstruction_gain']
            check.require(math.isfinite(gain) and gain > 0 and
                          gain == struct.unpack('<f', struct.pack('<f', gain))[0], 'non-FP32 reconstruction gain')
            metadata = 0 if gain == 1 else 4
            params = 10 if ident == 'original_abs' else 8
            check.require(store['state_metadata_bytes'] == metadata and
                          store['serialized_state_bytes'] == store['payload_bytes']+21*blocks+params*store['interleaved_blocks']+metadata,
                          'incomplete final serialized packet')
            check.require(ident == 'current' or gain == 1, 'baseline gained state normalization')
            check.require(work['encode_rounds'] == plan['stages']+1 and work['search_probes'] == 0 and
                          work['split_join_ms'] == 0, 'native stage count/search/layout changed')
            if ident == 'current':
                module = retry_margin_audit.private_audit(90)
                external = module.Audit(job['case']+' '+str(rep['rep']))
                trace = module.audit_trials(trials, plan['stages'], 'dual98', raw, H_MIN, external)
                check.count += external.checks
                check.require(work['rejected_trials']==len(trace['rejected']) and
                    work['accepted_exact_trials']==sum(t['accepted'] and t['exact'] for t in trials),
                    'current rejection/exact counters differ from trials')
            elif ident == 'initial_h':
                trace = initial_trials(trials, plan, work, store['serialized_state_bytes'], check)
            else:
                check.require(not trials and work['rejected_trials'] == 0, 'native ABS uses cumulative trials')
                trace = dict(control='native_abs', rejected=0)
            traces.append(trace)
            if trials:
                final_trial=next(t for t in reversed(trials) if t['accepted'])
                check.require(final_trial['stored_bytes']==store['serialized_state_bytes'] and
                    final_trial['state_metadata_bytes']==store['state_metadata_bytes'] and
                    final_trial['reconstruction_gain']==gain,'final accepted packet/gain differs from returned state')
            stages = storage_summary(rep['stage_storage'], trials, raw, store['serialized_state_bytes'], plan['stages'], check)
            source_mean_method=validate_runner_stage_mean(rep,stages,check)
            check.require(ver['mode'] == 'ref-h' and ver['ran'] and ver['evaluated'] and
                          ver['criterion'] == 'H only; no normalized fidelity or norm threshold', 'raw-H verifier missing')
            check.close(ver['H'], 1-abs(ver['overlap_abs']**2-1), 'raw-H equation')
            passed = ver['H'] >= H_MIN
            check.require(ver['passed'] is passed and rep['wall_ms'] > 0 and ver['wall_ms'] >= 0, 'H status or time')
            row['samples'].append(dict(rep=rep['rep'], wall_ms=rep['wall_ms'], verification_wall_ms=ver['wall_ms'],
                H=ver['H'], norm=ver['norm'], ref_norm=ver['ref_norm'], overlap_abs=ver['overlap_abs'], quality_eligible=passed,
                raw_state_bytes=raw, stored_bytes=store['serialized_state_bytes'], payload_bytes=store['payload_bytes'],
                compression_ratio=raw/store['serialized_state_bytes'], storage_fraction=store['serialized_state_bytes']/raw,
                reconstruction_gain=gain, codec_work=work,
                source_stage_compression_ratio_mean_method=source_mean_method, **stages))
        passed = all(s['quality_eligible'] for s in row['samples'])
        status = 'success' if passed else 'accuracy_failed'
        check.require(return_code == (0 if passed else 3) and record['run']['status'] == status, 'H failure hidden by status')
        samples = row['samples']
        fraction = statistics.mean(s['storage_fraction'] for s in samples)
        stage_means = [s['stage_compression_ratio_mean'] for s in samples]
        row.update(status=status, quality_eligible=passed, H_min=min(s['H'] for s in samples),
            H_max=max(s['H'] for s in samples), quality_passes=sum(s['quality_eligible'] for s in samples),
            compression_ratio=1/fraction, storage_fraction_mean=fraction,
            stored_bytes_mean=statistics.mean(s['stored_bytes'] for s in samples),
            wall_median_ms=statistics.median(s['wall_ms'] for s in samples),
            verification_median_ms=statistics.median(s['verification_wall_ms'] for s in samples),
            stage_compression_ratio_mean=harmonic_mean(stage_means),
            stage_compression_ratio_mean_method='harmonic',
            trial_metadata=dict(per_repeat=traces, checks=check.count), audit_checks=check.count)
    except (ValueError, KeyError, TypeError, OSError, OverflowError, ZeroDivisionError) as error:
        row.update(status='data_error', failure_reason=f'{type(error).__name__}: {error}', audit_checks=check.count)
    return row


def summarize(rows, jobs):
    rows=[harmonic_row(row) for row in rows]
    measured = [r for r in rows if common.measured(r)]
    return dict(schema='compqsim.large-controls-summary/1', updated_utc=common.utc(),
        expected_points=sum(len(j['config_ids']) for j in jobs), recorded_points=len(rows),
        measured_points=len(measured), formal_samples=sum(len(r['samples']) for r in measured),
        quality_pass_samples=sum(r['quality_passes'] for r in measured),
        quality_failed_samples=sum(3-r['quality_passes'] for r in measured),
        complete=len(rows) == sum(len(j['config_ids']) for j in jobs), rows=rows,
        final_ratio_definition='raw FP32 bytes / complete final serialized packet bytes',
        stage_compression_ratio_mean_method='harmonic',
        stage_ratio_definition='harmonic mean n / sum(stored_i / raw_i) over accepted native stages, including final, excluding initialization and rejected candidates; per-repeat stage means are also combined harmonically',
        process_ratio_definition='sum(raw_i) / sum(stored_i); equals the harmonic stage mean when raw bytes are equal across stages',
        packet_sum_limit='stage and attempted packet sums are logical snapshot sizes, not transmission bytes or peak resident memory',
        time_definition='median of 3 formal simulate times; independent full-reference verification reported separately',
        fidelity_definition='raw H=1-abs(abs(overlap)^2-1), threshold .999; failed samples retained')
