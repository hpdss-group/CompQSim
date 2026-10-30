#!/usr/bin/env python3
"""Audit strict angle-usage trials without changing raw H acceptance.

Adapted from the frozen stage_norm audit; the original remains unchanged."""
from __future__ import annotations

import math
import statistics
import struct

LABELS = ('rescue99', 'rescue100', 'rescue98')
USAGE = dict(rescue100=100, rescue99=99, rescue98=98)
RSS = 'square_sum_research_no_guarantee'


class Audit:
    def __init__(self, context):
        self.context = context
        self.checks = 0

    def require(self, condition, message):
        self.checks += 1
        if not condition:
            raise ValueError(self.context + ': ' + message)

    def close(self, actual, expected, message, rel=5e-11, absolute=2e-14):
        self.require(isinstance(actual, (float, int)) and math.isfinite(actual) and
                     math.isfinite(expected) and math.isclose(actual, expected,
                     rel_tol=rel, abs_tol=absolute), f'{message}: {actual!r} != {expected!r}')


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def certificate(angle, lower, upper, delta, usage):
    charged_angle = angle / (usage / 100)
    if charged_angle >= math.pi / 2:
        return False, 0.0, math.exp(upper)
    lower_log = lower + 2 * math.log(math.cos(charged_angle))
    floor = math.log1p(-delta)
    lower_pass = lower_log >= floor if usage == 100 or delta == 0 else lower_log > floor
    return lower_pass and upper <= math.log1p(delta), math.exp(lower_log), math.exp(upper)


def audit_verification(ver, audit):
    audit.require(ver['mode'] == 'ref-h' and ver['ran'] and ver['evaluated'] and
                  ver['criterion'] == 'H only; no normalized fidelity or norm threshold' and
                  math.isfinite(ver['H']), 'full raw H verification missing')
    for field in ('norm', 'ref_norm', 'overlap_abs', 'phase'):
        audit.require(isinstance(ver.get(field), (float, int)) and math.isfinite(ver[field]),
                      'missing finite raw norm/overlap diagnostic: '+field)
    audit.require(ver['norm'] > 0 and ver['ref_norm'] > 0 and ver['overlap_abs'] >= 0,
                  'invalid raw norm/overlap diagnostic')
    audit.require(ver['overlap_abs'] <= ver['norm']*ver['ref_norm']+2e-12,
                  'overlap exceeds Cauchy bound')
    audit.close(ver['H'], 1-abs(ver['overlap_abs']**2-1), 'H was normalized or changed',
                rel=0, absolute=2e-14)


def audit_trials(trials, stages, label, raw_bytes, target, audit):
    usage = USAGE[label]
    stage = attempt = 0
    angle = center = lower = upper = 0.0
    previous_gain = 1.0
    accepted, rejected = [], []
    for index, t in enumerate(trials):
        prefix = f'trial {index}'
        audit.require(t['stage'] == stage and t['attempt'] == attempt,
                      prefix + ' chronology does not match stage/retry sequence')
        audit.require(t['search_probe'] == 0 and t['accepted'] is t['feasible'],
                      prefix + ' unexpected search or uncommitted feasible probe')
        audit.require(t['raw_bytes'] == raw_bytes and t['stored_bytes'] > 0,
                      prefix + ' invalid FP32 storage accounting')
        active = t.get('norm_gain_active', t['terminal_norm_gain_active'])
        gain = t['reconstruction_gain']
        audit.require(isinstance(active, bool) and gain > 0 and math.isfinite(gain) and gain == f32(gain),
                      prefix + ' invalid FP32 gain')
        audit.require(t['state_metadata_bytes'] == (0 if gain == 1 else 4),
                      prefix + ' expected one whole-state gain descriptor')
        audit.require('input_reconstruction_gain' in t,
                      prefix + ' missing intermediate gain diagnostic')
        audit.close(t['input_reconstruction_gain'], previous_gain,
                    prefix + ' next stage did not consume the accepted gain', rel=0, absolute=0)
        a, l = t['angle'], t['log_norm']
        audit.require(math.isfinite(a) and 0 <= a < math.pi/2 and math.isfinite(l),
                      prefix + ' invalid quality')
        low_increment = high_increment = l
        if active:
            audit.require(not t['exact'], prefix + ' exact fallback must not be rescaled')
            raw_a, raw_l, raw_l2 = (t[k] for k in
                ('unscaled_angle', 'unscaled_log_norm', 'unscaled_relative_l2'))
            audit.close(gain, math.exp(-raw_l/2), prefix + ' gain does not restore measured norm',
                        rel=2**-23, absolute=0)
            audit.close(l, raw_l + 2*math.log(gain), prefix + ' rounded gain center')
            low_increment, high_increment = t['norm_gain_log_norm_lower'], t['norm_gain_log_norm_upper']
            margin = t['norm_gain_alpha_roundoff']
            audit.require(low_increment <= l <= high_increment and margin >= 0,
                          prefix + ' multiplication interval does not enclose center')
            audit.close(a, min(math.pi/2, raw_a+margin), prefix + ' multiplication angle allowance')
            if gain == 1:
                audit.require(margin == 0 and low_increment == high_increment == raw_l,
                              prefix + ' identity gain must skip arithmetic')
            else:
                rho = math.sin(margin)
                audit.require(2**-24 <= rho < .5, prefix + ' missing FP32 rounding allowance')
                pad = 16 * math.ulp(1.0) * (1 + abs(raw_l) + 2*abs(math.log(gain)))
                audit.close(low_increment, l + 2*math.log1p(-rho)-pad,
                            prefix + ' lower FP32 endpoint')
                audit.close(high_increment, l + 2*math.log1p(rho)+pad,
                            prefix + ' upper FP32 endpoint')
            audit.require(t['norm_gain_relative_l2_upper'] >= t['relative_l2'] >= 0,
                          prefix + ' invalid corrected L2 upper bound')
            raw_next_angle = math.hypot(angle, raw_a)
            delta = .99*(1-target)*((stage+1)/stages)
            raw_pass, _, _ = certificate(raw_next_angle, lower+raw_l, upper+raw_l, delta, usage)
            audit.require(not raw_pass, prefix + ' rescue modified an already feasible raw candidate')
        else:
            audit.require(gain == 1, prefix + ' inactive compensation retained a gain')
        observed_energy = t['relative_l2']**2
        if t.get('dynamic_model_valid'):
            audit.close(t['dynamic_observed_energy'], observed_energy,
                        prefix + ' lambda observed the wrong state quality')
        next_angle = math.hypot(angle, a)
        next_lower, next_upper = lower + low_increment, upper + high_increment
        delta = .99*(1-target)*((stage+1)/stages)
        feasible, bound_lower, bound_upper = certificate(next_angle, next_lower, next_upper, delta, usage)
        if t['accepted']:
            audit.require(feasible, prefix + ' accepted outside cumulative interval')
            angle, center = next_angle, center+l
            lower, upper = next_lower, next_upper
            previous_gain = gain
            available_angle = math.acos(min(1.0, math.exp((math.log1p(-delta)-lower)/2)))
            accepted.append(dict(stage=stage, attempt=attempt, gain=gain,
                compensated=active, stored_bytes=t['stored_bytes'],
                cumulative_angle=angle, cumulative_log_norm_center=center,
                cumulative_log_norm_lower=lower, cumulative_log_norm_upper=upper,
                norm_adjusted_angle_limit=available_angle,
                angle_usage_fraction=angle/available_angle if available_angle else 0.0))
            stage += 1
            attempt = 0
        else:
            audit.require(not feasible and not t['exact'], prefix + ' rejected a feasible or exact candidate')
            rejected.append(dict(stage=stage, attempt=attempt,
                candidate_lower=bound_lower, candidate_upper=bound_upper,
                compensated=active, stored_bytes=t['stored_bytes']))
            attempt += 1
        _, expected_lower, expected_upper = certificate(angle, lower, upper, delta, usage)
        audit.close(t['certificate_lower'], expected_lower,
                    prefix + ' rejection debited ledger or acceptance omitted interval')
        audit.close(t['certificate_upper'], expected_upper,
                    prefix + ' cumulative upper interval mismatch')
        audit.close(t['cumulative_log_norm_lower'], lower, prefix + ' lower ledger was reset')
        audit.close(t['cumulative_log_norm_upper'], upper, prefix + ' upper ledger was reset')
    audit.require(stage == stages and len(accepted) == stages,
                  'one committed candidate required per native stage')
    return dict(accepted=accepted, rejected=rejected)


def audit_record(record, label, case, return_code):
    audit = Audit(case['case'] + '.' + label)
    audit.require(label in LABELS and return_code in (0, 3), 'unexpected arm or exit code')
    cfg = record['config']
    expected = dict(mode='blocked', codec='pfpl_raw', error_control='fidelity',
        fidelity_target=.999, fidelity_search='baseline', fidelity_proposal='abs',
        fidelity_layout='interleaved', fidelity_predictor='calibrated',
        fidelity_abs_error_bound=.001 * 2**(-case['qubits']/2), warmup=1, repeats=3,
        verify_mode='ref-h', h_min=.999, requested_block_qubits=0, requested_group_qubits=0,
        block_qubits=case['plan']['block_qubits'], group_qubits=case['plan']['group_qubits'],
        fidelity_accumulation=RSS, research_fidelity_interpolation='log_abs',
        research_fidelity_dynamic_lambda='terminal_budget_feedback_v3',
        research_fidelity_parameter_search='budget_local_bracket')
    audit.require(all(cfg.get(k) == v for k, v in expected.items()), 'configuration or planner changed')
    audit.require(cfg.get('research_fidelity_stage_norm_gain', 'off') ==
                  'rescue', 'stage gain policy mismatch')
    audit.require(cfg.get('research_fidelity_angle_usage_percent') == USAGE[label] and
                  cfg.get('research_fidelity_angle_usage_strict') is (USAGE[label] < 100),
                  'angle usage setting mismatch')
    audit.require(record['source']['qasm_sha256'] == case['qasm_sha256'] and
                  record['source']['reference_sha256'] == case['reference_sha256'], 'source identity mismatch')
    audit.require(record['circuit']['num_qubits'] == case['qubits'] and
                  record['circuit']['num_ops'] == case['plan']['num_ops'], 'circuit identity mismatch')
    audit.require(record['session']['ranks'] == 1, 'single-rank experiment required')
    reps = record['timing']['reps']
    audit.require([r['rep'] for r in reps] == [0, 1, 2], 'three formal repetitions required')
    samples, all_audits = [], []
    blocks = 1 << (case['qubits']-case['plan']['block_qubits'])
    for rep in reps:
        st, ver = rep['storage'], rep['verification']
        audit.require(st['raw_state_bytes'] == 8*(1 << case['qubits']) and st['block_count'] == blocks,
                      'FP32 complete-state accounting mismatch')
        audit.require(st['planar_blocks'] == 0 and st['interleaved_blocks']+st['raw_blocks']+st['zero_blocks'] == blocks,
                      'AoS block accounting mismatch')
        audit.require(st['serialized_state_bytes'] == st['payload_bytes']+21*blocks+
                      8*st['interleaved_blocks']+st['state_metadata_bytes'], 'incomplete packet bytes')
        audit.require(st['state_metadata_bytes'] == (0 if st['reconstruction_gain'] == 1 else 4),
                      'whole-state gain metadata mismatch')
        audit_verification(ver,audit)
        trials = rep['compression_trials']
        tr = audit_trials(trials, case['plan']['stages'], label, st['raw_state_bytes'], .999, audit)
        audit.require(tr['accepted'][-1]['stored_bytes'] == st['serialized_state_bytes'],
                      'final trial differs from final packet')
        audit.close(tr['accepted'][-1]['gain'], st['reconstruction_gain'], 'final gain mismatch', rel=0, absolute=0)
        work = rep['codec_work']
        audit.require(work['rejected_trials'] == len(tr['rejected']), 'retry counter mismatch')
        samples.append(dict(rep=rep['rep'], wall_ms=rep['wall_ms'], verification_wall_ms=ver['wall_ms'],
            H=ver['H'], norm=ver['norm'], ref_norm=ver['ref_norm'],
            overlap_abs=ver['overlap_abs'], phase=ver['phase'],
            norm_squared_bias=ver['norm']**2-1, stored_bytes=st['serialized_state_bytes'], payload_bytes=st['payload_bytes'],
            gain=st['reconstruction_gain'], codec_work=work,
            final_angle_usage_fraction=tr['accepted'][-1]['angle_usage_fraction'],
            maximum_stage_angle_usage_fraction=max(x['angle_usage_fraction'] for x in tr['accepted']),
            compensated_stages=sum(x['compensated'] for x in tr['accepted']),
            intermediate_compensated_stages=sum(x['compensated'] for x in tr['accepted'][:-1])))
        all_audits.append(tr)
    passed = all(s['H'] >= .999 for s in samples)
    audit.require((return_code == 0) == passed and
                  record['run']['status'] == ('success' if passed else 'accuracy_failed'),
                  'raw H and return status disagree')
    return dict(angle_usage_percent=USAGE[label], angle_usage_strict=USAGE[label]<100,
        case=case['case'], family=case['family'], qubits=case['qubits'], label=label,
        stages=case['plan']['stages'], status='success' if passed else 'accuracy_failed',
        samples=samples, H_min=min(s['H'] for s in samples),
        median_wall_ms=statistics.median(s['wall_ms'] for s in samples),
        median_verification_ms=statistics.median(s['verification_wall_ms'] for s in samples),
        stored_bytes_mean=statistics.mean(s['stored_bytes'] for s in samples),
        compression_ratio=8*(1 << case['qubits'])/statistics.mean(s['stored_bytes'] for s in samples),
        trial_audits=all_audits, checks=audit.checks)
