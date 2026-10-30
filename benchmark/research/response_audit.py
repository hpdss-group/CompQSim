#!/usr/bin/env python3
"""Audit compensated retry and dual response without changing raw H acceptance.

Adapted from the frozen stage_norm audit; the original remains unchanged."""
from __future__ import annotations

import math
import statistics
import struct

LABELS = ('baseline98', 'retry98', 'dual98')
MODES = dict(baseline98=0, retry98=1, dual98=2)
USAGE = dict.fromkeys(LABELS,98)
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


def response_choice(raw, compensated, fallback):
    raw_valid = math.isfinite(raw) and raw > 0
    comp_valid = math.isfinite(compensated) and compensated > 0
    if comp_valid and (not raw_valid or
            (compensated > raw and (compensated-raw)/compensated > 1e-6)):
        return compensated, True
    return (raw if raw_valid else fallback), False


def retry_scale(angle, lower, upper, corrected, margin, gain_lower, gain_upper, delta):
    def feasible(local):
        return certificate(math.hypot(angle,local),lower+gain_lower,upper+gain_upper,delta,98)[0]
    if corrected <= margin or feasible(corrected) or not feasible(margin):
        return None
    sine = math.sin(corrected-margin)
    if not (sine > 0 and math.isfinite(sine)):
        return None
    lo, hi = 0., 1.
    for _ in range(48):
        mid = lo+(hi-lo)*.5
        local = math.asin(min(1.,max(0.,mid*sine)))+margin
        if feasible(local):
            lo = mid
        else:
            hi = mid
    return .98*lo


def audit_response(t, mode, stage, stages, angle, lower, upper, delta,
                   proposed, forced, expected_factor, audit):
    prefix = f"stage {stage} attempt {t['attempt']} response"
    audit.require(t.get('compensated_response_active',False) is bool(mode),
                  prefix+' mode activity mismatch')
    if not mode:
        return None
    for field in ('proposal_compensated','forced_compensated','compensated_retry',
                  'next_proposal_compensated','dynamic_response_compensated','compensated_quality_valid'):
        audit.require(isinstance(t.get(field),bool),prefix+' missing bool '+field)
    for field in ('retry_factor','raw_next_factor','compensated_next_factor'):
        audit.require(isinstance(t.get(field),(int,float)) and math.isfinite(t[field]) and t[field]>=0,
                      prefix+' invalid factor '+field)
    audit.require(t['proposal_compensated'] is (not t['exact'] and (proposed or forced)),
                  prefix+' proposal response was lost or invented')
    audit.require(t['forced_compensated'] is (not t['exact'] and forced),
                  prefix+' compensated retry obligation was lost')
    if expected_factor is not None:
        audit.close(t['factor'],expected_factor,prefix+' selected factor not used',rel=2e-13,absolute=0)
    raw_a, raw_l, raw_l2 = (t[k] for k in ('unscaled_angle','unscaled_log_norm','unscaled_relative_l2'))
    audit.require(all(math.isfinite(v) for v in (raw_a,raw_l,raw_l2)) and raw_a>=0 and raw_l2>=0,
                  prefix+' invalid measured raw quality')
    if t['exact']:
        audit.require(raw_a==raw_l==raw_l2==0 and not t['compensated_quality_valid'],
                      prefix+' exact fallback changed the state or gained a response')
    raw_pass = certificate(math.hypot(angle,raw_a),lower+raw_l,upper+raw_l,delta,98)[0]
    valid = t['compensated_quality_valid']
    comp_pass = False
    scale = None
    if valid:
        audit.require(not t['exact'],prefix+' exact fallback has a hypothetical gain')
        g, a, margin, lo, hi = (t[k] for k in ('compensated_gain','compensated_angle',
            'compensated_angle_roundoff','compensated_log_norm_lower','compensated_log_norm_upper'))
        audit.require(all(math.isfinite(v) for v in (g,a,margin,lo,hi)) and g>0 and g==f32(g) and margin>=0,
                      prefix+' invalid hypothetical correction')
        audit.close(g,math.exp(-raw_l/2),prefix+' hypothetical gain does not restore norm',rel=2**-23,absolute=0)
        audit.close(a,min(math.pi/2,raw_a+margin),prefix+' hypothetical direction lost roundoff')
        center = raw_l+2*math.log(g)
        audit.require(lo<=center+2e-14 and center<=hi+2e-14,prefix+' hypothetical norm endpoints')
        if g==1:
            audit.require(margin==0 and lo==hi==raw_l,prefix+' identity gain adds arithmetic')
        else:
            rho=math.sin(margin)
            audit.require(2**-24<=rho<.5,prefix+' missing FP32 hypothetical allowance')
            pad=16*math.ulp(1.)*(1+abs(raw_l)+2*abs(math.log(g)))
            audit.close(lo,center+2*math.log1p(-rho)-pad,prefix+' hypothetical lower endpoint')
            audit.close(hi,center+2*math.log1p(rho)+pad,prefix+' hypothetical upper endpoint')
        comp_pass=certificate(math.hypot(angle,a),lower+lo,upper+hi,delta,98)[0]
        if not t['accepted']:
            scale=retry_scale(angle,lower,upper,a,margin,lo,hi,delta)
        if t['norm_gain_active']:
            audit.close(t['reconstruction_gain'],g,prefix+' selected gain differs from predicted response',rel=0,absolute=0)
            for actual, expected in (('angle',a),('norm_gain_alpha_roundoff',margin),
                    ('norm_gain_log_norm_lower',lo),('norm_gain_log_norm_upper',hi)):
                audit.close(t[actual],expected,prefix+' selected correction mismatch '+actual)
    expected_gain = valid and (t['proposal_compensated'] or (not raw_pass and comp_pass))
    audit.require(t['norm_gain_active'] is expected_gain,prefix+' actual gain path differs from response choice')
    selected_pass = comp_pass if t['proposal_compensated'] or expected_gain else raw_pass
    audit.require(t['accepted'] is selected_pass,prefix+' selected response acceptance mismatch')
    dynamic_comp = not t['exact'] and (t['proposal_compensated'] or expected_gain or (not raw_pass and valid))
    audit.require(t['dynamic_response_compensated'] is dynamic_comp,prefix+' selected wrong feedback bank')
    if dynamic_comp and t.get('dynamic_model_valid'):
        audit.close(t['dynamic_predicted_log_norm'],0.,prefix+' projective bank invented norm drift',rel=0,absolute=0)
        audit.close(t['dynamic_norm_budget_error'],0.,prefix+' projective bank debited norm feedback',rel=0,absolute=0)
    if t['accepted']:
        audit.require(not t['compensated_retry'] and t['retry_factor']==0,prefix+' accepted trial performed retry')
        if stage==stages-1 or t['exact']:
            audit.require(t['raw_next_factor']==t['compensated_next_factor']==0 and not t['next_proposal_compensated'],
                          prefix+' terminal or exact trial proposed another response')
            return None
        if mode==1:
            audit.require(t['compensated_next_factor']==0,prefix+' mode1 enabled dual prediction')
        factor, comp = response_choice(t['raw_next_factor'],t['compensated_next_factor'],t['factor'])
        audit.require(t['next_proposal_compensated'] is comp,prefix+' chose wrong next response')
        return factor
    audit.require(t['raw_next_factor']==t['compensated_next_factor']==0 and not t['next_proposal_compensated'],
                  prefix+' rejected trial predicted a new stage')
    audit.require(t['retry_factor']>0 and t['retry_factor']<t['factor'],prefix+' rejected trial did not shrink')
    if t['compensated_retry']:
        audit.require(valid and scale is not None and not comp_pass and (not raw_pass or t['proposal_compensated']),
                      prefix+' invalid compensated retry')
        audit.close(t['retry_factor']/t['factor'],scale,prefix+' wrong compensated retry factor',rel=2e-10,absolute=2e-13)
    elif scale is not None and scale>0 and t['tau']*t['factor']*scale>=float.fromhex('0x1p-1022'):
        audit.require(False,prefix+' usable compensated retry was skipped')
    return t['retry_factor']


def audit_trials(trials, stages, label, raw_bytes, target, audit):
    usage = USAGE[label]
    mode = MODES[label]
    stage = attempt = 0
    angle = center = lower = upper = 0.0
    previous_gain = 1.0
    proposed = forced = False
    expected_factor = None
    accepted, rejected = [], []
    for index, t in enumerate(trials):
        prefix = f'trial {index}'
        audit.require(t['stage'] == stage and t['attempt'] == attempt,
                      prefix + ' chronology does not match stage/retry sequence')
        audit.require(t['search_probe'] == 0 and t['accepted'] is t['feasible'],
                      prefix + ' unexpected search or uncommitted feasible probe')
        delta = .99*(1-target)*((stage+1)/stages)
        next_factor = audit_response(t,mode,stage,stages,angle,lower,upper,delta,
                                    proposed,forced,expected_factor,audit)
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
            audit.require(not raw_pass or (mode and t.get('proposal_compensated')),
                          prefix + ' unforced rescue modified an already feasible raw candidate')
        else:
            audit.require(gain == 1, prefix + ' inactive compensation retained a gain')
        observed_energy = ((math.sin(max(0.0,t['compensated_angle']-t['compensated_angle_roundoff']))**2
            if t['compensated_quality_valid'] else 0.0)
            if mode and t.get('dynamic_response_compensated') else
            t['unscaled_relative_l2']**2 if mode else t['relative_l2']**2)
        if t.get('dynamic_model_valid'):
            audit.close(t['dynamic_observed_energy'], observed_energy,
                        prefix + ' lambda observed the wrong state quality')
        next_angle = math.hypot(angle, a)
        next_lower, next_upper = lower + low_increment, upper + high_increment
        delta = .99*(1-target)*((stage+1)/stages)
        feasible, bound_lower, bound_upper = certificate(next_angle, next_lower, next_upper, delta, usage)
        if mode and t['proposal_compensated'] and not t['compensated_quality_valid']:
            feasible=False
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
            proposed = bool(mode and t['next_proposal_compensated'])
            forced = False
        else:
            audit.require(not feasible and not t['exact'], prefix + ' rejected a feasible or exact candidate')
            rejected.append(dict(stage=stage, attempt=attempt,
                candidate_lower=bound_lower, candidate_upper=bound_upper,
                compensated=active, stored_bytes=t['stored_bytes']))
            attempt += 1
            forced = forced or bool(mode and t['compensated_retry'])
        expected_factor=next_factor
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
    audit.require(cfg.get('research_fidelity_compensated_response') == MODES[label],
                  'compensated response build setting mismatch')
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
            compensated_retries=sum(t.get('compensated_retry',False) for t in trials),
            compensated_proposal_trials=sum(t.get('proposal_compensated',False) for t in trials),
            forced_compensated_trials=sum(t.get('forced_compensated',False) for t in trials),
            next_compensated_selections=sum(t.get('next_proposal_compensated',False) for t in trials),
            retry_scales=[t['retry_factor']/t['factor'] for t in trials if t.get('retry_factor',0)>0],
            exact_fallbacks=sum(t['accepted'] and t['exact'] for t in trials),
            compensated_stages=sum(x['compensated'] for x in tr['accepted']),
            intermediate_compensated_stages=sum(x['compensated'] for x in tr['accepted'][:-1])))
        all_audits.append(tr)
    passed = all(s['H'] >= .999 for s in samples)
    audit.require((return_code == 0) == passed and
                  record['run']['status'] == ('success' if passed else 'accuracy_failed'),
                  'raw H and return status disagree')
    return dict(compensated_response_mode=MODES[label],angle_usage_percent=USAGE[label], angle_usage_strict=USAGE[label]<100,
        case=case['case'], family=case['family'], qubits=case['qubits'], label=label,
        stages=case['plan']['stages'], status='success' if passed else 'accuracy_failed',
        samples=samples, H_min=min(s['H'] for s in samples),
        median_wall_ms=statistics.median(s['wall_ms'] for s in samples),
        median_verification_ms=statistics.median(s['verification_wall_ms'] for s in samples),
        stored_bytes_mean=statistics.mean(s['stored_bytes'] for s in samples),
        compression_ratio=8*(1 << case['qubits'])/statistics.mean(s['stored_bytes'] for s in samples),
        trial_audits=all_audits, checks=audit.checks)
