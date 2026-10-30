#!/usr/bin/env python3
"""Independent audit of saved stochastic research evidence; no simulator runs.

This script recomputes identities and summaries from recorded scalar moments.
It does not reconstruct unsaved vectors or independently remeasure overlaps.
Native SR bitwise repacking is an execution-time assertion, checked here against
its saved flag and exact agreement with matching CPU diagnostic trajectories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
ALLOWED = {
    'qaoa_regular3_n12_p2_s29': 'QAOA',
    'qft_exact_inverse_ghz_n12': 'QFT',
    'vqe_scaling_vqe_su2_n12_r3_s29': 'VQE_SU2',
    'vqe_scaling_vqe_real_amp_n12_r3_s29': 'VQE_RealAmp',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


class Audit:
    def __init__(self):
        self.counts = Counter()
        self.failures = []
        self.notes = []
        self.artifacts = {}

    def check(self, condition, category, context):
        self.counts[category] += 1
        if not condition:
            self.failures.append(dict(category=category, context=context))

    def close(self, actual, expected, category, context, rtol=2e-12, atol=1e-18):
        self.check(math.isfinite(actual) and math.isfinite(expected) and
                   math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol),
                   category, dict(where=context, actual=actual, expected=expected))

    def artifact(self, path):
        self.artifacts[str(path.relative_to(REPO))] = sha256(path)


def source_scope(audit, directory, manifest):
    audit.artifact(directory/'manifest.json')
    audit.artifact(directory/'summary.json')
    for path, expected in manifest['source_sha256'].items():
        source = REPO/path
        audit.check(source.is_file() and sha256(source) == expected, 'source_hash',
                    dict(run=directory.name, path=path, frozen=expected,
                         current=sha256(source) if source.is_file() else None))
    for case in manifest['cases']:
        audit.check(case['case'] in ALLOWED and case['family'] == ALLOWED.get(case['case'])
                    and case['qubits'] == 12, 'scope', case['case'])
        qasm = Path(case['qasm_path'])
        audit.check(qasm.is_file() and sha256(qasm) == case['qasm_sha256'],
                    'qasm_hash', case['case'])
    if 'helper' in manifest:
        helper = Path(manifest['helper'])
        audit.check(helper.is_file() and sha256(helper) == manifest['helper_sha256'],
                    'helper_hash', str(helper))


def audit_stages(audit, row, native=False):
    label = [row['case'], row.get('lane', 'fp32'), row.get('method', row.get('mode')),
             row['epsilon'], row.get('seed_words')]
    mode = row.get('method', row.get('mode'))
    trace = row['trace']
    audit.check(row['case'] in ALLOWED and row['family'] == ALLOWED.get(row['case'])
                and row['qubits'] == 12, 'scope', label)
    audit.check(len(trace) == row['stages'] == 12, 'stage_count', label)
    if not native:
        audit.check(row['retry_count'] == 0 and row['norm_correction'] is False,
                    'fixed_policy', label)
        audit.check(row['final'] == trace[-1], 'final_record', label)
    sum_angle = sum_angle2 = sum_log = sum_defect = sum_cross = sum_gate = previous = 0.
    for index, stage in enumerate(trace):
        where = label+[index]
        audit.check(stage['stage'] == index and stage['epsilon'] == row['epsilon'],
                    'fixed_policy', where)
        audit.check(all(math.isfinite(stage[k]) for k in ('H', 'G2', 'O', 'reference_norm'))
                    and stage['O'] > 0 and stage['reference_norm'] > 0, 'finite_norms', where)
        audit.check(stage['H'] == 1-abs(stage['G2']-1), 'raw_H_identity', where)
        audit.close(stage['normalized_F_diagnostic'],
                    stage['G2']/(stage['O']*stage['reference_norm']), 'normalized_F_diagnostic', where)
        before = stage['error_before_squared' if native else 'pre_error_l2_sq']
        defect = stage['defect_squared' if native else 'defect_l2_sq']
        after = stage['error_after_squared' if native else 'post_error_l2_sq']
        cross = stage['cross_term']
        gate = stage['gate_error_energy_change']
        scale = max(before+defect+abs(cross), 1e-300)
        audit.check(before >= 0 and defect >= 0 and after >= 0, 'nonnegative_energy', where)
        audit.close(after, before+defect+cross, 'local_energy_identity', where,
                    rtol=1e-11, atol=1e-11*scale)
        audit.close(gate, before-previous, 'gate_drift_separate', where, rtol=0, atol=0)
        saved_residual = stage['energy_identity_residual' if native else 'identity_residual']
        audit.close(saved_residual, after-(before+defect+cross), 'saved_local_residual', where,
                    rtol=0, atol=1e-26)
        cosine = stage['cross_cosine' if native else 'real_cosine']
        if before*defect == 0:
            audit.check(cosine is None, 'cross_cosine', where)
        else:
            audit.close(cosine, cross/(2*math.sqrt(before*defect)), 'cross_cosine', where)
            audit.check(abs(cosine) <= 1+1e-12, 'cross_cosine_range', where)
        alpha = stage['local_angle' if native else 'local_alpha']
        sum_angle += alpha
        sum_angle2 += alpha*alpha
        sum_log += stage['local_log_norm']
        sum_defect += defect
        sum_cross += cross
        sum_gate += gate
        for field, expected in [('sum_alpha', sum_angle), ('sum_alpha2', sum_angle2),
                                ('sum_log_norm', sum_log)]:
            audit.close(stage[field], expected, 'cumulative_scalar', where+[field])
        audit.close(after, sum_defect+sum_cross+sum_gate, 'cumulative_energy_identity', where,
                    rtol=1e-11, atol=1e-11*max(sum_defect+abs(sum_cross)+abs(sum_gate), 1e-300))
        if not native:
            audit.check(stage['gate_error_energy_delta'] == gate, 'gate_drift_alias', where)
            for field, expected in [('sum_defect_l2_sq', sum_defect), ('sum_cross_term', sum_cross),
                                    ('sum_gate_error_energy_change', sum_gate)]:
                audit.close(stage[field], expected, 'cumulative_scalar', where+[field])
            audit.close(stage['cumulative_identity_residual'], after-(sum_defect+sum_cross+sum_gate),
                        'saved_cumulative_residual', where, rtol=0, atol=1e-26)
        if mode == 'raw':
            audit.check(defect == cross == stage['local_log_norm'] == 0.,
                        'raw_baseline', where)
            # measure(x,x) forms a dot/n projection in FP64. Its residual can
            # retain roundoff although the directly measured defect is zero.
            audit.check(0 <= alpha <= 8*math.ulp(1.), 'raw_angle_roundoff', where)
        else:
            bound = row['epsilon']*(2 if mode == 'sr_same_grid' else 1)
            if native:
                audit.check(stage['original_input_abs_bound'] == bound and
                            stage['max_component_error'] <= bound, 'scalar_ABS', where)
                audit.check(sum(stage[k] for k in ('native_blocks', 'raw_blocks', 'zero_blocks')) == 1,
                            'one_AoS_block', where)
                audit.check(stage['serialized_bytes'] > 0, 'serialized_size', where)
                if mode.startswith('sr_'):
                    audit.check(stage['bitwise_lattice_pass'] is True, 'sr_exact_repacking', where)
                    grid = row['epsilon']*(2 if mode == 'sr_same_grid' else 1)
                    audit.check(stage['packing_epsilon'] == grid/2, 'packing_grid', where)
                else:
                    audit.check(mode == 'native_pfpl' and stage['packing_epsilon'] == row['epsilon'],
                                'native_baseline_distinct', where)
            else:
                q = stage['quantization_proxy']
                grid = row['epsilon']*(1 if mode == 'sr_same_abs' else 2)
                audit.check(q['nominal_scalar_abs_bound'] == bound and
                            q['actual_max_scalar_abs'] <= bound and q['grid'] == grid,
                            'scalar_ABS', where)
                if mode.startswith('sr_'):
                    audit.check(stage['ideal_conditional_cross_mean'] == 0 and
                                q['ideal_conditional_mean_is_zero'] is True,
                                'ideal_SR_labels', where)
                    audit.close(stage['ideal_expected_cross_std']**2,
                                stage['ideal_conditional_cross_variance'],
                                'ideal_SR_variance', where)
                    audit.check(stage['ideal_conditional_norm_increment_mean'] ==
                                q['ideal_conditional_defect_l2_sq'], 'ideal_norm_drift', where)
        previous = after
    if native:
        for field, expected in [('sum_defect_squared', sum_defect), ('sum_cross_term', sum_cross),
                                ('sum_gate_error_energy_change', sum_gate)]:
            audit.close(row[field], expected, 'native_totals', label+[field])
        audit.check(row['H'] == trace[-1]['H'] and row['H_pass'] == (row['H'] >= row['target']),
                    'native_final_H', label)
        audit.check(row['serialized_bytes'] == trace[-1]['serialized_bytes'] and
                    row['raw_state_bytes'] == 8*(1 << 12), 'final_packet_size', label)
        audit.close(row['compression_ratio'], row['raw_state_bytes']/row['serialized_bytes'],
                    'compression_ratio', label)
    return dict(final_error=previous, defect=sum_defect, cross=sum_cross, gate=sum_gate,
                cross_over_defect=(sum_cross/sum_defect if sum_defect else None))


def cpu_evidence(audit, directory):
    manifest, summary = read_json(directory/'manifest.json'), read_json(directory/'summary.json')
    source_scope(audit, directory, manifest)
    audit.check(summary['status'] == 'COMPLETE', 'completion', directory.name)
    if manifest['status'] == 'PLANNED':
        audit.notes.append(f'{directory.name}: manifest is an immutable plan; completion is recorded in summary.json')
    audit.check(manifest['native_planner'] is False and manifest['native_pfpl'] is False and
                manifest['layout'].startswith('AoS') and manifest['norm_normalization'] is False and
                manifest['adaptive_epsilon'] is False and manifest['retry'] is False,
                'cpu_scope_policy', directory.name)
    path = directory/'trajectories.jsonl'
    audit.artifact(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    audit.check(len(rows) == summary['trajectories'] == manifest['trajectories'],
                'trajectory_count', directory.name)
    expected = set()
    for case in manifest['cases']:
        case_index = list(ALLOWED).index(case['case'])
        for lane in manifest['lanes']:
            expected.add((case['case'], lane, 'raw', 0., ()))
            for epsilon in manifest['epsilons']:
                for method in manifest['methods']:
                    count = manifest['seeds_per_stochastic_point'] if method.startswith('sr_') else 1
                    for seed in range(count):
                        entropy = (manifest['seed_base'], case_index, ('fp32', 'fp64').index(lane),
                                   math.frexp(epsilon)[1]+1024,
                                   ('nearest', 'sr_same_grid', 'sr_same_abs').index(method), seed)
                        expected.add((case['case'], lane, method, epsilon,
                                      entropy if method.startswith('sr_') else ()))
    actual = [(r['case'], r['lane'], r['method'], r['epsilon'], tuple(r['seed_words'] or []))
              for r in rows]
    audit.check(len(set(actual)) == len(actual) and set(actual) == expected,
                'complete_seed_matrix', directory.name)
    hashes = {case['case']:case['qasm_sha256'] for case in manifest['cases']}
    for row in rows:
        audit.check(row['qasm_sha256'] == hashes.get(row['case']), 'row_qasm_identity', row['case'])
        row['_audit'] = audit_stages(audit, row)
    return rows


def native_evidence(audit, directory, cpu_rows):
    manifest, summary = read_json(directory/'manifest.json'), read_json(directory/'summary.json')
    source_scope(audit, directory, manifest)
    audit.check(manifest['status'] == summary['status'] == 'PASS' and
                not (directory/'failure.json').exists(), 'completion', directory.name)
    audit.check(manifest['no_BV'] and manifest['no_30bit'] and manifest['qubits'] == 12 and
                'AoS' in manifest['scope'] and 'no retries' in manifest['parameter_policy'] and
                'no norm correction' in manifest['parameter_policy'] and
                'no normalization' in manifest['H_scope'], 'native_scope_policy', directory.name)
    paths = sorted(p for p in directory.glob('*.json') if p.name not in ('manifest.json', 'summary.json'))
    rows = []
    summary_by_key = {(r['case'], r['mode'], r['epsilon'], r['seed']):r for r in summary['results']}
    hashes = {case['case']:case['qasm_sha256'] for case in manifest['cases']}
    cpu_by_key = {(r['case'], r['method'], r['epsilon'], tuple(r['seed_words'] or [])):r
                  for r in cpu_rows if r['lane'] == 'fp32'}
    equality_pairs = {'H':'H', 'O':'O', 'G2':'G2', 'reference_norm':'reference_norm',
                      'normalized_F_diagnostic':'normalized_F_diagnostic',
                      'cross_term':'cross_term', 'cross_cosine':'real_cosine',
                      'error_before_squared':'pre_error_l2_sq', 'defect_squared':'defect_l2_sq',
                      'error_after_squared':'post_error_l2_sq', 'local_angle':'local_alpha',
                      'sum_alpha':'sum_alpha', 'sum_alpha2':'sum_alpha2',
                      'sum_log_norm':'sum_log_norm', 'gate_error_energy_change':'gate_error_energy_change'}
    sr_matches = baseline_differences = 0
    for path in paths:
        audit.artifact(path)
        row = read_json(path)
        rows.append(row)
        audit.check(row['status'] == 'PASS' and row['qasm_sha256'] == hashes.get(row['case']),
                    'native_row_identity', path.name)
        row['_audit'] = audit_stages(audit, row, native=True)
        key = (row['case'], row['mode'], row['epsilon'], row['seed'])
        saved = summary_by_key.get(key)
        audit.check(saved is not None and all(row.get(k) == v for k,v in saved.items()),
                    'native_summary_identity', path.name)
        if row['mode'].startswith('sr_'):
            cpu = cpu_by_key.get((row['case'], row['mode'], row['epsilon'], tuple(row['seed_words'])))
            audit.check(cpu is not None, 'native_CPU_match_exists', path.name)
            if cpu is not None:
                sr_matches += 1
                for a, b in zip(row['trace'], cpu['trace']):
                    for native_key, cpu_key in equality_pairs.items():
                        audit.check(a[native_key] == b[cpu_key], 'native_CPU_exact_scalar_match',
                                    [path.name, a['stage'], native_key])
                    audit.check(a['frontend_quantizer'] == b['quantization_proxy'],
                                'native_CPU_quantizer_match', [path.name, a['stage']])
        else:
            nearest = cpu_by_key[(row['case'], 'nearest', row['epsilon'], ())]
            baseline_differences += any(a['H'] != b['H'] or a['cross_term'] != b['cross_term']
                                        for a,b in zip(row['trace'], nearest['trace']))
    audit.check(len(rows) == summary['trajectories'] == manifest['expected_trajectories'],
                'trajectory_count', directory.name)
    audit.check(sum(len(r['trace']) for r in rows) == summary['roundtrips'],
                'roundtrip_count', directory.name)
    audit.check(sum(r['H'] < .999 for r in rows) == summary['H_failures'],
                'native_H_failure_count', directory.name)
    audit.check(sr_matches == len(manifest['cases'])*len(manifest['epsilons'])*2*manifest['seeds'],
                'matched_SR_count', directory.name)
    audit.notes.append(f'{sr_matches} native SR trajectories match saved CPU scalar traces exactly; '
                       f'{baseline_differences} native baseline trajectories differ from CPU nearest proxy')
    return rows


def aggregate(rows, native=False):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['case'], row.get('lane', 'fp32'), row.get('method', row.get('mode')),
                row['epsilon'])].append(row)
    output = []
    for (case, lane, mode, epsilon), members in sorted(groups.items()):
        finals = [row['trace'][-1] for row in members]
        ratios = [row['_audit']['cross_over_defect'] for row in members
                  if row['_audit']['cross_over_defect'] is not None]
        item = dict(case=case, family=ALLOWED[case], lane=lane, mode=mode, epsilon=epsilon,
                    trajectories=len(members), H_mean=statistics.fmean(r['H'] for r in finals),
                    H_min=min(r['H'] for r in finals), H_max=max(r['H'] for r in finals),
                    H_all_pass=all(r['H'] >= .999 for r in finals),
                    normalized_F_mean_diagnostic=statistics.fmean(r['normalized_F_diagnostic'] for r in finals),
                    O_mean=statistics.fmean(r['O'] for r in finals),
                    mean_defect_energy=statistics.fmean(r['_audit']['defect'] for r in members),
                    mean_cross_energy=statistics.fmean(r['_audit']['cross'] for r in members),
                    mean_gate_energy_change=statistics.fmean(r['_audit']['gate'] for r in members),
                    cross_over_defect_mean=statistics.fmean(ratios) if ratios else None,
                    cross_over_defect_min=min(ratios) if ratios else None,
                    cross_over_defect_max=max(ratios) if ratios else None)
        if native:
            item.update(CR_arithmetic_mean=statistics.fmean(r['compression_ratio'] for r in members),
                        final_bytes_mean=statistics.fmean(r['serialized_bytes'] for r in members),
                        final_bytes_min=min(r['serialized_bytes'] for r in members),
                        final_bytes_max=max(r['serialized_bytes'] for r in members),
                        raw_state_bytes=8*(1 << 12),
                        component_encode_decode_ms_mean=statistics.fmean(r['encode_decode_ms'] for r in members),
                        cpu_frontend_ms_mean=statistics.fmean(r['cpu_frontend_ms'] for r in members))
        output.append(item)
    return output


def comparisons(native_groups):
    baseline = {(r['case'], r['epsilon']):r for r in native_groups if r['mode'] == 'native_pfpl'}
    output = []
    for sr in native_groups:
        if not sr['mode'].startswith('sr_'):
            continue
        epsilon = sr['epsilon']
        settings = ([(epsilon, 'same_grid', False), (2*epsilon, 'same_ABS', True)]
                    if sr['mode'] == 'sr_same_grid' else
                    [(epsilon, 'same_ABS', True), (epsilon/2, 'same_grid', False)])
        for baseline_epsilon, label, equal_abs in settings:
            base = baseline.get((sr['case'], baseline_epsilon))
            if base is None:
                continue
            both_pass = sr['H_all_pass'] and base['H_all_pass']
            output.append(dict(case=sr['case'], family=sr['family'], mode=sr['mode'],
                sr_epsilon=epsilon, native_epsilon=baseline_epsilon, comparison=label,
                same_scalar_ABS=equal_abs, same_lattice_spacing=(label == 'same_grid'),
                sr_scalar_ABS=epsilon*(2 if sr['mode'] == 'sr_same_grid' else 1),
                native_scalar_ABS=baseline_epsilon,
                baseline='real native PFPLraw; never the CPU nearest-grid proxy',
                H_min_sr=sr['H_min'], H_native=base['H_min'], both_all_H_pass=both_pass,
                equal_H_proven=False, target='all saved samples H >= 0.999',
                compression_claim_eligible=both_pass,
                bytes_reduction_percent=100*(1-sr['final_bytes_mean']/base['final_bytes_mean']),
                native_bytes=base['final_bytes_mean'], sr_bytes_mean=sr['final_bytes_mean'],
                native_CR=base['CR_arithmetic_mean'], sr_CR_mean=sr['CR_arithmetic_mean']))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=REPO/'build/research-stochastic')
    args = parser.parse_args()
    root = args.root.resolve()
    audit = Audit()
    audit.notes.append('Initial audit required Raw local angle to be bitwise zero; '
                       'nine FP32 Raw summaries had projection roundoff at most 1.666e-16. '
                       'The initial result is preserved as audit-initial-raw-angle.json. '
                       'Raw defect, cross term and log norm remain required to be exactly zero; '
                       'the separately computed angle allows eight FP64 ulps at one. '
                       'No measurement artifacts or experiment code were changed.')
    cpu32 = cpu_evidence(audit, root/'diagnostic-fp32-01')
    cpu64 = cpu_evidence(audit, root/'diagnostic-fp64-control-01')
    native = native_evidence(audit, root/'native-01', cpu32)
    native_groups = aggregate(native, native=True)
    comparison = dict(schema=1,
        scope='four real 12q circuits, twelve research cuts; one circuit per family, not family-wide performance',
        H_scope='raw unnormalized H; normalized F is diagnostic only',
        sampling_scope='16 CPU SR seeds; 4 native SR seeds; not a rare-event coverage claim',
        timing_scope='native component timing excludes CPU SR frontend, gates, pipe, transfers and references; no speed claim',
        compression_scope='native packet bytes include 21-byte block envelope and native 8-byte ABS metadata',
        equal_H_claim=False, CPU_fp32=aggregate(cpu32), CPU_fp64_control=aggregate(cpu64),
        native=native_groups, packet_comparisons=comparisons(native_groups))
    (root/'comparison.json').write_text(json.dumps(comparison, indent=2, allow_nan=False)+'\n')
    result = dict(schema=1, status='PASS' if not audit.failures else 'FAIL',
                  checks=sum(audit.counts.values()), check_categories=dict(audit.counts),
                  failures=audit.failures, notes=audit.notes,
                  CPU_fp32_trajectories=len(cpu32), CPU_fp64_trajectories=len(cpu64),
                  native_trajectories=len(native),
                  boundary='saved scalar identities, frozen file provenance and exact paired scalar traces; no remeasurement of unsaved states',
                  source_sha256=sha256(Path(__file__)), evidence_sha256=audit.artifacts,
                  comparison_sha256=sha256(root/'comparison.json'))
    (root/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(status=result['status'], checks=result['checks'],
                          failures=len(audit.failures), comparisons=len(comparison['packet_comparisons']))))
    if audit.failures:
        print(json.dumps(audit.failures[:8], indent=2))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
