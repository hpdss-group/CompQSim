#!/usr/bin/env python3
"""Read-only analysis of saved error-direction evidence, not a controller.

Native rows use real PFPLraw with offline FP64 references and research cuts.
The larger corpus uses the older nearest-grid proxy. Neither population is a
random sample establishing a rare-event probability for arbitrary circuits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


REPO = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freedman_upper(variance_cap, increment_upper_cap, failure_probability):
    """Invert exp[-t^2/(2(v+b*t/3))] with deterministic v,b caps.

For X_k=C_k-E[C_k|F_{k-1}], X_k<=b a.s. and predictable variance
W_k=sum E[X_j^2|F_{j-1}]<=v, Freedman bounds the probability of EVER
crossing this threshold before that cap. This is not valid with a retrospectively
chosen v or with an empirical variance substituted without a separate theorem.
"""
    v, b, p = float(variance_cap), float(increment_upper_cap), float(failure_probability)
    if not (math.isfinite(v) and math.isfinite(b) and v >= 0 and b >= 0 and 0 < p < 1):
        raise ValueError('finite nonnegative caps and probability in (0,1) required')
    ell = -math.log(p)
    linear = b*ell/3
    return linear+math.sqrt(2*v*ell+linear*linear)


def angle_observation(row, stage):
    q, a, theta = stage['sum_alpha2'], stage['sum_alpha'], stage['effective_angle']
    if q <= 1e-20:
        return None
    denominator = max(0., a*a-q)
    o = stage['O']
    n = stage.get('reference_norm', 1.)
    # Isolate the angular approximation using observed full-state norms. This
    # is an offline diagnostic, not something the production controller knows.
    estimated_h_lower = min(n*o*math.cos(min(math.pi/2, math.sqrt(q)))**2, 2-n*o)
    return dict(case=row['case'], family=row['family'], stage=stage['stage'],
                stages=row['stages'], epsilon=stage['epsilon'],
                angle_squared_ratio=theta*theta/q,
                effective_projective_rho=((theta*theta-q)/denominator
                                          if denominator > 1e-20 else None),
                squared_angle=theta*theta, sum_alpha2=q,
                H=stage['H'], square_sum_H_lower_with_oracle_norms=estimated_h_lower,
                H_bound_overstatement=estimated_h_lower-stage['H'])


def describe(values):
    values = list(values)
    return dict(count=len(values), minimum=min(values), median=statistics.median(values),
                maximum=max(values), mean=statistics.mean(values)) if values else dict(count=0)


def angle_summary(rows):
    all_stages = [value for row in rows for stage in row['trace']
                  if (value := angle_observation(row, stage)) is not None]
    final = [value for row in rows
             if (value := angle_observation(row, row['trace'][-1])) is not None]
    result = dict(trajectories=len(rows), distinct_circuits=len({r['case'] for r in rows}),
                  recorded_stages=sum(len(r['trace']) for r in rows),
                  ratio_minimum_denominator=1e-20)
    for name, observations in [('all_prefixes', all_stages), ('final', final)]:
        ratios = [s['angle_squared_ratio'] for s in observations]
        result[name] = dict(
            angle_squared_ratio=describe(ratios),
            ratio_above_one_count=sum(r > 1+1e-8 for r in ratios),
            effective_projective_rho=describe(s['effective_projective_rho'] for s in observations
                                              if s['effective_projective_rho'] is not None),
            maximum_H_bound_overstatement=max(s['H_bound_overstatement'] for s in observations),
            observed_H_failures=sum(s['H'] < .999 for s in observations),
            would_report_H_target_while_actual_fails=sum(
                s['square_sum_H_lower_with_oracle_norms'] >= .999 and s['H'] < .999
                for s in observations),
            worst_cases=sorted(observations, key=lambda s:s['angle_squared_ratio'], reverse=True)[:5],
            retrospective_energy_margin_sweep=[dict(
                squared_angle_multiplier=kappa,
                undercovered_prefixes=sum(r > kappa+1e-8 for r in ratios),
                observations=len(ratios),
                calibrated_probability=None)
                for kappa in [1., 1.05, 1.1, 1.25, 1.5, 2.]],
        )
    return result


def native_energy_summary(rows):
    stages = [s for row in rows for s in row['trace']]
    finals = [dict(case=r['case'], epsilon=r['epsilon'],
                   final_energy_over_sum_local_energy=r['final_error_over_defect_energy'],
                   cross_over_sum_local_energy=r['cross_over_defect_energy'],
                   gate_drift_over_sum_local_energy=r['sum_gate_error_energy_change']/r['sum_defect_squared'])
              for r in rows if r['sum_defect_squared'] > 0]
    # Recheck identities independently from the original diagnostics.
    for row in rows:
        local = math.fsum(s['defect_squared'] for s in row['trace'])
        cross = math.fsum(s['cross_term'] for s in row['trace'])
        gate = math.fsum(s['gate_error_energy_change'] for s in row['trace'])
        total = row['trace'][-1]['error_after_squared']
        if not math.isclose(total, local+cross+gate, rel_tol=2e-12, abs_tol=1e-20):
            raise AssertionError('saved energy accounting does not close')
    return dict(
        final_energy_ratio=describe(r['final_energy_over_sum_local_energy'] for r in finals),
        final_cross_ratio=describe(r['cross_over_sum_local_energy'] for r in finals),
        final_gate_drift_ratio=describe(r['gate_drift_over_sum_local_energy'] for r in finals),
        positive_cross_count=sum(s['cross_term'] > 0 for s in stages),
        negative_cross_count=sum(s['cross_term'] < 0 for s in stages),
        zero_cross_count=sum(s['cross_term'] == 0 for s in stages),
        stage_cross_cosine=describe(s['cross_cosine'] for s in stages
                                   if s['cross_cosine'] is not None),
        records=finals,
        meaning='Cumulative cross terms use the propagated old error. Gate-rounding energy change is separately accounted for.',
    )


def theory():
    # A few independent algebraic checks. They are not probability coverage tests.
    for v, b, p in [(1., 0., .05), (2., .5, 1e-6), (0., .25, .01)]:
        t = freedman_upper(v, b, p)
        exponent = t*t/(2*(v+b*t/3))
        assert math.isclose(exponent, -math.log(p), rel_tol=2e-15)
    return dict(
        status='CONDITIONAL_THEORY_NOT_A_PFPL_CERTIFICATE',
        exact_energy_identity='||E_k||^2 = ||E_{k-1}||^2 + ||e_k||^2 + C_k under exact unitary gates; C_k=2 Re<U_k E_{k-1},e_k>',
        fp32_note='FP32/reference discrepancies add the separately observed gate-error-energy changes in these offline records; a production guarantee needs their own bound.',
        projective_note='alpha is the angle after removing local complex scale. sum(alpha^2) is not sum(||e||^2), and Euclidean cross-term bounds cannot be substituted into the angular certificate without a separate geometric argument.',
        definition='mu_k=E[C_k|F_{k-1}], X_k=C_k-mu_k, W_k=sum E[X_j^2|F_{j-1}]',
        assumptions=['A specified probability space and filtration.',
                     'Known conditional drift or an upper bound on its cumulative sum.',
                     'X_k <= b almost surely with a fixed deterministic b.',
                     'A fixed predictable-variance cap v, or a proved time-uniform variance boundary.'],
        correction='sum C_k <= sum mu_k + b*log(1/p)/3 + sqrt(2*v*log(1/p)+(b*log(1/p)/3)^2)',
        guarantee='Probability of any crossing before W_k exceeds v is at most p. Adaptive timing is allowed under the stated martingale assumptions; arbitrary fitted mu/v or retrospective cap selection is not.',
        current_observability={
            'online_available':['local quality moments and local error energy','local alpha','log norm drift','stage progress','ABS parameter'],
            'offline_only_in_this_analysis':['true accumulated error vector','C_k and true angle to reference','conditional drift/variance estimates from a declared circuit ensemble'],
            'not_observed_from_current_ledger':['actual C_k','a distribution-free conditional variance guarantee for deterministic PFPL'],
        },
        deterministic_pfpl_probability='For a fixed circuit and deterministic quantizer there is no fresh rounding randomness. A distribution over future circuits could define an ensemble-level guarantee, but it must be declared and validated; repeated identical runs are not independent statistical evidence.',
        sample_warning='The 12 native tolerance/circuit points contain four circuits. The 144 proxy trajectories contain 24 circuits with repeated cuts/tolerances. Neither count is independent validation for rare events.',
        conformal_example='With exchangeable independent circuit-level scores, split-conformal calibration with m circuits cannot produce a finite upper quantile for p<1/(m+1) using only order statistics. m=24 gives a 4% minimum nontrivial tail level; these saved hand-selected circuits have not been shown exchangeable.',
        recommended_next_steps=['Run the requested pure square-sum variant first, preserving norm accounting and independently checking final H.',
                                'Log sum alpha, sum alpha^2, per-stage norm ledger and retries; actual direction labels require an offline reference.',
                                'If a margin experiment is subsequently warranted, multiply squared angular budget by predeclared kappa values (for example 1,1.25,1.5), and label them empirical sensitivity checks rather than probabilities.',
                                'Use independent circuit-level heldout sets for any fitted correction; do not treat all stages or repeated epsilons as independent samples.'],
        sources=[dict(title='Tropp, Freedman inequality for matrix martingales, scalar Theorem 1.1',
                      url='https://arxiv.org/pdf/1101.3039'),
                 dict(title='Howard et al., Time-uniform, nonparametric, nonasymptotic confidence sequences',
                      url='https://arxiv.org/abs/1810.08240')],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=REPO/'build/research-square-sum/correlation.json')
    args = parser.parse_args()
    native_dir = REPO/'build/research-stochastic/native-01'
    native_paths = sorted(native_dir.glob('*.native_pfpl.*.json'))
    native = [json.loads(p.read_text()) for p in native_paths]
    proxy_path = REPO/'build/research-directions/direction4/attempt-no-bv-01/training-trajectories.json'
    proxy = json.loads(proxy_path.read_text())
    if len(native) != 12 or len(proxy) != 144:
        raise AssertionError('unexpected frozen input cardinality')
    for row in native+proxy:
        if row['qubits'] != 12 or row['family'] == 'BV' or 'bv_' in row['case']:
            raise AssertionError('out-of-scope circuit')
    report = dict(schema=1, status='PASS', production_changed=False,
                  new_device_runs=False,
                  scope='Read-only analysis of frozen 12q research-cut evidence, not production planner results.',
                  native_pfpl=dict(angle=angle_summary(native), energy=native_energy_summary(native)),
                  nearest_proxy=dict(angle=angle_summary(proxy),
                                     true_cross_terms_available=False,
                                     meaning='Only angles/norms were saved for this larger corpus; no invented cross-term measurements.'),
                  theory=theory(),
                  source_sha256=digest(__file__),
                  input_sha256={str(p.relative_to(REPO)):digest(p) for p in native_paths+[proxy_path]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError('do not overwrite a prior correlation analysis')
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ['status','production_changed','new_device_runs']}))
    print(args.out)


if __name__ == '__main__':
    main()
