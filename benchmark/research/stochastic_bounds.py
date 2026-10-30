#!/usr/bin/env python3
"""Ideal-model probability bounds for research; not a production certificate.

Assumptions: exact fixed unitary circuit, ideal componentwise independent SR,
step sizes chosen before each draw, and a deterministic pathwise proxy cap.
The formulas do not certify FP32 gates, finite-bit RNG, saturation, or selection
of a candidate after observing its errors. All arithmetic here is ordinary
binary64 evaluation of analytic formulas, not outward-rounded interval bounds.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


def _nonnegative(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _probability(value):
    value = float(value)
    if not 0 < value < 1:
        raise ValueError("failure probability must be strictly between zero and one")
    return value


def _dimension(value):
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError("real dimension must be a positive integer")
    return int(value)


def sr_proxy_budget(spacings):
    """Sum Delta_k**2/4; Delta is grid spacing, NOT nearest-rounding ABS.

For conditionally independent components with support width at most Delta_k,
Hoeffding gives E[exp(v.e_k)|past] <= exp(Delta_k**2 ||v||**2 / 8).
For adaptive spacings this observed sum alone is insufficient: a deterministic
cap must be enforced on every path before sampling each candidate.
"""
    terms = [0.25 * _nonnegative(s, "spacing") ** 2 for s in spacings]
    budget = math.fsum(terms)
    if not math.isfinite(budget):
        raise ValueError("proxy budget overflow")
    return budget


def hkz_radius_squared(real_dimension, proxy_budget, failure_probability):
    """HKZ Theorem 2.1, A=I and zero mean; returns a squared L2 radius."""
    d = _dimension(real_dimension)
    b = _nonnegative(proxy_budget, "proxy budget")
    t = -math.log(_probability(failure_probability))
    return b * (d + 2 * math.sqrt(d * t) + 2 * t)


def h_lower_bound(reference_norm_squared, output_norm_squared, error_radius_squared):
    """Bound this project's unnormalized H=1-| |<ref,out>|**2 - 1 |.

Uses actual N=||ref||**2, O=||out||**2 and ||out-ref||**2 <= R2.
No state normalization is performed. A probabilistic R2 makes this H bound
valid on that same probability event, not a deterministic guarantee.
"""
    n = _nonnegative(reference_norm_squared, "reference norm squared")
    o = _nonnegative(output_norm_squared, "output norm squared")
    r2 = _nonnegative(error_radius_squared, "error radius squared")
    minimum_r2 = (math.sqrt(n) - math.sqrt(o)) ** 2
    rounding_slack = 64 * math.ulp(max(1.0, n, o, r2))
    if r2 + rounding_slack < minimum_r2:
        raise ValueError("norms and radius describe no feasible pair of states")
    lower_g2 = max(0.0, (n + o - r2) / 2) ** 2
    upper_g2 = n * o
    return dict(lower_overlap_squared=lower_g2,
                upper_overlap_squared=upper_g2,
                h_lower=min(lower_g2, 2 - upper_g2))


def h_lower_bound_unit_reference(output_norm_squared, error_radius_squared):
    return h_lower_bound(1.0, output_norm_squared, error_radius_squared)


def power_of_two_not_above(value):
    """Choose a binary lattice no coarser than a positive numeric allowance."""
    value = _nonnegative(value, "spacing allowance")
    if value == 0:
        return 0.0
    _, exponent = math.frexp(value)
    return math.ldexp(1.0, exponent - 1)


def unit_reference_norm_aware_bound(real_dimension, proxy_budget,
                                    failure_probability):
    d = _dimension(real_dimension)
    b = _nonnegative(proxy_budget, "proxy budget")
    p = _probability(failure_probability)
    a = math.sqrt(2 * b * math.log(4 / p))
    r2 = hkz_radius_squared(d, b, p / 2)
    return dict(proxy_budget=b, radial_abs_bound=a, error_radius_squared=r2,
                output_norm_squared_lower=1 - 2 * a,
                output_norm_squared_upper=1 + 2 * a + r2,
                h_lower=1 - 2 * a - r2,
                failure_probability=p)


def unit_reference_norm_aware_budget(real_dimension, fidelity_target,
                                     failure_probability):
    """Sufficient ideal-model proxy cap for BOTH H and output norm.

Let a bound |Re<ref,E>| and R2 bound ||E||**2. Split failure probability
equally between the two-sided scalar sub-Gaussian bound and HKZ. On their
intersection, G2 >= 1-2a, and G2 <= O <= 1+2a+R2. Thus 2a+R2 <= delta
implies H >= 1-delta and |O-1| <= delta. This is our derivation from the
stated mgf assumptions, not a theorem about the existing PFPL implementation.
"""
    d = _dimension(real_dimension)
    p = _probability(failure_probability)
    target = float(fidelity_target)
    if not 0 < target < 1:
        raise ValueError("fidelity target must be strictly between zero and one")
    delta = 1 - target
    c = hkz_radius_squared(d, 1.0, p / 2)
    linear_coefficient = 2 * math.sqrt(2 * math.log(4 / p))
    # Solve c*x*x + linear_coefficient*x = delta for x=sqrt(B).
    # Rationalized form avoids cancellation at large d or small delta.
    sqrt_b = 2 * delta / (linear_coefficient +
                          math.sqrt(linear_coefficient ** 2 + 4 * c * delta))
    b = sqrt_b ** 2
    return unit_reference_norm_aware_bound(d, b, p)


def feasibility_rows(target=0.999, failure_probability=1e-6):
    """Budget arithmetic, not measured compression ratios or runtime."""
    rows = []
    for qubits in (12, 24):
        for stages in (8, 12):
            d = 2 * (1 << qubits)
            joint = unit_reference_norm_aware_budget(d, target, failure_probability)
            epsilon_sr = 2 * math.sqrt(joint["proxy_budget"] / stages)
            binary_spacing = power_of_two_not_above(epsilon_sr)
            binary_budget = sr_proxy_budget([binary_spacing] * stages)
            # With no norm/projection information, |G-1| <= ||E||. The
            # larger-overlap side dominates H: R <= sqrt(2-target)-1.
            delta = 1 - target
            radius_only_r = delta / (math.sqrt(1 + delta) + 1)
            radius_only_b = radius_only_r ** 2 / hkz_radius_squared(d, 1, failure_probability)
            epsilon_radius_only = 2 * math.sqrt(radius_only_b / stages)
            # Geometry-only allowance if O=1 were observed. SR does not ensure
            # this condition; normalization would change the stochastic model.
            conditional_r2 = 2 * delta / (1 + math.sqrt(target))
            conditional_b = conditional_r2 / hkz_radius_squared(d, 1, failure_probability)
            row = dict(qubits=qubits, real_dimension=d, stages=stages,
                       target=target, failure_probability=failure_probability,
                       status="IDEAL_MODEL_NUMERIC_FEASIBILITY_ONLY",
                       norm_aware=joint,
                       uniform_sr_spacing_and_abs=epsilon_sr,
                       uniform_sr_spacing_power_of_two_floor=binary_spacing,
                       power_of_two_floor_bound=unit_reference_norm_aware_bound(
                           d, binary_budget, failure_probability),
                       rn_spacing_at_same_abs=2 * epsilon_sr,
                       sr_grid_levels_ratio_vs_rn_at_same_abs=2,
                       approximate_extra_scalar_grid_bits_vs_rn_at_same_abs=1,
                       radius_only_uniform_sr_abs=epsilon_radius_only,
                       spacing_ratio_norm_aware_vs_radius_only=epsilon_sr / epsilon_radius_only,
                       expected_norm_squared_drift_upper=d * joint["proxy_budget"],
                       radial_cost_share=2 * joint["radial_abs_bound"] / delta,
                       radius_cost_share=joint["error_radius_squared"] / delta,
                       conditional_observed_O_equal_one_sr_abs=2 * math.sqrt(conditional_b / stages),
                       conditional_O_equal_one_status="CONDITIONAL_ONLY_NOT_ENFORCED",
                       measured_compression_ratio=None, measured_runtime=None)
            rows.append(row)
    return rows


def report():
    source = Path(__file__).resolve()
    return dict(
        schema="stochastic-theory-v1",
        status="IDEAL_MODEL_ONLY",
        implementation_status="NOT_CERTIFIED",
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        assumptions=[
            "Fixed exact unitary circuit and fixed compression checkpoints.",
            "Exact ideal SR with independent real-component draws conditional on the past.",
            "Every step spacing is chosen before drawing its rounding randomness.",
            "A fixed deterministic proxy cap B bounds every realized path.",
            "No overflow, saturation, sample-dependent rejection, or post-normalization.",
            "Probability is over ideal independent randomness, not an empirical circuit distribution.",
        ],
        adaptive_budget_proof=[
            "For fixed real v, exact suffix unitaries preserve ||v||.",
            "Conditional mgf <= exp(b_k ||v||^2/2), b_k=Delta_k^2/4, even when b_k is predictable.",
            "exp(v.E_k - ||v||^2 sum(b_j)/2) is a nonnegative supermartingale in final-state coordinates.",
            "A pathwise deterministic sum(b_j)<=B yields E exp(v.E_K)<=exp(B||v||^2/2).",
            "An observed final sum or an expected budget alone does not establish this fixed-B claim.",
        ],
        limitations={
            "fp32_gate_roundoff": "NOT_CERTIFIED: no outward-rounded gate-error radius is provided.",
            "finite_random_bits": "NOT_CERTIFIED: ideal conditional unbiasedness must be checked or bias separately bounded.",
            "postselection": "NOT_CERTIFIED: error-dependent accept/retry/exact-fallback can bias the accepted increment.",
            "shared_warp_randomness": "NOT_CERTIFIED: scalar marginal bounds do not imply an isotropic vector mgf bound.",
            "binary64_formulas": "Numerical evaluations, not interval-certified implementations.",
            "native_planner": "NOT_RUN: the model does not change or certify production checkpoint selection.",
            "production_pfpl": "NOT_RUN: no production compressor or controller was changed.",
            "comparison": "The radius-only allowance is an analytic yardstick, not the existing measured-angle/log-norm production controller or its achieved compression ratio.",
        },
        normalization_identity="If E[y|x]=x then E||y-x||^2=E||y||^2-||x||^2; exact per-draw norm preservation forces y=x almost surely.",
        nonunit_reference_bound="G2 in [max(0,(N+O-R2)/2)^2,N*O]; H >= min(lower,2-upper).",
        optional_gate_radius_note="Only if a separate pathwise deterministic gate/reference discrepancy radius D were proved may ||E_total|| <= sqrt(R2)+D be used; no such proof is supplied here.",
        sources=[
            dict(title="Stochastic Rounding and Its Probabilistic Backward Error Analysis",
                 url="https://epubs.siam.org/doi/abs/10.1137/20M1334796"),
            dict(title="A tail inequality for quadratic forms of subgaussian random vectors, Theorem 2.1",
                 url="https://www.cs.columbia.edu/~djhsu/papers/quadratic-ecp.pdf"),
            dict(title="Probabilistic error analysis of limited-precision stochastic rounding",
                 url="https://arxiv.org/abs/2408.03069"),
        ],
        feasibility=feasibility_rows(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path("build/research-stochastic/theory/bounds.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
