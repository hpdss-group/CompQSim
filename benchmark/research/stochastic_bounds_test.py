#!/usr/bin/env python3
"""Small independent enumeration/geometry checks of the research theory."""

import itertools
import math
import unittest

import stochastic_bounds as bounds


def sr_outcomes(x, spacing):
    low = math.floor(x / spacing) * spacing
    probability_up = (x - low) / spacing
    return [(low, 1 - probability_up), (low + spacing, probability_up)]


class StochasticBoundsTests(unittest.TestCase):
    def test_single_sr_is_unbiased_but_has_more_than_rn_abs(self):
        choices = sr_outcomes(0.25, 1.0)
        mean_error = sum((y - 0.25) * p for y, p in choices)
        variance = sum((y - 0.25) ** 2 * p for y, p in choices)
        self.assertEqual(mean_error, 0)
        self.assertEqual(variance, 3 / 16)
        self.assertGreater(max(abs(y - 0.25) for y, p in choices), 0.5)
        self.assertEqual(bounds.sr_proxy_budget([1]), 0.25)

    def test_predictable_adaptive_step_tree_after_hadamard(self):
        # The second step is picked from the first rounded state, before the
        # second draw. Enumerate all paths and propagate through a real unitary.
        s = 1 / math.sqrt(2)
        x = (0.25, 0.75)
        exact_final = (s * (x[0] + x[1]), s * (x[0] - x[1]))
        paths = []
        for (q0, p0), (q1, p1) in itertools.product(sr_outcomes(x[0], 1),
                                                  sr_outcomes(x[1], 1)):
            spacing2 = 0.5 if q0 == 0 else 0.25
            intermediate = (s * (q0 + q1), s * (q0 - q1))
            for (z0, p2), (z1, p3) in itertools.product(
                    sr_outcomes(intermediate[0], spacing2),
                    sr_outcomes(intermediate[1], spacing2)):
                paths.append((p0 * p1 * p2 * p3,
                              (z0 - exact_final[0], z1 - exact_final[1]),
                              bounds.sr_proxy_budget([1, spacing2])))
        cap = 5 / 16
        self.assertAlmostEqual(sum(p for p, _, _ in paths), 1)
        self.assertTrue(all(b <= cap for _, _, b in paths))
        for coordinate in (0, 1):
            self.assertAlmostEqual(sum(p * e[coordinate] for p, e, _ in paths), 0)
        for direction in ((1, 0), (s, s), (-0.3, 0.7)):
            for lam in (-4, -1, 1, 4):
                mgf = sum(p * math.exp(lam * sum(a * b for a, b in zip(direction, e)))
                          for p, e, _ in paths)
                upper = math.exp(cap * lam ** 2 * sum(v * v for v in direction) / 2)
                self.assertLessEqual(mgf, upper + 2e-15)

    def test_shared_random_bit_breaks_isotropic_vector_proxy(self):
        # Four marginal +/-1/2 errors share one bit. Along (1,1,1,1)/2
        # their projection is +/-1, not a variance-proxy-1/4 variable.
        lam = 0.5
        actual_mgf = math.cosh(lam)
        falsely_independent_bound = math.exp(bounds.sr_proxy_budget([1]) * lam ** 2 / 2)
        self.assertGreater(actual_mgf, falsely_independent_bound)

    def test_error_dependent_exact_fallback_introduces_bias(self):
        # SR(1/4) -> 0 with p=3/4 or 1 with p=1/4. Accept only the
        # negative defect, otherwise fall back exactly: the mean is not zero.
        mean = sum(p * (y - 0.25 if y < 0.25 else 0)
                   for y, p in sr_outcomes(0.25, 1))
        self.assertEqual(mean, -3 / 16)

    def test_unbiasedness_and_exact_norm_preservation_are_incompatible(self):
        x = 0.25
        choices = sr_outcomes(x, 1)
        defect_energy = sum(p * (y - x) ** 2 for y, p in choices)
        norm_drift = sum(p * y ** 2 for y, p in choices) - x ** 2
        self.assertEqual(defect_energy, norm_drift)
        self.assertGreater(norm_drift, 0)

    def test_h_geometry_general_reference_and_complex_outputs(self):
        # Includes a nonunit reference, pure direction error, radial growth,
        # and orthogonal error invisible to this project's unnormalized H.
        cases = [((2 + 0j, 0j), (1.5 + 0j, 0.1j)),
                 ((1 + 0j, 0j), (0.8 + 0j, 0.6 + 0j)),
                 ((1 + 0j, 0j), (1.01 + 0j, 0j)),
                 ((1 + 0j, 0j), (1 + 0j, 0.2j))]
        for reference, candidate in cases:
            n = sum(abs(z) ** 2 for z in reference)
            o = sum(abs(z) ** 2 for z in candidate)
            r2 = sum(abs(y - x) ** 2 for x, y in zip(reference, candidate))
            g2 = abs(sum(x.conjugate() * y for x, y in zip(reference, candidate))) ** 2
            result = bounds.h_lower_bound(n, o, r2)
            self.assertLessEqual(result["h_lower"], 1 - abs(g2 - 1) + 2e-14)
            self.assertLessEqual(result["lower_overlap_squared"], g2 + 2e-14)
            self.assertGreaterEqual(result["upper_overlap_squared"], g2 - 2e-14)
            if n == 1:
                self.assertEqual(result, bounds.h_lower_bound_unit_reference(o, r2))
        # Unit vectors with a real positive overlap saturate the lower bound.
        self.assertAlmostEqual(bounds.h_lower_bound(1, 1, 0.4)["h_lower"], 0.64)
        # Norm growth alone saturates the other side of H.
        self.assertAlmostEqual(bounds.h_lower_bound(1, 1.0201, 0.0001)["h_lower"], 0.9799)

    def test_norm_aware_cap_controls_h_on_radial_orthogonal_examples(self):
        result = bounds.unit_reference_norm_aware_budget(8192, 0.999, 1e-6)
        a, r2 = result["radial_abs_bound"], result["error_radius_squared"]
        # Reference (1,0). Grid both signs of radial error and allocate remaining
        # energy between its imaginary component and an orthogonal coordinate.
        for fraction in (-1, -0.5, 0, 0.5, 1):
            radial = fraction * a
            remaining = max(0, r2 - radial ** 2)
            for share in (0, 0.25, 0.5, 1):
                y0 = complex(1 + radial, math.sqrt(share * remaining))
                y1 = math.sqrt((1 - share) * remaining)
                o = abs(y0) ** 2 + y1 ** 2
                h = 1 - abs(abs(y0) ** 2 - 1)
                self.assertGreaterEqual(h, 0.999 - 2e-15)
                self.assertLessEqual(o, 1.001 + 2e-15)
                self.assertGreaterEqual(o, 0.999 - 2e-15)

    def test_tail_scaling_and_inconsistent_geometry(self):
        radius = bounds.hkz_radius_squared(10, 0.25, 0.01)
        self.assertEqual(bounds.hkz_radius_squared(10, 1, 0.01), 4 * radius)
        self.assertGreater(bounds.hkz_radius_squared(10, 0.25, 1e-6), radius)
        self.assertGreater(bounds.hkz_radius_squared(100, 0.25, 0.01), radius)
        self.assertEqual(bounds.hkz_radius_squared(10, 0, 0.01), 0)
        with self.assertRaises(ValueError):
            bounds.h_lower_bound(1, 4, 0.5)
        with self.assertRaises(ValueError):
            bounds.hkz_radius_squared(10, 1, 0)
        with self.assertRaises(ValueError):
            bounds.sr_proxy_budget([-0.1])

    def test_binary_grid_allowance_is_rounded_down(self):
        self.assertEqual(bounds.power_of_two_not_above(0.125), 0.125)
        self.assertEqual(bounds.power_of_two_not_above(0.1), 0.0625)
        self.assertEqual(bounds.power_of_two_not_above(math.nextafter(0.125, 0)), 0.0625)
        for row in bounds.feasibility_rows():
            self.assertLessEqual(row["uniform_sr_spacing_power_of_two_floor"],
                                 row["uniform_sr_spacing_and_abs"])
            self.assertGreaterEqual(row["power_of_two_floor_bound"]["h_lower"], 0.999)


if __name__ == "__main__":
    unittest.main(verbosity=2)
