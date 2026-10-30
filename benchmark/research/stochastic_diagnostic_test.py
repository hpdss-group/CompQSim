#!/usr/bin/env python3
"""CPU analytic and scope checks for the isolated stochastic diagnostic."""
import math
import unittest

import numpy as np

import stochastic_diagnostic as sd


class StochasticDiagnosticTests(unittest.TestCase):
    def test_analytic_probabilities_have_zero_mean_and_known_variance(self):
        # Both signs and non-midpoints: fixed nearest rounding cannot pass this.
        values = np.array([.125, -.125, .375, -.375, .5, 0.])
        grid = .5
        lower, p = sd.sr_neighbors(values, grid)
        np.testing.assert_array_equal(p, [.25, .75, .75, .25, 0., 0.])
        low_error, high_error = lower*grid-values, (lower+1)*grid-values
        np.testing.assert_array_equal((1-p)*low_error+p*high_error, np.zeros(6))
        np.testing.assert_allclose((1-p)*low_error**2+p*high_error**2,
                                   grid**2*p*(1-p), rtol=0, atol=0)

    def test_upper_and_lower_choices_use_distinct_scalar_draws(self):
        state = np.array([.125+.375j, -.125-.375j], np.complex64)
        out, info, variance = sd.quantize(state, .25, 'sr_same_grid',
                                          uniforms=np.array([.1, .9, .1, .9]))
        np.testing.assert_array_equal(out, np.array([.5+0j, 0-.5j], np.complex64))
        self.assertEqual(info['nominal_scalar_abs_bound'], .5)
        self.assertEqual(info['actual_max_scalar_abs'], .375)
        self.assertAlmostEqual(float(variance.sum()), .1875)

    def test_aligned_values_and_zero_remain_exact_for_both_lanes(self):
        for dtype in [np.complex64, np.complex128]:
            state = np.array([0., .25-.5j, -.75+1j], dtype=dtype)
            for method in sd.METHODS:
                output, info, _ = sd.quantize(state, .125, method,
                                               np.random.Generator(np.random.Philox(5)))
                np.testing.assert_array_equal(output, state)
                self.assertEqual(info['actual_max_scalar_abs'], 0.)

    def test_same_grid_and_same_abs_are_not_conflated(self):
        state = np.array([.0625+0j], np.complex64)
        upper = np.zeros(2)
        wide, wi, _ = sd.quantize(state, .125, 'sr_same_grid', uniforms=upper)
        narrow, ni, _ = sd.quantize(state, .125, 'sr_same_abs', uniforms=upper)
        self.assertGreater(abs(wide[0]-state[0]), .125)
        self.assertLessEqual(abs(narrow[0]-state[0]), .125)
        self.assertEqual(wi['grid'], 2*ni['grid'])
        nearest, info, _ = sd.quantize(state, .125, 'nearest')
        self.assertLessEqual(info['actual_max_scalar_abs'], .125)
        self.assertEqual(nearest[0], 0.)

    def test_cross_term_uses_error_after_gate_propagation(self):
        # X swaps the old error. The new error cancels it exactly; using the
        # unpropagated coordinates would report a zero cross term instead.
        reference = np.array([1., 0.], complex)
        candidate = reference+np.array([.125, 0.], complex)
        swap = np.array([[0., 1.], [1., 0.]])
        ref_after, before = swap@reference, swap@candidate
        after = before+np.array([0., -.125], complex)
        row = sd.error_terms(ref_after, before, after)
        self.assertEqual(row['cross_term'], -2*.125**2)
        self.assertEqual(row['real_cosine'], -1.)
        self.assertEqual(row['post_error_l2_sq'], 0.)
        self.assertEqual(row['identity_residual'], 0.)

    def test_complex_cross_term_identity_and_undefined_cosine(self):
        ref = np.array([1+2j, -.5j], complex)
        before = ref+np.array([.25-.5j, .125j])
        after = before+np.array([-.125+.25j, .5-.25j])
        row = sd.error_terms(ref, before, after)
        self.assertEqual(row['identity_residual'], 0.)
        self.assertGreater(abs(row['error_defect_inner_imag']), 0.)
        self.assertIsNone(sd.error_terms(ref, ref, before)['real_cosine'])

    def test_fixed_philox_seed_replays(self):
        state = np.array([.123+.456j, -.32+.19j], np.complex64)
        outputs = [sd.quantize(state, 2**-8, 'sr_same_abs',
                    np.random.Generator(np.random.Philox(1234)))[0] for _ in range(2)]
        np.testing.assert_array_equal(*outputs)

    def test_invalid_ranges_are_rejected(self):
        for epsilon in [0., -1., math.nan, math.inf, .1, 2., 2**-130]:
            with self.assertRaises(ValueError):
                sd.validate_epsilon(epsilon)
        with self.assertRaises(ValueError):
            sd.sr_neighbors(np.array([2.**51]), 1.)
        with self.assertRaises(ValueError):
            sd.quantize(np.array([np.nan+0j], np.complex64), .125, 'nearest')
        with self.assertRaises(ValueError):
            sd.quantize(np.array([.1+0j], np.complex64), .125, 'sr_same_abs',
                        uniforms=np.array([0., 1.]))

    def test_scope_is_four_real_12q_circuits_without_bv_or_30bit(self):
        self.assertEqual(len(sd.CASES), 4)
        for key, (_, name) in sd.CASES.items():
            self.assertNotIn('bv', name.lower())
            self.assertIn('n12', name)
            self.assertTrue((sd.d4.CORPUS/name/'circuit.qasm').is_file())
            sd.validate_scope(key, 12)
        for key, bits in [('bv', 12), ('qaoa', 30), ('su2', 28)]:
            with self.assertRaises(ValueError):
                sd.validate_scope(key, bits)


if __name__ == '__main__':
    unittest.main(verbosity=2)
