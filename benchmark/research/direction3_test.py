#!/usr/bin/env python3
"""Focused CPU checks of gate indexing, signed modes, and retained tails."""
import unittest
import numpy as np
from direction3_lowrank import Tracker, apply_columns, one_matrix, quantize_components, positive_control


def explicit_gate(n, gate):
    """Independent basis-column construction of the complete small unitary."""
    name, q, arg = gate
    matrix = np.zeros((1 << n, 1 << n), dtype=np.complex128)
    for source in range(1 << n):
        if name == 'cx':
            target = source ^ ((1 << arg) if source & (1 << q) else 0)
            matrix[target, source] = 1
        else:
            bit = (source >> q) & 1
            for targetbit in (0, 1):
                target = (source & ~(1 << q)) | (targetbit << q)
                matrix[target, source] = one_matrix(name, arg)[targetbit, bit]
    return matrix


class CertificateTests(unittest.TestCase):
    def test_analytic_phase_and_control_direction(self):
        state = np.array([[1.], [0.]], dtype=np.complex128)
        apply_columns(state, ('ry', 0, np.pi/3))
        np.testing.assert_allclose(state[:,0], [np.sqrt(3)/2,.5], atol=1e-14)
        apply_columns(state, ('rz', 0, np.pi/2))
        np.testing.assert_allclose(state[:,0], [np.sqrt(3)/2*np.exp(-1j*np.pi/4),
                                               .5*np.exp(1j*np.pi/4)], atol=1e-14)
        for control,target in ((0,3),(3,0)):
            vector=np.eye(16,dtype=np.complex128)
            apply_columns(vector,('cx',control,target))
            np.testing.assert_array_equal(vector,explicit_gate(4,('cx',control,target)))

    def test_factor_gates_match_independent_dense_matrix(self):
        rng=np.random.default_rng(13)
        for gate in [('h',0,0),('ry',3,.42),('rz',1,-.93),('rx',2,.27),
                     ('cx',0,1),('cx',2,3),('cx',0,3),('cx',3,0)]:
            with self.subTest(gate=gate):
                tracker=Tracker(4,4)
                tracker.left=rng.normal(size=(4,2))+1j*rng.normal(size=(4,2))
                tracker.right=rng.normal(size=(4,2))+1j*rng.normal(size=(4,2))
                before=(tracker.left @ tracker.right.T).reshape(-1)
                tracker.gate(gate)
                after=(tracker.left @ tracker.right.T).reshape(-1)
                np.testing.assert_allclose(after,explicit_gate(4,gate) @ before,atol=1e-12)
                self.assertAlmostEqual(tracker.model_norm(),np.linalg.norm(after),places=10)

    def test_truncation_tail_is_required_for_coverage(self):
        tracker=Tracker(4,1)
        left=np.eye(4,dtype=np.complex128)[:,:2]
        right=left*np.array([2.,1.])
        tracker.truncate(left,right)
        true=left @ right.T
        residual=np.linalg.norm(true-tracker.left @ tracker.right.T)
        self.assertGreater(residual,.99)  # Omitting the discarded tail must fail.
        self.assertLessEqual(residual,tracker.radius)

    def test_quantizer_rounds_ties_away_and_honors_error_guard(self):
        np.testing.assert_array_equal(quantize_components(np.array([.5,-.5,1.5,-1.5]),.5),
                                      [1.,-1.,2.,-2.])
        rng=np.random.default_rng(5)
        x=rng.normal(size=1000).astype(np.float32)
        out=quantize_components(x,1e-4)
        self.assertLessEqual(float(np.max(np.abs(out-x))),float(np.float32(1e-4)))

    def test_signed_lowrank_modes_can_cancel(self):
        for rank in (1,4,16):
            self.assertLess(positive_control(rank)['lowrank_error_bound'],1e-10)


if __name__=='__main__':
    unittest.main()
