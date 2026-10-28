#!/usr/bin/env python3
"""CPU component checks for the isolated direction-4 research model."""
import math
import unittest

import numpy as np

import direction4_model as d4
import direction4_joint as joint


class Direction4Tests(unittest.TestCase):
    def test_authorized_circuit_scope_excludes_bv(self):
        from collections import Counter
        cases=d4.select_cases()
        self.assertEqual(Counter(f for f,_ in cases),dict(QAOA=6,QFT=6,VQE_SU2=6,VQE_RealAmp=6))
        self.assertTrue(all(f!='BV' and not name.startswith('bv_') for f,name in cases))
        self.assertTrue(all((d4.CORPUS/name/'circuit.qasm').is_file() for _,name in cases))

    def test_numeric_angles_and_reject_code(self):
        self.assertAlmostEqual(d4.numeric_angle('-pi/4'),-math.pi/4)
        self.assertAlmostEqual(d4.numeric_angle('2*pi/3'),2*math.pi/3)
        with self.assertRaises(ValueError):
            d4.numeric_angle('__import__("os")')

    def test_reference_bell_and_relative_phase(self):
        state = np.array([1,0,0,0], dtype=complex)
        d4.reference_gate(state,('h',0,[0]),2)
        d4.reference_gate(state,('cx',0,[0,1]),2)
        d4.reference_gate(state,('u1',math.pi/2,[1]),2)
        np.testing.assert_allclose(state, np.array([1,0,0,1j])/math.sqrt(2),atol=1e-15)

    def test_candidate_and_reference_against_explicit_dense_gate(self):
        # Asymmetric complex input catches endian/control/phase mistakes.
        state = np.array([1+2j,3-4j,-2+1j,1-1j,2j,-3j,5,2],complex)
        state /= np.linalg.norm(state)
        for name,angle,qs in [('rx',.37,[2]),('ry',-.83,[0]),('rz',.91,[1]),
                              ('cx',0,[2,0]),('cx',0,[0,2])]:
            dense = np.zeros((8,8),complex)
            if name == 'cx':
                for source in range(8):
                    dest = source ^ (1 << qs[1]) if (source >> qs[0])&1 else source
                    dense[dest,source]=1
            else:
                local=d4.matrix(name,angle)
                for source in range(8):
                    for bit in [0,1]:
                        dest=(source & ~(1<<qs[0])) | (bit<<qs[0])
                        dense[dest,source]=local[bit,(source>>qs[0])&1]
            expected=dense @ state
            reference=state.copy()
            candidate=state.astype(np.complex64)
            d4.reference_gate(reference,(name,angle,qs),3)
            d4.candidate_gate(candidate,(name,angle,qs),np.arange(8))
            np.testing.assert_allclose(reference,expected,atol=2e-15)
            np.testing.assert_allclose(candidate,expected,atol=8e-8)

    def test_H_does_not_identify_direction_angle(self):
        reference=np.array([1,0],complex)
        a=d4.measure(reference,np.array([1,0],complex))
        b=d4.measure(reference,np.array([1,.2],complex))
        self.assertAlmostEqual(a['overlap_squared'],b['overlap_squared'])
        self.assertGreater(b['angle'],a['angle']+.1)

    def test_quantizer_bounds_and_exact_zero(self):
        state=np.array([0,.006+.014j,-.026-.031j],np.complex64)
        out,_=d4.quantize(state,.01)
        self.assertEqual(out[0],0)
        self.assertLessEqual(float(np.max(abs(out.view(np.float32)-state.view(np.float32)))),.01000001)
        exact,_=d4.quantize(state,0)
        np.testing.assert_array_equal(exact,state)

    def test_dynamic_budget_reacts_to_remaining_stages_and_norm(self):
        model=dict(c=1,rho=0,margin=1)
        few=d4.propose_next(.005,5e-6,0,.005,0,1e-5,2,.999,model)
        many=d4.propose_next(.005,5e-6,0,.005,0,1e-5,20,.999,model)
        self.assertGreater(few,many)
        self.assertEqual(d4.propose_next(.005,5e-6,.002,.005,0,1e-5,2,.999,model),0)
        self.assertEqual(d4.propose_next(.005,5e-6,0,.005,0,1e-5,0,.999,model),0)

    def test_coherent_and_decorrelated_examples(self):
        self.assertAlmostEqual(d4.angle_squared(.3,.03,dict(c=1,rho=1,margin=1)),.09)
        self.assertAlmostEqual(d4.angle_squared(.3,.03,dict(c=1,rho=0,margin=1)),.03)
        rows=[]
        for case in ['a','b','c']:
            for stages in [2,4,8]:
                q=stages*.001**2
                a=stages*.001
                rows.append(dict(case=case,sum_alpha=a,sum_alpha2=q,
                                 effective_angle=math.sqrt(.8*q+.2*(a*a-q))))
        model=d4.fit_model(rows)
        self.assertAlmostEqual(model['c'],.8,places=10)
        self.assertAlmostEqual(model['rho'],.2,places=10)

    def test_joint_envelope_covers_radial_training_and_initial_budget(self):
        row=dict(qubits=2,trace=[dict(epsilon=.01,input_norm=1,angle=0,log_norm=.02)])
        envelope=joint.train_envelope([row])
        self.assertGreater(envelope['norm_b'],0)
        model=dict(c=1,rho=0,margin=1)
        epsilon=joint.propose_joint(0,0,0,0,None,12,.999,4,model,envelope)
        reserve=12*envelope['norm_b']*math.sqrt(8/.999)*epsilon
        self.assertLessEqual(reserve,math.log(1.001)+1e-12)
        self.assertGreater(epsilon,0)


if __name__=='__main__':
    unittest.main(verbosity=2)
