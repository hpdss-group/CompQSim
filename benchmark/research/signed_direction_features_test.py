import copy
import unittest
import numpy as np
import signed_direction_features as m
from stochastic_diagnostic import error_terms


class DirectionFeatureTests(unittest.TestCase):
    def test_energy_cross_term_uses_current_frame(self):
        ref=np.array([1.,0.],complex)
        old=np.array([0.,.1],complex)
        defect=np.array([0.,-.04],complex)
        t=error_terms(ref,ref+old,ref+old+defect)
        self.assertAlmostEqual(t['cross_term'],-.008)
        self.assertAlmostEqual(t['real_cosine'],-1.)
        self.assertAlmostEqual(t['post_error_l2_sq'],.0036)
        self.assertAlmostEqual(t['identity_residual'],0.)

    def test_complex_inner_product_uses_real_part(self):
        ref=np.array([1.,0.],complex);old=np.array([0.,.1],complex);defect=np.array([0.,.04j],complex)
        t=error_terms(ref,ref+old,ref+old+defect)
        self.assertAlmostEqual(t['cross_term'],0.)
        self.assertAlmostEqual(t['real_cosine'],0.)

    def test_cheap_features_keep_signed_mean(self):
        state=np.ones(32,dtype=np.complex64)
        plus=state+np.complex64(.01+.02j);minus=state-np.complex64(.01+.02j)
        fp,_=m.cheap_features(state,plus,[],None);fm,_=m.cheap_features(state,minus,[],None)
        self.assertGreater(fp[0],0);self.assertGreater(fp[1],0)
        self.assertLess(fm[0],0);self.assertLess(fm[1],0)
        self.assertAlmostEqual(fp[5],fm[5],places=5)

    def test_zero_defect_has_finite_features(self):
        state=np.ones(32,dtype=np.complex64)
        f,h=m.cheap_features(state,state,[],None)
        self.assertTrue(np.isfinite(f).all());self.assertEqual(h,(0.,0.))

    def test_fresh_holdout_hashes_disjoint_from_prior(self):
        s=m.selected();prior={x['qasm_sha256'] for x in m.old.selection()}
        self.assertEqual(len(s),50)
        self.assertEqual(sum(x['split']=='train' for x in s),30)
        self.assertTrue(all(x['qasm_sha256'] not in prior for x in s if x['split']!='train'))
        for c in s:
            if c['split']=='train':self.assertIn(c['fold'],range(3))

    def test_undefined_rho_is_excluded_not_zero_filled(self):
        rows=[dict(case='x',trace=[{'target_rho':None},{'target_rho':-.1}])]
        self.assertEqual(len(m.points(rows,'rho')),1)

    def test_wrong_negative_credit_is_counted(self):
        t=dict(target_R=.2,features=[0.]*len(m.FEATURES),Q=1.,scale=1.,theta_squared=1.2)
        row=dict(case='x',family='QAOA',stages=1,epsilon=.01,trace=[t])
        model=dict(target='R',indices=[0],mean=[0.],std=[1.],beta=[-.2,0.])
        result=m.metrics([row],'R',model)
        self.assertEqual(result['incorrect_credit_points'],1)
        self.assertAlmostEqual(result['trajectory_worst_underprediction_max'],.4)


if __name__=='__main__':unittest.main()
