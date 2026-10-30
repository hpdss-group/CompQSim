import copy
import unittest
import numpy as np
import signed_correction_learning as m


def point(target,features=None,Q=1.):
    return dict(stage=0,features=features or [0.]*len(m.FEATURES),Q=Q,scale=Q,
                target=target,theta_squared=Q*(1+target))


def row(case,split,trace):
    return dict(case=case,split=split,trace=trace,stages=len(trace),epsilon=1e-5)


class SignedLearningTests(unittest.TestCase):
    def test_case_and_hash_splits_do_not_overlap(self):
        s=m.selection()
        self.assertEqual({k:sum(x['split']==k for x in s) for k in ['train','calibration','test','transfer16']},
                         dict(train=15,calibration=5,test=10,transfer16=5))
        self.assertEqual(len({x['qasm_sha256'] for x in s}),35)

    def test_holdout_features_and_labels_cannot_change_fit(self):
        rows=[row(f't{i}','train',[point((i-2)*.03,[float(i+j) for j in range(len(m.FEATURES))])]) for i in range(5)]
        rows+=[row('c','calibration',[point(.1)]),row('v','test',[point(-.2)])]
        fitted=m.fit(rows);changed=copy.deepcopy(rows)
        for r in changed:
            if r['split']!='train':
                for t in r['trace']:
                    t['features']=[1e6]*len(m.FEATURES);t['target']=1e9
        self.assertEqual(fitted,m.fit(changed))

    def test_margin_uses_worst_prefix_and_all_trajectories_per_case(self):
        rows=[row('c','calibration',[point(.7),point(-.1)]),
              row('c','calibration',[point(.2)]),row('d','calibration',[point(.4)])]
        margin,groups=m.calibrate(rows,{'constant':-.2},'constant')
        self.assertAlmostEqual(margin,.9)
        self.assertEqual(len(groups),2)
        self.assertAlmostEqual(groups['c'],.9)

    def test_negative_credit_only_survives_small_uncertainty(self):
        data=[row('v','test',[point(-.3)])];model={'constant':-.3}
        low=m.evaluate(data,model,'constant','test',.1)
        high=m.evaluate(data,model,'constant','test',.4)
        self.assertEqual(low['credited_cancellation_points'],1)
        self.assertAlmostEqual(low['predictions'][0]['upper_angle_squared'],.8)
        self.assertEqual(low['incorrect_credited_points'],0)
        self.assertEqual(high['credited_cancellation_points'],0)

    def test_wrong_cancellation_is_reported_not_hidden(self):
        result=m.evaluate([row('v','test',[point(.2)])],{'constant':-.3},'constant','test',.1)
        self.assertEqual(result['incorrect_credited_points'],1)
        self.assertEqual(result['circuit_coverage_count'],0)
        self.assertEqual(result['cancellation_sign_precision'],0.)

    def test_features_are_finite_for_zero_local_error(self):
        features=m.features(0,6,12,2**-16,0.,0.,0.,0.,0.,0.,[])
        self.assertEqual(len(features),len(m.FEATURES))
        self.assertTrue(np.isfinite(features).all())


if __name__=='__main__':unittest.main()
