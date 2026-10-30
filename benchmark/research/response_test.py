#!/usr/bin/env python3
"""CPU checks of compensated-response evidence and private child dispatch."""
import copy
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import response_audit as a
import response_native as runner
import response_session as session
from angle_usage_test import trials_for


def fixture(mode=1):
    trials=trials_for(98)
    next_factor=4. if mode==2 else 2.
    for i,t in enumerate(trials):
        t.update(tau=.01,factor=1.5 if i==0 else next_factor,
            compensated_response_active=True,proposal_compensated=mode==2 and i==1,
            forced_compensated=False,compensated_retry=False,retry_factor=0.,
            raw_next_factor=2. if i==0 else 0.,
            compensated_next_factor=4. if mode==2 and i==0 else 0.,
            next_proposal_compensated=mode==2 and i==0,
            dynamic_response_compensated=True,compensated_quality_valid=True,
            compensated_gain=t['reconstruction_gain'],compensated_angle=t['angle'],
            compensated_angle_roundoff=t['norm_gain_alpha_roundoff'],
            compensated_log_norm_lower=t['norm_gain_log_norm_lower'],
            compensated_log_norm_upper=t['norm_gain_log_norm_upper'],
            dynamic_observed_energy=math.sin(t['unscaled_angle'])**2,
            dynamic_predicted_log_norm=0.,dynamic_norm_budget_error=0.)
    return trials


def retry_fixture():
    trials=fixture()
    failed=copy.deepcopy(trials[1])
    failed.update(accepted=False,feasible=False,angle=.05,unscaled_angle=.05,
        compensated_angle=.05+failed['compensated_angle_roundoff'],
        log_norm=failed['unscaled_log_norm'],norm_gain_active=False,terminal_norm_gain_active=False,
        reconstruction_gain=1.,state_metadata_bytes=0,compensated_retry=True,
        certificate_lower=trials[0]['certificate_lower'],certificate_upper=trials[0]['certificate_upper'],
        cumulative_log_norm_lower=trials[0]['cumulative_log_norm_lower'],
        cumulative_log_norm_upper=trials[0]['cumulative_log_norm_upper'],
        dynamic_observed_energy=math.sin(.05)**2)
    scale=math.exp(failed['unscaled_log_norm']/2)
    raw_l2=math.sqrt((scale-1)**2+4*scale*math.sin(.05/2)**2)
    failed.update(relative_l2=raw_l2,unscaled_relative_l2=raw_l2)
    shrink=a.retry_scale(trials[0]['angle'],trials[0]['cumulative_log_norm_lower'],
        trials[0]['cumulative_log_norm_upper'],failed['compensated_angle'],
        failed['compensated_angle_roundoff'],failed['compensated_log_norm_lower'],
        failed['compensated_log_norm_upper'],.99*(1-.999))
    failed['retry_factor']=failed['factor']*shrink
    trials[1].update(attempt=1,proposal_compensated=True,forced_compensated=True,
                     factor=failed['retry_factor'])
    return [trials[0],failed,trials[1]]


def validate(trials,mode=1):
    label=('baseline98','retry98','dual98')[mode]
    return a.audit_trials(trials,2,label,1024,.999,a.Audit('response fixture'))


class ResponseTests(unittest.TestCase):
    def test_raw_and_dual_proposal_chains(self):
        for mode in (1,2):
            self.assertEqual(len(validate(fixture(mode),mode)['accepted']),2)

    def test_baseline_keeps_old_observed_energy(self):
        self.assertEqual(len(validate(trials_for(98),0)['accepted']),2)

    def test_retry_preserves_ledger_and_reuses_committed_gain(self):
        result=validate(retry_fixture())
        self.assertEqual(len(result['rejected']),1)
        self.assertEqual(len(result['accepted']),2)

    def test_missing_forced_gain_obligation_is_rejected(self):
        bad=retry_fixture();bad[2]['forced_compensated']=False
        with self.assertRaisesRegex(ValueError,'retry obligation'):validate(bad)

    def test_retry_factor_is_actual_next_factor_not_ratio(self):
        bad=retry_fixture();bad[2]['factor']=bad[1]['retry_factor']/bad[1]['factor']
        with self.assertRaisesRegex(ValueError,'selected factor not used'):validate(bad)

    def test_wrong_retry_shrink_is_rejected(self):
        bad=retry_fixture();bad[1]['retry_factor']*=.9
        with self.assertRaisesRegex(ValueError,'wrong compensated retry factor'):validate(bad)

    def test_response_bank_must_use_direction_without_roundoff(self):
        bad=fixture();bad[0]['dynamic_observed_energy']=bad[0]['unscaled_relative_l2']**2
        with self.assertRaisesRegex(ValueError,'wrong state quality'):validate(bad)

    def test_projective_bank_cannot_predict_norm_drift(self):
        bad=fixture();bad[0]['dynamic_predicted_log_norm']=.0001
        with self.assertRaisesRegex(ValueError,'invented norm drift'):validate(bad)

    def test_dual_selection_is_carried_into_next_stage(self):
        bad=fixture(2);bad[1]['proposal_compensated']=False
        with self.assertRaisesRegex(ValueError,'response was lost'):validate(bad,2)

    def test_mode1_cannot_enable_dual_forecast(self):
        bad=fixture();bad[0]['compensated_next_factor']=3.
        with self.assertRaisesRegex(ValueError,'mode1 enabled dual'):validate(bad)

    def test_compensated_endpoint_allowance_cannot_be_reset(self):
        bad=fixture();bad[0]['compensated_log_norm_lower']=bad[0]['log_norm']
        with self.assertRaisesRegex(ValueError,'hypothetical lower endpoint'):validate(bad)

    def test_rejected_ledger_is_not_debited(self):
        bad=retry_fixture();bad[1]['certificate_lower']-=.001
        with self.assertRaisesRegex(ValueError,'rejection debited ledger'):validate(bad)

    def test_dual_close_candidates_prefer_raw(self):
        self.assertEqual(a.response_choice(1.,1.+.5e-6,.1),(1.,False))
        self.assertEqual(a.response_choice(1.,1.+2e-6,.1),(1.+2e-6,True))
        self.assertEqual(a.response_choice(0.,3.,.1),(3.,True))
        self.assertEqual(a.response_choice(0.,0.,.1),(.1,False))

    def test_unusable_norm_interval_does_not_invent_tiny_retry(self):
        self.assertIsNone(a.retry_scale(0,0,0,.05,1e-7,.01,.011,.001))
        self.assertIsNone(a.retry_scale(0,0,0,1e-7,1e-7,-1e-7,1e-7,.001))

    def test_dual_may_reject_corrected_candidate_even_when_raw_passes(self):
        trials=fixture(2)
        failed=copy.deepcopy(trials[1])
        raw_a,raw_l=.034,.0005
        g=a.f32(math.exp(-raw_l/2));scale=math.exp(raw_l/2)
        rho=2**-24;margin=math.asin(rho);center=raw_l+2*math.log(g)
        pad=16*math.ulp(1.)*(1+abs(raw_l)+2*abs(math.log(g)))
        lo=center+2*math.log1p(-rho)-pad;hi=center+2*math.log1p(rho)+pad
        raw_l2=math.sqrt((scale-1)**2+4*scale*math.sin(raw_a/2)**2)
        corrected_l2=math.sqrt((g*scale-1)**2+4*g*scale*math.sin(raw_a/2)**2)
        failed.update(accepted=False,feasible=False,angle=raw_a+margin,unscaled_angle=raw_a,
            log_norm=center,unscaled_log_norm=raw_l,relative_l2=corrected_l2,
            unscaled_relative_l2=raw_l2,reconstruction_gain=g,compensated_gain=g,
            compensated_angle=raw_a+margin,compensated_angle_roundoff=margin,
            compensated_log_norm_lower=lo,compensated_log_norm_upper=hi,
            norm_gain_alpha_roundoff=margin,norm_gain_log_norm_lower=lo,norm_gain_log_norm_upper=hi,
            norm_gain_relative_l2_upper=corrected_l2+rho*g*scale,compensated_retry=True,
            dynamic_observed_energy=math.sin(raw_a)**2,
            certificate_lower=trials[0]['certificate_lower'],certificate_upper=trials[0]['certificate_upper'],
            cumulative_log_norm_lower=trials[0]['cumulative_log_norm_lower'],
            cumulative_log_norm_upper=trials[0]['cumulative_log_norm_upper'])
        previous=trials[0]
        self.assertTrue(a.certificate(math.hypot(previous['angle'],raw_a),
            previous['cumulative_log_norm_lower']+raw_l,
            previous['cumulative_log_norm_upper']+raw_l,.99*(1-.999),98)[0])
        shrink=a.retry_scale(previous['angle'],previous['cumulative_log_norm_lower'],
            previous['cumulative_log_norm_upper'],raw_a+margin,margin,lo,hi,.99*(1-.999))
        failed['retry_factor']=failed['factor']*shrink
        trials[1].update(attempt=1,forced_compensated=True,factor=failed['retry_factor'])
        self.assertEqual(len(validate([trials[0],failed,trials[1]],2)['rejected']),1)


class RunnerTests(unittest.TestCase):
    def test_old98_equivalence_ignores_timing_but_preserves_h_and_bytes(self):
        old=dict(case='case',status='success',samples=[dict(rep=i,H=.9992,stored_bytes=200,gain=1.,wall_ms=3.) for i in range(3)])
        new=copy.deepcopy(old);new['samples'][0]['wall_ms']=100.
        self.assertEqual(runner.check_prior_control(new,old)['state'],'PASS')
        new['samples'][0]['stored_bytes']+=1
        with self.assertRaisesRegex(ValueError,'differs from frozen rescue98'):runner.check_prior_control(new,old)

    def test_wrapper_executes_registered_private_cpu_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            control=Path(tmp);dest=control/'owned-children/000-preflight'
            with patch.object(session.shared,'SELF',Path(session.__file__).resolve()), \
                 patch.object(session.shared,'bench',runner):
                rc=session.launch_owned([sys.executable,'-c','raise SystemExit(0)'],dest,control,dict(os.environ),10,lambda:None)
            self.assertEqual(rc,0)
            self.assertTrue((dest/'identity.json').exists())
            self.assertEqual(runner.read(dest/'exit.json')['return_code'],0)

    def test_only_scientific_entrypoint_is_redirected(self):
        root=Path(__file__).resolve().parent
        with patch.object(session,'_launch_owned',return_value=0) as launch:
            session.launch_owned([sys.executable,'-u',str(root/'stage_norm_native.py')],Path('999-experiment'),None,{},10,None)
            self.assertEqual(launch.call_args.args[0][2],str(root/'response_native.py'))
            argv=['tests','[stage-norm]']
            session.launch_owned(argv,Path('000-preflight'),None,{},10,None)
            self.assertEqual(launch.call_args.args[0],argv)


if __name__=='__main__':unittest.main(verbosity=2)
