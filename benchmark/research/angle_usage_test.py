#!/usr/bin/env python3
"""CPU evidence checks for strict angle budget and unchanged H acceptance."""
import copy
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import angle_usage_audit as audit
import angle_usage_native as bench
import angle_usage_session as session
from stage_norm_test import fixture


def trials_for(usage):
    trials = fixture()
    cumulative = 0.
    for t in trials:
        cumulative = math.hypot(cumulative,t['angle'])
        t['certificate_lower'] = math.exp(t['cumulative_log_norm_lower'])*math.cos(cumulative/(usage/100))**2
    return trials


def validate(trials,usage=99):
    return audit.audit_trials(trials,2,'rescue'+str(usage),1024,.999,audit.Audit('fixture'))


class AngleAuditTests(unittest.TestCase):
    def test_strict_equality_and_zero_budget_exact_exception(self):
        floor = math.log1p(-.001)
        self.assertTrue(audit.certificate(0,floor,0,.001,100)[0])
        for usage in (99,98):
            self.assertFalse(audit.certificate(0,floor,0,.001,usage)[0])
            self.assertTrue(audit.certificate(0,math.nextafter(floor,math.inf),0,.001,usage)[0])
            self.assertFalse(audit.certificate(0,math.nextafter(floor,-math.inf),0,.001,usage)[0])
            self.assertTrue(audit.certificate(0,0,0,0,usage)[0])

    def test_usage_charges_cumulative_angle_not_norm(self):
        angle = .995*math.acos(math.sqrt(1-.001))
        self.assertTrue(audit.certificate(angle,0,0,.001,100)[0])
        self.assertFalse(audit.certificate(angle,0,0,.001,99)[0])
        for usage in (100,99,98):
            self.assertFalse(audit.certificate(0,0,.002,.001,usage)[0])

    def test_three_modes_preserve_interval_and_gain_chain(self):
        for usage in (100,99,98):
            self.assertEqual(len(validate(trials_for(usage),usage)['accepted']),2)

    def test_unscaled_angle_certificate_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'acceptance omitted interval'):
            validate(trials_for(100),99)

    def test_rejection_cannot_debit_angle_or_norm(self):
        trials = trials_for(99)
        bad = copy.deepcopy(trials[1])
        bad.update(attempt=0,accepted=False,feasible=False,angle=.05,
                   unscaled_angle=.05-bad['norm_gain_alpha_roundoff'],
                   dynamic_model_valid=False,
                   cumulative_log_norm_lower=trials[0]['cumulative_log_norm_lower'],
                   cumulative_log_norm_upper=trials[0]['cumulative_log_norm_upper'],
                   certificate_lower=trials[0]['certificate_lower'],
                   certificate_upper=trials[0]['certificate_upper'])
        trials[1]['attempt']=1
        combined=[trials[0],bad,trials[1]]
        self.assertEqual(len(validate(combined)['rejected']),1)
        bad['certificate_lower']-=1e-5
        with self.assertRaisesRegex(ValueError,'rejection debited ledger'):validate(combined)


class VerificationTests(unittest.TestCase):
    def verification(self):
        return dict(mode='ref-h',ran=True,evaluated=True,
            criterion='H only; no normalized fidelity or norm threshold',
            norm=.999,ref_norm=1.00001,overlap_abs=.9989,phase=.1,H=1-abs(.9989**2-1))

    def test_h_failure_is_retained_without_norm_gate(self):
        ver=self.verification()
        self.assertLess(ver['H'],.999)
        audit.audit_verification(ver,audit.Audit('raw-H'))

    def test_normalized_h_is_rejected(self):
        ver=self.verification()
        ver['H']=1-abs((ver['overlap_abs']/(ver['norm']*ver['ref_norm']))**2-1)
        with self.assertRaisesRegex(ValueError,'H was normalized'):
            audit.audit_verification(ver,audit.Audit('normalized'))

    def test_missing_norm_diagnostic_is_rejected(self):
        ver=self.verification();del ver['norm']
        with self.assertRaisesRegex(ValueError,'diagnostic: norm'):
            audit.audit_verification(ver,audit.Audit('missing'))


class ControlAndSessionTests(unittest.TestCase):
    def test_prior_control_checks_h_and_packet_but_ignores_timing(self):
        old=dict(case='ghz',status='accuracy_failed',samples=[dict(rep=i,stored_bytes=301,H=.9989,gain=1.,wall_ms=4.) for i in range(3)])
        new=copy.deepcopy(old);new['samples'][0]['wall_ms']=100.
        self.assertEqual(bench.check_prior_control(new,old)['state'],'PASS')
        for key,value in (('stored_bytes',302),('H',.9988),('gain',.99)):
            changed=copy.deepcopy(new);changed['samples'][0][key]=value
            with self.assertRaisesRegex(ValueError,'differs from frozen rescue'):
                bench.check_prior_control(changed,old)

    def test_wrapper_changes_only_experiment_entrypoint(self):
        root=Path(__file__).resolve().parent
        argv=['python3','-u',str(root/'stage_norm_native.py'),'--run']
        with patch.object(session,'_launch_owned',return_value=0) as launch:
            self.assertEqual(session.launch_owned(argv,Path('999-experiment'),None,{},10,None),0)
            self.assertEqual(launch.call_args.args[0][2],str(root/'angle_usage_native.py'))
            command=['test_binary','[stage-norm]']
            session.launch_owned(command,Path('000-preflight'),None,{},10,None)
            self.assertEqual(launch.call_args.args[0],command)
        self.assertEqual(argv[2],str(root/'stage_norm_native.py'))

    def test_wrapper_refuses_unknown_scientific_entrypoint(self):
        with self.assertRaisesRegex(ValueError,'unexpected experiment'):
            session.launch_owned(['python3','-u','other.py'],Path('999-experiment'),None,{},10,None)

    def test_new_wrapper_registers_and_executes_owned_cpu_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            control=Path(tmp)
            dest=control/'owned-children'/'000-preflight'
            with patch.object(session.shared,'SELF',Path(session.__file__).resolve()), \
                 patch.object(session.shared,'bench',bench):
                result=session.launch_owned([sys.executable,'-c','raise SystemExit(0)'],dest,
                                             control,dict(os.environ),10,lambda:None)
            self.assertEqual(result,0)
            self.assertTrue((dest/'identity.json').exists())
            self.assertTrue((dest/'go.json').exists())
            self.assertEqual(bench.read(dest/'exit.json')['return_code'],0)


if __name__=='__main__':unittest.main(verbosity=2)
