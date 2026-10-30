#!/usr/bin/env python3
"""CPU tests of benchmark evidence, interval bookkeeping and reservation guards."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import tempfile
import unittest

import stage_norm_audit as a
import stage_norm_native as run


def fixture(label='rescue'):
    trials = []
    ledger_angle = ledger_center = ledger_low = ledger_high = 0.
    gain_in = 1.
    for stage in range(2):
        scale = 1.001 if stage == 0 else .999
        raw_angle = .005
        gain = a.f32(1/scale)
        raw_log = 2*math.log(scale)
        center = raw_log + 2*math.log(gain)
        rho = 2**-24
        pad = 16*math.ulp(1.)*(1+abs(raw_log)+2*abs(math.log(gain)))
        low = center+2*math.log1p(-rho)-pad
        high = center+2*math.log1p(rho)+pad
        angle = raw_angle+math.asin(rho)
        raw_l2 = math.sqrt((scale-1)**2 + 4*scale*math.sin(raw_angle/2)**2)
        corrected_l2 = math.sqrt((gain*scale-1)**2 + 4*gain*scale*math.sin(raw_angle/2)**2)
        ledger_angle = math.hypot(ledger_angle,angle)
        ledger_center += center
        ledger_low += low
        ledger_high += high
        t = dict(stage=stage,attempt=0,accepted=True,feasible=True,search_probe=0,exact=False,
            raw_bytes=1024,stored_bytes=300+stage,angle=angle,log_norm=center,relative_l2=corrected_l2,
            terminal_norm_gain_active=True,norm_gain_active=True,reconstruction_gain=gain,
            input_reconstruction_gain=gain_in,state_metadata_bytes=4,unscaled_angle=raw_angle,
            unscaled_log_norm=raw_log,unscaled_relative_l2=raw_l2,norm_gain_alpha_roundoff=math.asin(rho),
            norm_gain_log_norm_lower=low,norm_gain_log_norm_upper=high,
            norm_gain_relative_l2_upper=corrected_l2+rho*gain*scale,
            dynamic_model_valid=True,
            dynamic_observed_energy=math.sin(angle)**2 if label == 'always' else corrected_l2**2,
            cumulative_log_norm_lower=ledger_low,cumulative_log_norm_upper=ledger_high,
            certificate_lower=math.exp(ledger_low)*math.cos(ledger_angle)**2,
            certificate_upper=math.exp(ledger_high))
        trials.append(t)
        gain_in=gain
    return trials


def validate(trials,label='rescue'):
    return a.audit_trials(trials,2,label,1024,.999,a.Audit('fixture'))


class EvidenceTests(unittest.TestCase):
    def test_two_stage_interval_and_actual_gain_chain(self):
        r=validate(fixture())
        self.assertEqual(len(r['accepted']),2)
        self.assertTrue(all(t['compensated'] for t in r['accepted']))
        self.assertNotEqual(r['accepted'][0]['gain'],1)

    def test_always_observes_direction_energy(self):
        validate(fixture('always'),'always')
        bad=fixture('always')
        bad[0]['dynamic_observed_energy']=bad[0]['unscaled_relative_l2']**2
        with self.assertRaisesRegex(ValueError,'wrong state quality'): validate(bad,'always')

    def test_missing_or_double_applied_gain_is_rejected(self):
        for wrong in (1.,fixture()[0]['reconstruction_gain']**2):
            bad=fixture();bad[1]['input_reconstruction_gain']=wrong
            with self.assertRaisesRegex(ValueError,'consume the accepted gain'): validate(bad)

    def test_reset_interval_is_rejected(self):
        bad=fixture();bad[1]['cumulative_log_norm_lower']=bad[1]['log_norm']
        with self.assertRaisesRegex(ValueError,'ledger was reset'): validate(bad)

    def test_center_only_certificate_is_rejected(self):
        bad=fixture();bad[1]['certificate_upper']=math.exp(sum(t['log_norm'] for t in bad))
        with self.assertRaisesRegex(ValueError,'upper interval mismatch'): validate(bad)

    def test_gain_metadata_must_be_counted(self):
        bad=fixture();bad[0]['state_metadata_bytes']=0
        with self.assertRaisesRegex(ValueError,'descriptor'): validate(bad)

    def test_rejected_trial_never_changes_ledger(self):
        good=fixture()
        failed=dict(stage=1,attempt=0,accepted=False,feasible=False,search_probe=0,exact=False,
            raw_bytes=1024,stored_bytes=280,angle=.05,log_norm=0.,relative_l2=2*math.sin(.05/2),
            terminal_norm_gain_active=False,norm_gain_active=False,reconstruction_gain=1.,
            input_reconstruction_gain=good[0]['reconstruction_gain'],state_metadata_bytes=0,
            dynamic_model_valid=False,
            cumulative_log_norm_lower=good[0]['cumulative_log_norm_lower'],
            cumulative_log_norm_upper=good[0]['cumulative_log_norm_upper'],
            certificate_lower=good[0]['certificate_lower'],certificate_upper=good[0]['certificate_upper'])
        good[1]['attempt']=1
        trials=[good[0],failed,good[1]]
        self.assertEqual(len(validate(trials)['rejected']),1)
        bad=copy.deepcopy(trials);bad[1]['certificate_lower']-=.001
        with self.assertRaisesRegex(ValueError,'rejection debited ledger'):validate(bad)

    def test_rescue_does_not_modify_feasible_raw_candidate(self):
        good=fixture()
        # Preserve corrected gain data but loosen the target enough that raw
        # quality is already feasible; rescue must then leave it untouched.
        with self.assertRaisesRegex(ValueError,'already feasible raw candidate'):
            a.audit_trials(good,2,'rescue',1024,.9,a.Audit('loose target'))

    def test_accepted_trial_outside_budget_is_rejected(self):
        bad=fixture();bad[0]['angle']=.1
        bad[0]['unscaled_angle']=.1-bad[0]['norm_gain_alpha_roundoff']
        with self.assertRaisesRegex(ValueError,'outside cumulative interval'):validate(bad)


class ReservationTests(unittest.TestCase):
    def create_process(self,root,state='T',ticks='1234'):
        p=root/'42';p.mkdir()
        fields=[state]+['0']*18+[ticks]+['0']*10
        (p/'stat').write_text('42 (worker) '+' '.join(fields))
        (p/'cmdline').write_bytes(b'python3\0frozen_full28.py\0')
        return dict(physical_gpu=1,mode='paused_idle_worker',prior_state='WAITING_FOR_DEVICE',
            worker=dict(pid=42,start_ticks='1234',argv=['python3','frozen_full28.py']))

    def test_exact_stopped_worker_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reservation=self.create_process(root)
            self.assertEqual(run.check_reservation(reservation,root)['pid'],42)
            reservation['worker']['start_ticks']='999'
            with self.assertRaisesRegex(ValueError,'identity changed'):run.check_reservation(reservation,root)

    def test_running_worker_is_not_a_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reservation=self.create_process(root,state='S')
            with self.assertRaisesRegex(ValueError,'not stopped'):run.check_reservation(reservation,root)

    def test_busy_prior_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reservation=self.create_process(root);reservation['prior_state']='RUNNING'
            with self.assertRaisesRegex(ValueError,'idle worker boundary'):run.check_reservation(reservation,root)


if __name__=='__main__': unittest.main(verbosity=2)
