#!/usr/bin/env python3
"""CPU checks of local-margin isolation, audit sensitivity and case selection."""
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import response_audit as original
from response_test import retry_fixture
import retry_margin_audit as audit
import retry_margin_native as runner
import retry_margin_session as session


def trials_for(percent):
    trials=retry_fixture()
    prior,failed,accepted=trials
    scale=audit.retry_scale(prior['angle'],prior['cumulative_log_norm_lower'],
        prior['cumulative_log_norm_upper'],failed['compensated_angle'],
        failed['compensated_angle_roundoff'],failed['compensated_log_norm_lower'],
        failed['compensated_log_norm_upper'],.99*(1-.999),percent)
    failed['retry_factor']=failed['factor']*scale
    accepted['factor']=failed['retry_factor']
    return trials


def validate(trials,percent):
    module=audit.private_audit(percent)
    return module.audit_trials(trials,2,'dual98',1024,.999,module.Audit('local margin'))


def selection_fixture():
    return dict(complete=True,points=12,rows=[dict(case=runner.QFT_CASE,label='dual98',
        samples=[dict(compensated_retries=3)]),
        *[dict(case=name,label='dual98',samples=[dict(compensated_retries=0)])
          for name in runner.SMALL_CASES]])


class MarginAuditTests(unittest.TestCase):
    def test_98_matches_old_geometry_exactly(self):
        arguments=(.005,-1e-7,1e-7,.05,1e-7,-1e-7,1e-7,.00099)
        self.assertEqual(audit.retry_scale(*arguments,98),original.retry_scale(*arguments))

    def test_only_local_coefficient_changes(self):
        arguments=(.005,-1e-7,1e-7,.05,1e-7,-1e-7,1e-7,.00099)
        old=audit.retry_scale(*arguments,98)
        for percent in (92,90):
            new=audit.retry_scale(*arguments,percent)
            self.assertTrue(math.isclose(new/old,percent/98,rel_tol=2e-15))

    def test_three_local_margins_preserve_ledger_and_gain(self):
        for percent in (98,92,90):
            self.assertEqual(len(validate(trials_for(percent),percent)['accepted']),2)

    def test_wrong_margin_does_not_pass_audit(self):
        with self.assertRaisesRegex(ValueError,'wrong compensated retry factor'):
            validate(trials_for(98),92)

    def test_private_modules_do_not_modify_frozen_audit(self):
        before=original.retry_scale
        a98=audit.private_audit(98);a90=audit.private_audit(90)
        self.assertIs(original.retry_scale,before)
        self.assertIsNot(a98,a90)
        self.assertIsNot(a98.retry_scale,a90.retry_scale)
        self.assertIs(audit.private_audit(98),a98)

    def test_wrong_config_fails_before_interpreting_trials(self):
        with self.assertRaisesRegex(ValueError,'local retry margin config mismatch'):
            audit.audit_record({'config':{'research_fidelity_compensated_retry_percent':98}},'margin92',{},0)


class SelectionTests(unittest.TestCase):
    def test_no_small_dual_retry_keeps_only_qft(self):
        summary=selection_fixture()
        summary['rows'].append(dict(case=runner.SMALL_CASES[0],label='retry98',samples=[dict(compensated_retries=1)]))
        self.assertEqual(runner.selected_names(summary),[runner.QFT_CASE])

    def test_shorter_small_case_has_priority(self):
        summary=selection_fixture()
        for row in summary['rows'][1:]:row['samples'][0]['compensated_retries']=1
        self.assertEqual(runner.selected_names(summary),[runner.QFT_CASE,runner.SMALL_CASES[0]])

    def test_su2_can_be_selected_when_qaoa_has_no_retry(self):
        summary=selection_fixture();summary['rows'][2]['samples'][0]['compensated_retries']=1
        self.assertEqual(runner.selected_names(summary),[runner.QFT_CASE,runner.SMALL_CASES[1]])

    def test_incomplete_matrix_cannot_freeze_selection(self):
        summary=selection_fixture();summary['complete']=False
        with self.assertRaisesRegex(ValueError,'complete original response matrix'):
            runner.selected_names(summary)


class SessionTests(unittest.TestCase):
    def test_private_cpu_child_handshake_survives_new_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            control=Path(tmp);dest=control/'owned-children/000-preflight'
            with patch.object(session.shared,'SELF',Path(session.__file__).resolve()), \
                 patch.object(session.shared,'bench',runner):
                rc=session.launch_owned([sys.executable,'-c','raise SystemExit(0)'],dest,control,dict(os.environ),10,lambda:None)
            self.assertEqual(rc,0)
            self.assertTrue((dest/'identity.json').exists())

    def test_scientific_entrypoint_changes_without_preflight_mutation(self):
        root=Path(__file__).resolve().parent
        with patch.object(session,'_launch_owned',return_value=0) as launch:
            session.launch_owned([sys.executable,'-u',str(root/'stage_norm_native.py')],Path('999-experiment'),None,{},10,None)
            self.assertEqual(launch.call_args.args[0][2],str(root/'retry_margin_native.py'))
            argv=['checks','[stage-norm]']
            session.launch_owned(argv,Path('000-preflight'),None,{},10,None)
            self.assertEqual(launch.call_args.args[0],argv)


if __name__=='__main__':unittest.main(verbosity=2)
