#!/usr/bin/env python3
"""CPU-only resource, persistence and arithmetic tests; no HIP work is launched."""
import copy
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import large_controls_audit as audit
import large_controls_common as common
import large_controls_references as refs
import large_controls_run as run
import large_controls_session as session

HERE=Path(__file__).resolve().parent
GIB=1<<30


def wait_file(path,timeout=8):
    end=time.monotonic()+timeout
    while not path.exists() and time.monotonic()<end:time.sleep(.03)
    if not path.exists():raise AssertionError('missing file: '+str(path))


class LargeControlsTests(unittest.TestCase):
    def test_stage_harmonic_mean_matches_equal_raw_ratio_of_sums(self):
        stages=[dict(stage=0,raw_bytes=100,stored_bytes=10),dict(stage=1,raw_bytes=100,stored_bytes=50)]
        result=audit.storage_summary(stages,[],100,50,2,audit.Check())
        self.assertAlmostEqual(result['stage_compression_ratio_mean'],200/60)
        self.assertNotAlmostEqual(result['stage_compression_ratio_mean'],6.)
        self.assertEqual(result['stage_compression_ratio_mean_method'],'harmonic')
        self.assertAlmostEqual(result['process_aggregate_compression_ratio'],200/60)
        self.assertEqual(result['accepted_stage_packet_max_bytes'],50)

    def test_stage_mean_validates_old_and_new_runner_methods(self):
        stages=[dict(stage=0,raw_bytes=100,stored_bytes=10),dict(stage=1,raw_bytes=100,stored_bytes=50)]
        summary=audit.storage_summary(stages,[],100,50,2,audit.Check())
        old=dict(stage_compression_ratio_mean=6.)
        new=dict(stage_compression_ratio_mean=200/60,stage_compression_ratio_mean_method='harmonic')
        self.assertEqual(audit.validate_runner_stage_mean(old,summary,audit.Check()),'arithmetic')
        self.assertEqual(audit.validate_runner_stage_mean(new,summary,audit.Check()),'harmonic')
        with self.assertRaises(ValueError):
            audit.validate_runner_stage_mean(dict(old,stage_compression_ratio_mean_method='harmonic'),summary,audit.Check())
        with self.assertRaises(ValueError):
            audit.validate_runner_stage_mean(dict(new,stage_compression_ratio_mean_method='unknown'),summary,audit.Check())

    def test_summary_recomputes_old_rows_and_combines_repetitions_harmonically(self):
        samples=[]
        for rep,stored in enumerate((10,20,50)):
            samples.append(dict(rep=rep,stages=[dict(stage=0,raw_bytes=100,stored_bytes=stored)],
                                stage_compression_ratio_mean=999.))
        row=dict(case='cpu_case',status='success',samples=samples,audit_checks=1,quality_passes=3,
                 stage_compression_ratio_mean=999.)
        before=copy.deepcopy(row)
        summary=audit.summarize([row],[dict(config_ids=['current'])])
        recalculated=summary['rows'][0]
        self.assertEqual([s['stage_compression_ratio_mean'] for s in recalculated['samples']],[10.,5.,2.])
        self.assertAlmostEqual(recalculated['stage_compression_ratio_mean'],3/(.1+.2+.5))
        self.assertEqual(recalculated['stage_compression_ratio_mean_method'],'harmonic')
        self.assertEqual(summary['stage_compression_ratio_mean_method'],'harmonic')
        self.assertEqual(row,before)
        self.assertTrue(all(s['source_stage_compression_ratio_mean_method']=='arithmetic' for s in recalculated['samples']))

    def test_empty_and_invalid_harmonic_stage_data(self):
        row=audit.harmonic_row(dict(samples=[dict(stages=[],stage_compression_ratio_mean=None)]))
        self.assertIsNone(row['stage_compression_ratio_mean'])
        with self.assertRaises(ValueError):
            audit.harmonic_row(dict(samples=[dict(stages=[dict(raw_bytes=100,stored_bytes=0)])]))

    def test_rejected_packets_are_separate_and_stage_final_checked(self):
        stages=[dict(stage=0,raw_bytes=100,stored_bytes=20)]
        trials=[dict(stage=0,attempt=0,stored_bytes=10,accepted=False),dict(stage=0,attempt=1,stored_bytes=20,accepted=True)]
        result=audit.storage_summary(stages,trials,100,20,1,audit.Check())
        self.assertEqual(result['all_attempt_packet_sum_bytes'],30)
        self.assertEqual(result['rejected_candidate_extra_packet_sum_bytes'],10)
        with self.assertRaisesRegex(ValueError,'last accepted'):
            audit.storage_summary(stages,trials,100,21,1,audit.Check())

    def test_empty_plan_stage_mean_is_absent(self):
        result=audit.storage_summary([],[],128,3,0,audit.Check())
        self.assertIsNone(result['stage_compression_ratio_mean'])
        with self.assertRaises(ValueError):
            audit.storage_summary([dict(stage=1,raw_bytes=128,stored_bytes=3)],[],128,3,1,audit.Check())

    def test_original_h_boundary_rejection_is_valid(self):
        delta=.99*(1-.999)
        bad=math.log1p(delta)+1e-15
        rejected=dict(stage=0,attempt=0,accepted=False,feasible=False,search_probe=0,
            terminal_norm_gain_active=False,reconstruction_gain=1,angle=0.,log_norm=bad,relative_l2=.001,
            exact=False,certificate_lower=1.,certificate_upper=1.,stored_bytes=20)
        accepted=dict(rejected,attempt=1,accepted=True,feasible=True,log_norm=0.,relative_l2=0.,exact=True)
        result=audit.initial_trials([rejected,accepted],{'stages':1},{'rejected_trials':1,'accepted_exact_trials':1},20,audit.Check())
        self.assertEqual(result['rejected'],1)
        wrong=dict(rejected,log_norm=0.)
        with self.assertRaises(ValueError):
            audit.initial_trials([wrong,accepted],{'stages':1},{'rejected_trials':1,'accepted_exact_trials':1},20,audit.Check())

    def test_full_reference_reservations_include_partial_outputs(self):
        manifest=dict(max_inflight_references=6,max_owned_reference_bytes=208*GIB,
                      min_free_disk_bytes=64*GIB,min_mem_headroom_bytes=64*GIB)
        rows=[dict(qubits=32,status='RUNNING',reference='/nonexistent/cpu-test-ref-'+str(i)) for i in range(3)]
        rows += [dict(qubits=28,status='READY',owned_reference=True) for _ in range(2)]
        self.assertTrue(refs.capacity(rows,{'qubits':28},manifest,400*GIB,500*GIB))
        self.assertFalse(refs.capacity(rows,{'qubits':32},manifest,400*GIB,500*GIB))
        self.assertFalse(refs.capacity(rows,{'qubits':28},manifest,250*GIB,500*GIB))
        self.assertFalse(refs.capacity(rows,{'qubits':28},manifest,400*GIB,250*GIB))

    def test_low_utilization_with_external_vram_is_not_idle(self):
        policy=dict(max_util_percent=1,max_vram_used_mib=256)
        self.assertFalse(run.idle_observation({'HCU use (%)':'0','vram Total Used Memory (MiB)':'1500'},policy)['idle'])
        self.assertTrue(run.idle_observation({'HCU use (%)':'0','vram Total Used Memory (MiB)':'2'},policy)['idle'])

    def make_consumable(self,out,ids,status='success'):
        prep=out/'preparation'
        binary=prep/'references/cpu_case.f64'
        binary.parent.mkdir(parents=True)
        binary.write_bytes(b'0'*32)
        meta=binary.with_suffix('.json')
        common.save(meta,{'test':'metadata'})
        row=dict(case='cpu_case',qubits=1,status='READY',owned_reference=True,config_ids=ids,
            reference=str(binary),reference_sha256=common.sha(binary),reference_metadata=str(meta),
            reference_metadata_sha256=common.sha(meta),created_by_preparation=str(prep),qasm_sha256='a'*64)
        for ident in ids:
            common.save(out/'records'/f'cpu_case.{ident}.json',dict(case='cpu_case',config_id=ident,status=status,
                qasm_sha256='a'*64,samples=[{'rep':i} for i in range(3)],audit_checks=1,physical_gpu=2))
        return row

    def test_release_requires_all_protocols_and_allows_measured_h_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            row=self.make_consumable(out,list(common.IDS),'accuracy_failed')
            (out/'records/cpu_case.initial_h.json').unlink()
            self.assertFalse(run.mark_consumed(out,row))
            self.assertFalse(refs.release_consumed(out,[row]))
            common.save(out/'records/cpu_case.initial_h.json',dict(case='cpu_case',config_id='initial_h',status='accuracy_failed',
                qasm_sha256='a'*64,samples=[{'rep':i} for i in range(3)],audit_checks=1,physical_gpu=2))
            self.assertTrue(run.mark_consumed(out,row))
            self.assertTrue(refs.release_consumed(out,[row]))
            self.assertFalse(Path(row['reference']).exists())
            self.assertTrue(Path(row['reference_metadata']).exists())

    def test_shared_reference_and_unmeasured_result_are_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            row=self.make_consumable(out,['current'])
            run.mark_consumed(out,row)
            row['owned_reference']=False
            self.assertFalse(refs.release_consumed(out,[row]))
            self.assertTrue(Path(row['reference']).exists())
            row['owned_reference']=True
            record=out/'records/cpu_case.current.json'
            data=common.read(record);data['audit_checks']=0;common.save(record,data)
            with self.assertRaises(ValueError):refs.release_consumed(out,[row])
            self.assertTrue(Path(row['reference']).exists())

    def test_same_case_different_gpu_blocks_consumption(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);row=self.make_consumable(out,list(common.IDS))
            path=out/'records/cpu_case.current.json';r=common.read(path);r['physical_gpu']=3;common.save(path,r)
            with self.assertRaisesRegex(ValueError,'different cards'):run.mark_consumed(out,row)

    def test_detached_child_survives_launcher_exit_and_sighup(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            child_code='import sys,time;sys.path.insert(0,'+repr(str(HERE))+');import large_controls_common as c;c.install_signals();from pathlib import Path;Path('+repr(str(out/'ready'))+').write_text("ready");time.sleep(1.0);Path('+repr(str(out/'done'))+').write_text("done")'
            parent_code='import sys;sys.path.insert(0,'+repr(str(HERE))+');import large_controls_session as s;import large_controls_common as c;p=s.detach('+repr([sys.executable,'-B','-c',child_code])+','+repr(str(out/'log'))+');c.save('+repr(str(out/'identity.json'))+',p.owned_identity)'
            parent=subprocess.Popen([sys.executable,'-B','-c',parent_code],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            stdout,stderr=parent.communicate(timeout=5)
            self.assertEqual(parent.returncode,0,(stdout,stderr))
            identity=common.read(out/'identity.json')
            try:
                wait_file(out/'ready')
                self.assertEqual(common.process(identity['pid'])['session_id'],identity['pid'])
                os.kill(identity['pid'],signal.SIGHUP)
                wait_file(out/'done')
                self.assertEqual((out/'done').read_text(),'done')
            finally:
                common.stop_registered_group(identity)

    def test_controller_death_causes_worker_to_clean_owned_child(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            owner=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True)
            owner.owned_identity=common.process(owner.pid)
            common.save(out/'session.json',dict(controller=owner.owned_identity))
            code='import sys;sys.path.insert(0,'+repr(str(HERE))+');import large_controls_common as c;c.install_signals();c.bind_controller('+repr(str(out))+');c.execute('+repr([sys.executable,'-c','import time;time.sleep(30)'])+','+repr(str(out/'point'))+',20)'
            worker=session.detach([sys.executable,'-B','-c',code],out/'worker.log')
            try:
                wait_file(out/'point/process.json')
                point=common.read(out/'point/process.json')
                common.stop_child(owner)
                self.assertNotEqual(worker.wait(timeout=8),0)
                self.assertFalse(common.same_process(point))
            finally:
                common.stop_child(owner)
                if worker.poll() is None:common.stop_child(worker)

    def test_killed_worker_registered_orphan_cleanup_is_scoped(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)
            code='import sys,time;sys.path.insert(0,'+repr(str(HERE))+');import large_controls_session as s;import large_controls_common as c;p=s.detach('+repr([sys.executable,'-c','import time;time.sleep(30)'])+','+repr(str(out/'child.log'))+');c.save('+repr(str(out/'child.json'))+',p.owned_identity);time.sleep(30)'
            worker=session.detach([sys.executable,'-B','-c',code],out/'worker.log')
            sentinel=session.detach([sys.executable,'-c','import time;time.sleep(30)'],out/'sentinel.log')
            try:
                wait_file(out/'child.json');identity=common.read(out/'child.json')
                worker.kill();worker.wait(timeout=5)
                self.assertTrue(common.same_process(identity))
                common.stop_registered_group(identity)
                self.assertFalse(common.same_process(identity))
                self.assertIsNone(sentinel.poll())
            finally:
                if worker.poll() is None:common.stop_child(worker)
                common.stop_child(sentinel)

    def test_registration_write_failure_stops_unregistered_child(self):
        with tempfile.TemporaryDirectory() as temp:
            destination=Path(temp)/'point'
            original_save=common.save
            original_popen=subprocess.Popen
            children=[]
            def failing_save(path,value):
                if Path(path).name=='process.json':raise OSError('injected NFS registration failure')
                original_save(path,value)
            def tracked_popen(*args,**kwargs):
                child=original_popen(*args,**kwargs)
                children.append(child)
                return child
            with mock.patch.object(common,'save',failing_save),mock.patch.object(common.subprocess,'Popen',tracked_popen):
                with self.assertRaisesRegex(OSError,'injected NFS'):
                    common.execute([sys.executable,'-c','import time;time.sleep(30)'],destination,10)
            self.assertEqual(len(children),1)
            self.assertIsNotNone(children[0].poll())
            self.assertFalse(common.group_members(children[0].pid))


if __name__=='__main__':unittest.main(verbosity=2)
