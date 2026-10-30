#!/usr/bin/env python3
"""Bounded CPU-only lifecycle checks using private dummy processes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import stage_norm_session as s


def wait_for(test, timeout=5):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        value=test()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError('bounded wait expired')


def dummy(code='import time; time.sleep(60)'):
    return subprocess.Popen([sys.executable,'-c',code],stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)


def stop_dummy(proc):
    if proc.poll() is None:
        try: os.killpg(proc.pid,signal.SIGCONT)
        except ProcessLookupError: pass
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        proc.wait(timeout=5)


class LeaseTests(unittest.TestCase):
    def test_idle_exact_child_can_be_stopped_and_released(self):
        child=dummy();lease=None
        try:
            lease=s.Lease(s.process(child.pid),os.getpid())
            self.assertTrue(lease.stop_idle())
            self.assertIn(s.process(child.pid)['state'],('T','t'))
            lease.release()
            wait_for(lambda:s.process(child.pid)['state'] not in ('T','t'))
        finally:
            if lease: lease.close()
            stop_dummy(child)

    def test_busy_worker_with_child_is_never_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/'child.json'
            child=dummy('import subprocess,sys,time; from pathlib import Path; '
                'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"]); '
                f'Path({str(marker)!r}).write_text(str(p.pid)); time.sleep(60)')
            lease=None
            try:
                wait_for(marker.exists)
                lease=s.Lease(s.process(child.pid),os.getpid())
                self.assertFalse(lease.stop_idle())
                self.assertNotIn(s.process(child.pid)['state'],('T','t'))
            finally:
                if lease:lease.close()
                stop_dummy(child)

    def test_adopted_wrong_parent_cannot_be_signalled(self):
        child=dummy()
        try:
            with self.assertRaisesRegex(ValueError,'verified supervisor'):
                s.Lease(s.process(child.pid),os.getpid()+100000)
            self.assertNotIn(s.process(child.pid)['state'],('T','t'))
        finally:stop_dummy(child)

    def test_pid_start_identity_mismatch_is_rejected(self):
        child=dummy()
        try:
            wrong=dict(s.process(child.pid),start_ticks='1')
            with self.assertRaisesRegex(ValueError,'verified supervisor'):
                s.Lease(wrong,os.getpid())
        finally:stop_dummy(child)

    def test_child_race_after_stop_immediately_releases(self):
        child=dummy();lease=None
        try:
            lease=s.Lease(s.process(child.pid),os.getpid())
            with mock.patch.object(s,'descendants',side_effect=[[],[dict(pid=123)]]):
                self.assertFalse(lease.stop_idle())
            wait_for(lambda:s.process(child.pid)['state'] not in ('T','t'))
        finally:
            if lease:lease.close()
            stop_dummy(child)

    def test_owned_registered_group_cleanup_preserves_unrelated_child(self):
        unrelated=dummy();owned=dummy()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);s.bench.save(root/'000'/'identity.json',s.process(owned.pid))
                s.cleanup_registered(root)
                owned.wait(timeout=5)
                self.assertIsNone(unrelated.poll())
        finally:
            stop_dummy(owned);stop_dummy(unrelated)


class WatchdogTests(unittest.TestCase):
    def controller(self,tmp,hard):
        module=str(Path(s.__file__).parent)
        code=f'''import os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,{module!r})
import stage_norm_session as s
control=Path({str(tmp)!r})
worker=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
lease=s.Lease(s.process(worker.pid),os.getpid())
assert lease.stop_idle()
s.bench.save(control/'worker.json',lease.identity)
guard=s.start_watchdog(lease,control)
def stop(sig,frame): raise InterruptedError('test stop')
signal.signal(signal.SIGTERM,stop)
try:
    if {hard!r}:
        s.launch_owned([sys.executable,'-c','import time;time.sleep(60)'],control/'owned-children'/'000',control,os.environ,60,lambda:None)
    else:
        s.bench.save(control/'ready.json',{{'ready':True}})
        while True: time.sleep(.1)
except InterruptedError: pass
finally:
    s.cleanup_registered(control/'owned-children')
    lease.release()
    s.bench.save(control/'released.json',{{'released':True}})
    guard.wait(timeout=5)
    lease.close()
'''
        return subprocess.Popen([sys.executable,'-c',code],stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,start_new_session=True)

    def restore_worker(self,path):
        if path.exists():
            identity=s.bench.read(path)
            if s.same_process(identity):
                os.kill(identity['pid'],signal.SIGCONT)
                os.kill(identity['pid'],signal.SIGTERM)

    def test_signal_finally_restores_exact_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);controller=self.controller(root,False)
            try:
                wait_for((root/'ready.json').exists)
                worker=s.bench.read(root/'worker.json')
                self.assertIn(s.process(worker['pid'])['state'],('T','t'))
                controller.send_signal(signal.SIGTERM)
                _,err=controller.communicate(timeout=5)
                self.assertEqual(controller.returncode,0,err)
                self.assertTrue((root/'released.json').exists())
                wait_for(lambda:s.process(worker['pid'])['state'] not in ('T','t'))
            finally:
                stop_dummy(controller);controller.stderr.close();self.restore_worker(root/'worker.json')

    def test_parent_sigkill_watchdog_cleans_owned_group_then_resumes(self):
        unrelated=dummy()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);controller=self.controller(root,True)
                try:
                    owned_path=root/'owned-children/000/identity.json'
                    wait_for(owned_path.exists)
                    wait_for((owned_path.parent/'go.json').exists)
                    worker=s.bench.read(root/'worker.json')
                    owned=s.bench.read(owned_path)
                    controller.kill();controller.wait(timeout=5)
                    wait_for((root/'watchdog-result.json').exists)
                    self.assertEqual(s.bench.read(root/'watchdog-result.json')['state'],'RELEASED_AFTER_PARENT_EXIT')
                    self.assertFalse(s.group_members(owned))
                    wait_for(lambda:s.process(worker['pid'])['state'] not in ('T','t'))
                    self.assertIsNone(unrelated.poll())
                finally:
                    stop_dummy(controller);controller.stderr.close();self.restore_worker(root/'worker.json')
        finally:stop_dummy(unrelated)


if __name__=='__main__':unittest.main(verbosity=2)
