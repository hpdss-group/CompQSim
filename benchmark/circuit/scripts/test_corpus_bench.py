"""Minimal corpus-result safety and aggregation regressions."""
import argparse
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus_bench as bench


class CorpusProtocolTests(unittest.TestCase):
    @staticmethod
    def record(h=.9995, passed=True, raw=8*2**20, stored=100):
        return {'timing': {'reps': [{'wall_ms': 2.5,
                'storage': {'raw_state_bytes': raw, 'serialized_state_bytes': stored, 'payload_bytes': 0},
                'codec_work': {'encode_rounds': 2},
                'verification': {'mode': 'ref-h', 'ran': True, 'evaluated': True, 'H': h, 'passed': passed}}]}}

    def test_measurements_retain_headers_failures_and_complete_raw_h(self):
        sample = bench.extract_samples(self.record(), 1, 20, .999, expected_stages=1)[0]
        self.assertEqual(sample['compression_ratio'], 8*2**20/100)
        failed = bench.extract_samples(self.record(h=.998, passed=False), 1, 20, .999)[0]
        self.assertFalse(failed['quality_eligible'])
        self.assertEqual(failed['H'], .998)
        # Runner H = 1 - |overlap^2 - 1| may be finite negative; preserve it
        # and classify it as an accuracy failure rather than rejecting data.
        negative = bench.extract_samples(self.record(h=-.25, passed=False), 1, 20, .999)[0]
        self.assertFalse(negative['quality_eligible'])
        self.assertEqual(negative['H'], -.25)
        for record, repeats in [(self.record(), 2), (self.record(raw=16*2**20), 1),
                                (self.record(stored=0), 1), (self.record(h=math.nan), 1),
                                (self.record(h=.998, passed=True), 1)]:
            with self.assertRaises(ValueError):
                bench.extract_samples(record, repeats, 20, .999)
        for key, value in [('encode_rounds', 3), ('mode', 'ref')]:
            record = self.record()
            rep = record['timing']['reps'][0]
            rep['codec_work' if key == 'encode_rounds' else 'verification'][key] = value
            with self.assertRaises(ValueError):
                bench.extract_samples(record, 1, 20, .999, expected_stages=1)
        self.assertEqual(bench.classify_outcome(42, '', {'run': {'status': 'success'}}, False)[0],
                         'runtime_error')

    def test_summary_uses_balanced_storage_fractions_and_never_invents_failed_samples(self):
        jobs = [{'case': f'a{i}', 'subfamily': 'a', 'structural_stratum': 'a1'} for i in range(10)]
        jobs += [{'case': 'b', 'subfamily': 'b', 'structural_stratum': 'b1'}]
        self.assertEqual(bench.hierarchical_weights(jobs)['b'], .5)
        pair = {c: {'case': c, 'subfamily': c, 'structural_stratum': c} for c in ('a', 'b')}
        items = [{'case': c, 'storage_fraction_mean': f, 'wall_median_ms': 2, 'H_min': .999}
                 for c, f in [('a', .001), ('b', 1)]]
        self.assertAlmostEqual(bench.aggregate(items, pair)['compression_ratio'], 2/1.001)
        job = dict(pair['a'], family='BV', view='primary', parameter_status='standard_algorithm')
        with tempfile.TemporaryDirectory() as directory:
            bench.atomic_json(Path(directory)/'records/a.triangle-aos.json',
                              dict(case='a', family='BV', schema='compqsim.corpus-point/2',
                                   config_id='triangle-aos', status='runtime_error', samples=[]))
            bench.summarize(argparse.Namespace(results=directory), [job])
            summary = json.loads((Path(directory)/'summary.json').read_text())
            self.assertEqual(summary['codec'], 'pfpl_raw')  # Legacy records remain readable.
            self.assertEqual(summary['expected_points'], 4)
            group = next(g for g in summary['groups'] if g['config_id'] == 'triangle-aos')
            self.assertEqual(group['measured'], 0)
            self.assertEqual(group['all_measured'], {})
            bench.atomic_json(Path(directory)/'records/a.rss-soa.json',
                              dict(case='a', family='BV', schema='compqsim.corpus-point/2',
                                   config_id='rss-soa', codec='pcodec', status='runtime_error', samples=[]))
            with self.assertRaisesRegex(ValueError, 'mixed corpus codecs'):
                bench.summarize(argparse.Namespace(results=directory), [job])

    @staticmethod
    def compression_config(pipeline='1', norm_audit=''):
        entry = lambda name, value, digest=True, identity=True: {
            'name': name, 'value': value, 'retired': False,
            'in_digest': digest, 'in_identity': identity}
        return {'ok': True, 'error': '', 'retired_present': '', 'digest': 7,
                'identity_digest': 9,
                'entries': [entry('COMPQSIM_S3_PIPELINE', pipeline),
                            entry('COMPQSIM_NORM_AUDIT', norm_audit),
                            entry('COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY', '',
                                  digest=False)]}

    def test_resume_pins_codec_and_effective_pipeline(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ), \
                patch.object(bench, 'git_identity', return_value={}):
            fixture = Path(directory)/'identity'
            fixture.write_bytes(b'fixed test identity')
            args = argparse.Namespace(results=directory, selection=fixture, runner=fixture,
                                      reference_exporter=fixture, warmup=1, repeats=2,
                                      fidelity_budget=.001, mpirun='/mpirun', mpirun_arg=[])
            probe = self.compression_config()
            with patch.object(bench, 'runner_compression_config', return_value=probe):
                saved = bench.freeze_manifest(args, {'dataset_id': 'test'}, [])
            self.assertEqual(saved['identity']['codec'], 'native')
            self.assertEqual(saved['identity']['compression_config'], probe)
            self.assertNotIn('s3_pipeline', saved['identity'])
            command = bench.benchmark_command({'case':'a', 'absolute_qasm':'/qasm'},
                                               {'id':'rss-aos'}, args, '/ref', '/out', '/meta')
            self.assertEqual(command[command.index('--codec') + 1], 'native')
            self.assertEqual(command[command.index('--fidelity-profile') + 1], 'rss-aos')
            self.assertEqual(bench.configurations(), [{'id': 'triangle-aos'}, {'id': 'rss-aos'}])
            with patch.object(bench, 'runner_compression_config', return_value=probe):
                self.assertEqual(bench.freeze_manifest(args, {}, []), saved)
            # Any effective-switch change must refuse resume.
            changed = self.compression_config(norm_audit='1')
            with patch.object(bench, 'runner_compression_config', return_value=changed), \
                    self.assertRaisesRegex(ValueError, 'run identity differs'):
                bench.freeze_manifest(args, {}, [])
            saved['identity']['codec'] = 'pfpl_raw'
            bench.atomic_json(Path(directory)/'run_manifest.json', saved)
            with patch.object(bench, 'runner_compression_config', return_value=probe), \
                    self.assertRaisesRegex(ValueError, 'run identity differs'):
                bench.freeze_manifest(args, {}, [])

    def test_legacy_manifest_without_compression_evidence_refuses_resume(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(bench, 'git_identity', return_value={}):
            fixture = Path(directory)/'identity'
            fixture.write_bytes(b'fixed test identity')
            args = argparse.Namespace(results=directory, selection=fixture, runner=fixture,
                                      reference_exporter=fixture, warmup=1, repeats=2,
                                      fidelity_budget=.001, mpirun='/mpirun', mpirun_arg=[])
            bench.atomic_json(Path(directory)/'run_manifest.json',
                              {'schema': 'compqsim.corpus-run/2', 'identity': {'codec': 'native'}})
            with patch.object(bench, 'runner_compression_config',
                              return_value=self.compression_config()), \
                    self.assertRaisesRegex(ValueError, 'no compression configuration evidence'):
                bench.freeze_manifest(args, {}, [])

    def test_validate_config_requires_the_frozen_compression_config(self):
        probe = self.compression_config()
        record = {'config': {'codec': 'native', 'fidelity_profile': 'rss-aos',
                             'fidelity_budget': .001, 'fidelity_target': .999,
                             'fidelity_accumulation': 'rss_empirical',
                             'fidelity_layout': 'interleaved', 'workspace_layout': 'aos',
                             'block_qubits': 16, 'group_qubits': 16,
                             'requested_block_qubits': 0, 'requested_group_qubits': 0,
                             'aggregate_blocks': 256, 'aggregate_bytes': 16 << 20,
                             'device_memory_budget_mb': 0, 'host_memory_budget_mb': 0,
                             'window_host_budget_mb': 0, 'warmup': 1, 'repeats': 2,
                             'queries': 0, 'verify_mode': 'ref-h',
                             'fidelity_min': None, 'norm_tol': None,
                             'compression_config': probe},
                  'session': {'ranks': 1}}
        args = argparse.Namespace(fidelity_budget=.001, warmup=1, repeats=2)
        plan = {'block_qubits': 16, 'group_qubits': 16}
        bench.validate_config(record, {'id': 'rss-aos'}, args, plan, probe)
        # A historical record without the embedded object cannot be resumed.
        historical = json.loads(json.dumps(record))
        del historical['config']['compression_config']
        with self.assertRaisesRegex(ValueError, 'compression configuration differs'):
            bench.validate_config(historical, {'id': 'rss-aos'}, args, plan, probe)
        drifted = json.loads(json.dumps(record))
        drifted['config']['compression_config'] = self.compression_config(norm_audit='1')
        with self.assertRaisesRegex(ValueError, 'compression configuration differs'):
            bench.validate_config(drifted, {'id': 'rss-aos'}, args, plan, probe)


    # ---- native record validation (shared by fresh run/resume/summarize) ----
    PLAN = {'block_qubits': 16, 'group_qubits': 16, 'stages': 1}
    QASM_SHA = 'ab' * 32
    REF_SHA = 'refsha'

    def runner_measurement(self, profile='triangle-aos', h=.9995, passed=True):
        probe = self.compression_config()
        accumulation = 'rss_empirical' if profile.startswith('rss-') else 'triangle'
        record = self.record(h=h, passed=passed)
        record.update({
            'config': {'codec': 'native', 'fidelity_profile': profile,
                       'fidelity_budget': .001, 'fidelity_target': .999,
                       'fidelity_accumulation': accumulation,
                       'fidelity_layout': 'interleaved', 'workspace_layout': 'aos',
                       'block_qubits': 16, 'group_qubits': 16,
                       'requested_block_qubits': 0, 'requested_group_qubits': 0,
                       'aggregate_blocks': 256, 'aggregate_bytes': 16 << 20,
                       'device_memory_budget_mb': 0, 'host_memory_budget_mb': 0,
                       'window_host_budget_mb': 0, 'warmup': 1, 'repeats': 1,
                       'queries': 0, 'verify_mode': 'ref-h',
                       'fidelity_min': None, 'norm_tol': None,
                       'compression_config': probe},
            'session': {'ranks': 1},
            'source': {'qasm_sha256': self.QASM_SHA, 'reference_sha256': self.REF_SHA},
            'run': {'status': 'success' if passed else 'accuracy_failed'}})
        return record

    def native_job(self):
        return {'case': 'a', 'family': 'BV', 'qubits': 20, 'qasm_sha256': self.QASM_SHA,
                'absolute_qasm': '/qasm', 'view': 'primary',
                'parameter_status': 'standard_algorithm', 'subfamily': 'a',
                'structural_stratum': 'a1'}

    def native_point(self, profile='triangle-aos', status=None, samples=None, runner=None):
        runner = self.runner_measurement(profile) if runner is None else runner
        if samples is None:
            samples = bench.extract_samples(runner, 1, 20, .999, expected_stages=1)
        if status is None:
            status = 'success' if all(s['quality_eligible'] for s in samples) else 'accuracy_failed'
        rc = bench.OUTCOME_RETURN_CODES.get(status, 1)
        return {'schema': 'compqsim.corpus-point/2', 'case': 'a', 'family': 'BV',
                'config_id': profile, 'codec': 'native', 'qasm_sha256': self.QASM_SHA,
                'reference_sha256': self.REF_SHA, 'status': status, 'rc': rc,
                'failure_reason': '', 'samples': samples, 'runner_record': runner}

    def write_native_fixture(self, directory):
        probe = self.compression_config()
        bench.atomic_json(Path(directory) / 'run_manifest.json',
                          {'schema': 'compqsim.corpus-run/2',
                           'identity': {'repeats': 1, 'fidelity_budget': .001,
                                        'warmup': 1, 'compression_config': probe}})
        bench.atomic_json(Path(directory) / 'references' / 'a.json',
                          {'sha256': self.REF_SHA, 'plan': self.PLAN})
        return probe

    def test_native_summarize_accepts_valid_and_countable_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_native_fixture(directory)
            bench.atomic_json(Path(directory) / 'records' / 'a.triangle-aos.json',
                              self.native_point())
            failure = self.native_point('rss-aos', status='runtime_error', samples=[])
            failure['runner_record'] = None
            bench.atomic_json(Path(directory) / 'records' / 'a.rss-aos.json', failure)
            bench.summarize(argparse.Namespace(results=directory), [self.native_job()])
            summary = json.loads((Path(directory) / 'summary.json').read_text())
            self.assertEqual(summary['recorded_points'], 2)
            # Total table and grouped table agree (no silent duplicate collapse).
            self.assertEqual(sum(g['recorded'] for g in summary['groups']), 2)
            groups = {g['config_id']: g for g in summary['groups']}
            self.assertEqual(groups['triangle-aos']['measured'], 1)
            self.assertEqual(groups['rss-aos']['measured'], 0)
            self.assertEqual(groups['rss-aos']['statuses'], {'runtime_error': 1})

    def test_native_summarize_rejects_tampered_records_with_path(self):
        tampers = {
            'outer qasm hash': lambda r: r.update(qasm_sha256='cd' * 32),
            'outer reference hash': lambda r: r.update(reference_sha256='other'),
            'runner qasm hash': lambda r: r['runner_record']['source'].update(qasm_sha256='cd' * 32),
            'runner reference hash': lambda r: r['runner_record']['source'].update(reference_sha256='other'),
            'empty reps': lambda r: r['runner_record']['timing'].update(reps=[]),
            'stage count': lambda r: r['runner_record']['timing']['reps'][0]['codec_work'].update(encode_rounds=3),
            'cached sample': lambda r: r['samples'][0].update(wall_ms=99.0),
            'status contradiction': lambda r: r.update(status='accuracy_failed'),
            'runner status': lambda r: r['runner_record']['run'].update(status='runtime_error'),
            'return code': lambda r: r.update(rc=42),
            'missing return code': lambda r: r.pop('rc'),
            'success with accuracy return code': lambda r: r.update(rc=3),
            'out of range H': lambda r: r['runner_record']['timing']['reps'][0]['verification'].update(
                H=2.0, passed=True),
            'non-bool passed': lambda r: r['runner_record']['timing']['reps'][0]['verification'].update(
                passed=1),
            'archived codec': lambda r: r.update(codec='pfpl_raw'),
            'compression config': lambda r: r['runner_record']['config'].update(
                compression_config=self.compression_config(norm_audit='1')),
        }
        for name, mutate in tampers.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                self.write_native_fixture(directory)
                record = self.native_point()
                mutate(record)
                path = Path(directory) / 'records' / 'a.triangle-aos.json'
                bench.atomic_json(path, record)
                before = path.read_text()
                with self.assertRaisesRegex(ValueError, 'a\\.triangle-aos\\.json'):
                    bench.summarize(argparse.Namespace(results=directory), [self.native_job()])
                self.assertEqual(path.read_text(), before)  # illegal history preserved as-is

    def test_native_accuracy_failure_requires_exit_code_three_and_keeps_negative_h(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_native_fixture(directory)
            runner = self.runner_measurement(h=-.25, passed=False)
            samples = bench.extract_samples(runner, 1, 20, .999, expected_stages=1)
            self.assertFalse(samples[0]['quality_eligible'])
            point = self.native_point(runner=runner, status='accuracy_failed')
            self.assertEqual(bench.validate_record(
                point, self.native_job(), plan=self.PLAN, reference_sha256=self.REF_SHA,
                repeats=1, fidelity_budget=.001, warmup=1,
                compression_config=self.compression_config()), samples)
            point['rc'] = 0
            with self.assertRaisesRegex(ValueError, 'requires return code 3'):
                bench.validate_record(
                    point, self.native_job(), plan=self.PLAN, reference_sha256=self.REF_SHA,
                    repeats=1, fidelity_budget=.001, warmup=1,
                    compression_config=self.compression_config())

    def test_fresh_final_validation_stops_and_logs_persisted_data_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probe = self.write_native_fixture(directory)
            job = self.native_job()
            args = argparse.Namespace(results=directory, selection=directory,
                                      runner=directory, reference_exporter=directory,
                                      warmup=1, repeats=1, fidelity_budget=.001,
                                      mpirun='/mpirun', mpirun_arg=[], timeout=10)
            manifest = {'identity': {'compression_config': probe}}
            ref_meta = {'sha256': self.REF_SHA, 'plan': self.PLAN}
            with patch.object(bench, 'freeze_manifest', return_value=manifest), \
                    patch.object(bench, 'ensure_reference',
                                 return_value=(root / 'ref.f64', ref_meta)), \
                    patch.object(bench, 'run_process',
                                 return_value=(0, False, .01, '', '')), \
                    patch.object(bench, 'read_runner_record',
                                 return_value=self.runner_measurement(h=.998, passed=False)):
                # rc=0 contradicts the runner's accuracy_failed record and is
                # only detected by the final persisted-record validation.
                output = io.StringIO()
                with contextlib.redirect_stdout(output), \
                        self.assertRaisesRegex(RuntimeError, 'data_error'):
                    bench.run_matrix(args, {}, [job], [job])
            self.assertRegex(output.getvalue(),
                             r'DONE a\.(?:triangle-aos|rss-aos) data_error')
            records = list((root / 'records').glob('*.json'))
            self.assertEqual(len(records), 1)
            saved = json.loads(records[0].read_text())
            self.assertEqual(saved['status'], 'data_error')
            self.assertEqual(saved['samples'], [])

    def test_native_summarize_rejects_duplicate_point(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_native_fixture(directory)
            bench.atomic_json(Path(directory) / 'records' / 'a.triangle-aos.json',
                              self.native_point())
            bench.atomic_json(Path(directory) / 'records' / 'second-file.json',
                              self.native_point())
            with self.assertRaisesRegex(ValueError, 'second-file\\.json: duplicate record'):
                bench.summarize(argparse.Namespace(results=directory), [self.native_job()])

    def test_fresh_and_resume_share_record_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            probe = self.write_native_fixture(directory)
            job = self.native_job()
            args = argparse.Namespace(results=directory, selection=directory,
                                      runner=directory, reference_exporter=directory,
                                      warmup=1, repeats=1, fidelity_budget=.001,
                                      mpirun='/mpirun', mpirun_arg=[], timeout=10)
            manifest = {'identity': {'compression_config': probe}}
            ref_meta = {'sha256': self.REF_SHA, 'plan': self.PLAN}
            with patch.object(bench, 'freeze_manifest', return_value=manifest), \
                    patch.object(bench, 'ensure_reference',
                                 return_value=(root / 'ref.f64', ref_meta)):
                # Fresh run: no records on disk; the fake runner emits records
                # that must pass the shared validation and summarize cleanly.
                holder = {}

                def fake_run(command, timeout, log_base):
                    holder['profile'] = command[command.index('--fidelity-profile') + 1]
                    return 0, False, 0.01, '', ''

                def fake_read(output, stdout):
                    return self.runner_measurement(holder['profile'])

                with patch.object(bench, 'run_process', side_effect=fake_run), \
                        patch.object(bench, 'read_runner_record', side_effect=fake_read):
                    bench.run_matrix(args, {}, [job], [job])
                self.assertEqual(sorted(p.name for p in (root / 'records').glob('*.json')),
                                 ['a.rss-aos.json', 'a.triangle-aos.json'])
                # Resume: the same valid records are accepted without rerunning.
                bench.run_matrix(args, {}, [job], [job])
                # Tampering a cached sample is now refused on resume...
                victim = root / 'records' / 'a.triangle-aos.json'
                data = json.loads(victim.read_text())
                data['samples'][0]['wall_ms'] = 99.0
                bench.atomic_json(victim, data)
                with self.assertRaisesRegex(RuntimeError, 'cannot be verified'):
                    bench.run_matrix(args, {}, [job], [job])
                # ... and by independent summarization, naming the file.
                with self.assertRaisesRegex(ValueError, 'a\\.triangle-aos\\.json'):
                    bench.summarize(argparse.Namespace(results=directory), [job])


if __name__ == '__main__':
    unittest.main()
