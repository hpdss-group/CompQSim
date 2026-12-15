"""Minimal corpus-result safety and aggregation regressions."""
import argparse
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
    def compression_config(pipeline='1', ablation='main'):
        entry = lambda name, value, digest=True, identity=True: {
            'name': name, 'value': value, 'retired': False,
            'in_digest': digest, 'in_identity': identity}
        return {'ok': True, 'error': '', 'retired_present': '', 'digest': 7,
                'identity_digest': 9,
                'entries': [entry('COMPQSIM_S3_PIPELINE', pipeline),
                            entry('COMPQSIM_TEMPLATE_SUBTYPE_ABLATION', ablation),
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
            # Any effective-switch change (e.g. subtype ablation) must refuse resume.
            changed = self.compression_config(ablation='phase-off')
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
                             'aggregate_blocks': 8, 'aggregate_bytes': 4 << 20,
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
        drifted['config']['compression_config'] = self.compression_config(ablation='phase-off')
        with self.assertRaisesRegex(ValueError, 'compression configuration differs'):
            bench.validate_config(drifted, {'id': 'rss-aos'}, args, plan, probe)


if __name__ == '__main__':
    unittest.main()
