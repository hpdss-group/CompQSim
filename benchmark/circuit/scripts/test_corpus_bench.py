import argparse
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus_bench as bench
import summarize as summary


class CorpusProtocolTests(unittest.TestCase):
    def test_matrix_contains_exactly_the_four_profiles(self):
        configs = bench.configurations()
        self.assertEqual([c["id"] for c in configs],
                         ["triangle-aos", "triangle-soa", "rss-aos", "rss-soa"])
        self.assertEqual(len({c["id"] for c in configs}), 4)

    def test_command_preserves_native_planner_and_forwards_one_budget(self):
        args = argparse.Namespace(mpirun="mpirun", mpirun_arg=[], runner="/runner",
                                  warmup=1, repeats=5, abs_budget=.001)
        job = {"case":"some_qaoa","absolute_qasm":"/frozen/circuit.qasm","qubits":20}
        for config in bench.configurations():
            with self.subTest(config=config["id"]):
                command=bench.benchmark_command(job,config,args,"/reference","/out","/meta")
                for retired in ("--mode","--codec","--error-control","--epsilon",
                                "--rms-tolerance","--fidelity-target","--h-min"):
                    self.assertNotIn(retired,command)
                for override in ("--block-qubits","--group-qubits","--aggregate-blocks","--device-budget-mb"):
                    self.assertNotIn(override,command)
                self.assertEqual(command[command.index("--verify")+1],"ref-h")
                self.assertEqual(command[command.index("--fidelity-profile")+1],config["id"])
                self.assertEqual(float(command[command.index("--abs-budget")+1]),.001)

    def test_original_budget_double_is_forwarded_without_h_roundtrip(self):
        budget=math.nextafter(.001,0.0)
        args=argparse.Namespace(mpirun="mpirun",mpirun_arg=[],runner="/runner",
                                warmup=1,repeats=5,abs_budget=budget)
        command=bench.benchmark_command({"case":"a","absolute_qasm":"/c"},
                                       {"id":"triangle-aos"},args,"/r","/o","/m")
        self.assertEqual(float(command[command.index("--abs-budget")+1]),budget)
        self.assertNotEqual(budget,1.0-(1.0-budget))

    def test_summary_retains_failed_h_cr_below_one_and_new_statistics(self):
        record={"status":"accuracy_failed","runner_record":{
            "config":{"fidelity_profile":"rss-soa","abs_budget":.001,"fidelity_target":.999},
            "timing":{"reps":[{"storage":{"raw_state_bytes":800,"serialized_state_bytes":1000,"payload_bytes":900},
                                "verification":{"H":.998,"fidelity":.997,"norm":1.01}}]},
            "stats":{"encode_calls_lossy":3,"codec_prepare_ms":.25}}}
        row=summary.summarize_row(record)
        self.assertEqual(row["compression_ratio"],.8)
        self.assertEqual(row["H"],.998)
        self.assertEqual(row["status"],"accuracy_failed")
        self.assertEqual(row["encode_calls_lossy"],3)
        self.assertEqual(row["codec_prepare_ms"],.25)
        self.assertIsNone(row["wall_median_ms"])
        with self.assertRaises(ValueError):
            summary.summarize_row({"status":"success","runner_record":{}})

    @staticmethod
    def record(h=.9995, passed=True, raw=8*2**20, stored=100):
        return {'timing': {'reps': [{'wall_ms': 2.5,
                                    'storage': {'raw_state_bytes': raw, 'serialized_state_bytes': stored,
                                                'payload_bytes': 0},
                                    'verification': {'mode': 'ref-h', 'ran': True,
                                                     'evaluated': True, 'H': h, 'passed': passed}}]}}

    def test_zero_payload_still_counts_header_and_uses_fp32_numerator(self):
        sample = bench.extract_samples(self.record(), 1, 20, .999)[0]
        self.assertEqual(sample['stored_bytes'], 100)
        self.assertEqual(sample['compression_ratio'], 8*2**20/100)
        with self.assertRaises(ValueError):
            bench.extract_samples(self.record(raw=16*2**20), 1, 20, .999)
        with self.assertRaises(ValueError):
            bench.extract_samples(self.record(stored=0), 1, 20, .999)

    def test_h_failed_measurement_is_retained_but_not_eligible(self):
        sample = bench.extract_samples(self.record(h=.998, passed=False), 1, 20, .999)[0]
        self.assertFalse(sample['quality_eligible'])
        self.assertEqual(sample['H'], .998)
        with self.assertRaises(ValueError):
            bench.extract_samples(self.record(h=.998, passed=True), 1, 20, .999)

    def test_missing_or_nonfinite_repeats_cannot_be_success(self):
        with self.assertRaises(ValueError):
            bench.extract_samples(self.record(), 5, 20, .999)
        with self.assertRaises(ValueError):
            bench.extract_samples(self.record(h=math.nan), 1, 20, .999)

    def test_success_json_cannot_hide_process_failure(self):
        status, reason = bench.classify_outcome(42, '', {'run': {'status': 'success'}}, False)
        self.assertEqual(status, 'runtime_error')
        self.assertNotEqual(reason, '')

    def test_native_stage_count_and_h_only_verification_are_required(self):
        record = self.record()
        record['timing']['reps'][0]['codec_work'] = {'encode_rounds': 2}
        self.assertEqual(len(bench.extract_samples(record, 1, 20, .999, expected_stages=1)), 1)
        record['timing']['reps'][0]['codec_work']['encode_rounds'] = 3
        with self.assertRaises(ValueError):
            bench.extract_samples(record, 1, 20, .999, expected_stages=1)
        record['timing']['reps'][0]['verification']['mode'] = 'ref'
        with self.assertRaises(ValueError):
            bench.extract_samples(record, 1, 20, .999)

    def test_native_defaults_profile_and_original_budget_are_checked(self):
        args=argparse.Namespace(warmup=1,repeats=5,abs_budget=.001)
        config={"id":"rss-soa"}
        plan={"block_qubits":16,"group_qubits":20,"num_qubits":20}
        actual={"fidelity_profile":"rss-soa","abs_budget":.001,"fidelity_target":.999,
                "fidelity_accumulation":"rss_empirical","fidelity_layout":"planar","workspace_layout":"soa",
                "block_qubits":16,"group_qubits":20,"requested_block_qubits":0,"requested_group_qubits":0,
                "aggregate_blocks":8,"aggregate_bytes":4<<20,"device_memory_budget_mb":0,
                "host_memory_budget_mb":0,"window_host_budget_mb":0,"warmup":1,"repeats":5,
                "queries":0,"verify_mode":"ref-h","fidelity_min":None,"norm_tol":None}
        record={"config":actual,"session":{"ranks":1}}
        bench.validate_config(record,config,args,plan)
        for key,bad in [("requested_group_qubits",20),("aggregate_blocks",64),
                        ("abs_budget",.002),("fidelity_target",.998),("workspace_layout","aos"),
                        ("fidelity_profile","triangle-soa"),("norm_tol",1e-3)]:
            original=actual[key];actual[key]=bad
            with self.subTest(key=key),self.assertRaises(ValueError):
                bench.validate_config(record,config,args,plan)
            actual[key]=original

    def test_hierarchy_does_not_weight_large_subfamily_more(self):
        jobs = [{'case': f'a{i}', 'subfamily': 'a', 'structural_stratum': 'a1'} for i in range(10)]
        jobs += [{'case': 'b0', 'subfamily': 'b', 'structural_stratum': 'b1'}]
        weights = bench.hierarchical_weights(jobs)
        self.assertAlmostEqual(sum(weights.values()), 1)
        self.assertEqual(weights['b0'], .5)
        self.assertEqual(weights['a0'], .05)

    def test_aggregate_inverts_storage_fraction_not_mean_of_ratios(self):
        jobs = {c: {'case': c, 'subfamily': c, 'structural_stratum': c} for c in ('a', 'b')}
        items = [{'case': 'a', 'storage_fraction_mean': .001, 'wall_median_ms': 1, 'H_min': .999},
                 {'case': 'b', 'storage_fraction_mean': 1, 'wall_median_ms': 3, 'H_min': 1}]
        result = bench.aggregate(items, jobs)
        self.assertAlmostEqual(result['compression_ratio'], 2/1.001)
        self.assertEqual(result['weighted_wall_median_ms'], 2)
        self.assertNotAlmostEqual(result['compression_ratio'], (1000+1)/2)

    def test_failed_outputs_have_no_fabricated_summary_measurements(self):
        job = {'case': 'a', 'family': 'BV', 'view': 'primary', 'parameter_status': 'standard_algorithm',
               'subfamily': 'bv', 'structural_stratum': 'hidden-string'}
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(results=directory)
            bench.atomic_json(Path(directory)/'records/a.triangle-aos.json',
                              {'case': 'a', 'family': 'BV', 'schema':'compqsim.corpus-point/2', 'config_id':'triangle-aos', 'status': 'runtime_error', 'failure_reason': 'failed',
                               'samples': []})
            bench.summarize(args, [job])
            import json
            summary = json.loads((Path(directory)/'summary.json').read_text())
            group = next(g for g in summary['groups'] if g['config_id'] == 'triangle-aos')
            self.assertEqual(group['measured'], 0)
            self.assertEqual(group['all_measured'], {})


if __name__ == '__main__':
    unittest.main()
