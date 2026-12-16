"""Negative regressions for the multicard acceptance record checker."""
import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multicard_acceptance as acceptance


def valid_rep():
    trials = []
    for stage in range(acceptance.EXPECTED_STAGES):
        trials.append({
            "stage": stage,
            "exact": False,
            "exact_fallback": False,
            "gate_log_norm_ratio": 0.0,
            "codec_log_norm_ratio": 0.0,
            "angle": 0.0,
            "log_norm": 0.0,
            "relative_l2": 0.01,
            "native_planes": 1,
            "certificate_lower": 1.0,
            "certificate_upper": 1.0,
            "norm_gain_active": False,
            "input_reconstruction_gain": 1.0,
            "reconstruction_gain": 1.0,
            "unscaled_log_norm": 0.0,
            "norm_gain_log_norm_lower": 0.0,
            "norm_gain_log_norm_upper": 0.0,
        })
    gain = 0.9999
    unscaled = 0.01
    center = unscaled + 2.0 * math.log(gain)
    trials[3].update({
        "norm_gain_active": True,
        "reconstruction_gain": gain,
        "unscaled_log_norm": unscaled,
        "log_norm": center,
        "norm_gain_log_norm_lower": center - 1e-4,
        "norm_gain_log_norm_upper": center + 1e-4,
    })
    trials[4]["input_reconstruction_gain"] = gain
    return {
        "verification": {
            "mode": "ref", "ran": True, "evaluated": True, "passed": True,
            "H": 0.9995, "F": 0.99995, "norm": 1.0, "phase": 0.0,
        },
        "compression_trials": trials,
        "stage_storage": [{"stage": stage} for stage in range(acceptance.EXPECTED_STAGES)],
        "codec_work": {"native_compress_calls": 1},
        "storage": {"raw_state_bytes": 8 * (1 << 20), "serialized_state_bytes": 100},
    }


class MulticardAcceptanceTests(unittest.TestCase):
    def inspect(self, rep):
        return acceptance.inspect_rep(rep, "triangle-aos", 0.001, 100)

    def test_valid_record_passes(self):
        result = self.inspect(valid_rep())
        self.assertTrue(result["passed"], result["checks"])

    def test_runner_identity_rejects_substituted_matrix_record(self):
        record = {
            "session": {"ranks": 1},
            "config": {
                **acceptance.profile_config("rss-aos"),
                "block_qubits": 16,
                "group_qubits": 18,
                "fidelity_budget": 0.001,
                "fidelity_target": 0.999,
                "verify_mode": "ref",
            },
        }
        self.assertEqual(acceptance.runner_identity_errors(
            record, 1, "rss-aos", 16, 18, 0.001), [])
        errors = acceptance.runner_identity_errors(
            record, 2, "rss-soa", 16, 18, 0.001)
        self.assertTrue(any(error.startswith("session.ranks=") for error in errors), errors)
        self.assertTrue(any(error.startswith("config.fidelity_profile=") for error in errors), errors)
        self.assertTrue(any(error.startswith("config.workspace_layout=") for error in errors), errors)
        self.assertTrue(any(error.startswith("config.fidelity_layout=") for error in errors), errors)

    def test_tampered_metrics_and_gain_certificates_fail(self):
        def retype_gain_false_and_drop_gain_bounds(rep):
            trial = rep["compression_trials"][3]
            trial["norm_gain_active"] = False
            del trial["norm_gain_log_norm_lower"]
            del trial["norm_gain_log_norm_upper"]

        def string_gain_active(rep):
            rep["compression_trials"][3]["norm_gain_active"] = "true"

        tampers = {
            "H above domain": lambda r: r["verification"].update(H=2.0, passed=True),
            "H boolean": lambda r: r["verification"].update(H=True, passed=True),
            "H string": lambda r: r["verification"].update(H="0.9995", passed=True),
            "F above domain": lambda r: r["verification"].update(F=2.0),
            "gain flag string": string_gain_active,
            "gain flag false": lambda r: r["compression_trials"][3].update(
                norm_gain_active=False),
            "gain flag false without bounds": retype_gain_false_and_drop_gain_bounds,
            "missing gain bounds": lambda r: [
                r["compression_trials"][3].pop(k)
                for k in ("norm_gain_log_norm_lower", "norm_gain_log_norm_upper")],
            "reconstructed gain disagrees": lambda r: r["compression_trials"][3].update(
                reconstruction_gain=1.0, input_reconstruction_gain=1.0),
            "gain chain broken": lambda r: r["compression_trials"][3].update(
                reconstruction_gain=1.0),
            "stage certificate reversed": lambda r: r["compression_trials"][3].update(
                certificate_lower=1.1, certificate_upper=1.0),
            "verification did not run": lambda r: r["verification"].update(ran=False),
        }
        for name, mutate in tampers.items():
            with self.subTest(name=name):
                rep = copy.deepcopy(valid_rep())
                mutate(rep)
                result = self.inspect(rep)
                self.assertFalse(result["passed"], result["checks"])
                self.assertIn("stage_norm_certificate", result["checks"])
                self.assertTrue(any(
                    not ok for ok in result["checks"].values()))


if __name__ == "__main__":
    unittest.main()
