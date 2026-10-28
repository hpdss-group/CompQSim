#!/usr/bin/env python3
"""Audit the separate direction 1/3/4 attempts without promoting their models."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build/research-directions"


def read(path):
    return json.loads((OUT / path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    checks = []

    def check(name, value):
        checks.append({"name": name, "passed": bool(value)})
        if not value:
            raise AssertionError(name)

    base = read("real-pfpl-scales/results.json")
    constrained = read("real-pfpl-constrained/results.json")
    check("real PFPL matrices completed", base["completed"] and constrained["completed"])
    check("snapshot matrix sizes", len(base["rows"]) == 75 and len(constrained["rows"]) == 45)
    check("constrained candidates preserve ABS",
          all(r["metrics"]["strict_abs_pass"] for r in constrained["rows"]))
    baseline = {(r["case"], r["epsilon"]): r for r in base["rows"] if r["mode"] == "baseline"}
    for row in constrained["rows"]:
        old = baseline[row["case"], row["epsilon"]]
        check("same native reconstruction: " + row["case"] + "/" + str(row["epsilon"]) + "/" + row["mode"],
              row["decoded_sha256"] == old["decoded_sha256"] and
              row["native_snapshot_bytes"] == old["native_snapshot_bytes"])
        check("candidate fields counted: " + str(len(checks)),
              row["candidate_bytes"] == row["native_snapshot_bytes"] + row["scale_bytes"])
    for folder, record in [("real-pfpl-scales", base), ("real-pfpl-constrained", constrained)]:
        check(folder + " executed source snapshot",
              sha(OUT / folder / "real_pfpl_scale.source.py") == record["metadata"]["script_sha256"])

    d3 = read("direction3/audit.json")
    check("low-rank audit", d3["status"] == "PASS" and d3["audited_stages"] == 48)
    d4root = "direction4/attempt-no-bv-01/"
    d4 = read(d4root + "summary.json")
    joint = read(d4root + "joint-envelope-summary.json")
    independent = read(d4root + "independent-audit.json")
    check("independent model audit", independent["checks_failed"] == 0)
    manifest = read(d4root + "manifest.json")
    check("no BV in valid model manifest", all(r["family"] != "BV" and
          not r["case"].startswith("bv_") for r in manifest))
    native = read(d4root + "native/summary.json")
    check("native model matrix size", native["point_count"] == 16)
    check("no BV in native attempts", all(r["family"] != "BV" and
          not r["case"].startswith("bv_") for r in native["results"]))
    candidate = [r for r in native["results"] if r["policy"] == "learned_joint_envelope"]
    check("native candidate H", len(candidate) == 8 and all(r["H"] >= .999 for r in candidate))
    for row in native["results"]:
        record = read(d4root + "native/" + row["case"] + "." + row["policy"] + ".json")
        check("H identity: " + row["case"] + "/" + row["policy"],
              abs(row["H"] - (1 - abs(row["G2"] - 1))) <= 1e-14)
        check("one request per cut: " + row["case"] + "/" + row["policy"],
              len(record["trace"]) == 12 and all(s["native_blocks"] + s["raw_blocks"] +
                  s["zero_blocks"] == 1 for s in record["trace"]))
    frozen = json.loads((ROOT / "build/adaptive-aos-calibrated/manifest.json").read_text())
    check("production runner unchanged", sha(frozen["runner"]) == frozen["runner_sha256"])
    branch = subprocess.check_output(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT),
                                      "branch", "--show-current"], text=True).strip()
    check("authorized feature branch", branch == "feat/fidelity-adaptive")
    provenance = {str(p.relative_to(ROOT)): sha(p) for p in sorted((ROOT / "benchmark/research").glob("*"))
                  if p.suffix in (".py", ".hip")}
    provenance["CMakeLists.txt"] = sha(ROOT / "CMakeLists.txt")
    provenance["build/dtk-hip-release/compqsim_research_roundtrip"] = sha(
        ROOT / "build/dtk-hip-release/compqsim_research_roundtrip")
    (OUT / "source-provenance.json").write_text(json.dumps({"branch": branch, "files": provenance}, indent=2) + "\n")
    report = {"status": "PASS", "checks": checks,
              "scope": "isolated research; no production controller or native circuit planner changed",
              "direction1": {"real_snapshot_states": 3, "tolerances": 5,
                  "constrained_ABS_pass": True, "production_packet_format_implemented": False},
              "direction3": {"points": d3["independent_records"], "stages": d3["audited_stages"],
                  "improved_final_H_bounds": d3["successful_final_H_improvements"]},
              "direction4": {"valid_attempt": d4root, "cases": d4["cases"],
                  "CPU_joint_H_failures": joint["H_failures"], "CPU_joint_min_H": joint["min_H"],
                  "empirical_envelope_violations": joint["norm_envelope_violations"],
                  "native_candidate_H_failures": sum(r["H"] < .999 for r in candidate),
                  "native_candidate_min_H": min(r["H"] for r in candidate),
                  "excluded_attempt": "older direction4 root artifacts included BV; excluded, not used by valid models"},
              "limitations": ["small-circuit research cuts are not native production stages",
                  "CPU approximation results are not actual PFPL packet ratios",
                  "native direction4 uses CPU gates and is not production end-to-end timing",
                  "empirical model is not a deterministic or probabilistic certificate",
                  "native conservative proposal has no production accept/retry and can fail H"]}
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "checks": len(checks), "source_files": len(provenance)}))


if __name__ == "__main__":
    main()
