#!/usr/bin/env bash
# Real 4-combination CMake capability & factory uniqueness guard (HIP={OFF,ON} x MPI={OFF,ON}).
# Configures all 4 build combinations in an isolated temp directory and verifies
# the actual CMake-evaluated target SOURCES against the single canonical factory matrix.
set -euo pipefail

repo="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
tmp="$(mktemp -d /tmp/compqsim_build_matrix.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT

if [[ -f /opt/dtk/env.sh ]]; then
  # shellcheck disable=SC1091
  source /opt/dtk/env.sh >/dev/null 2>&1 || true
fi
if [[ -d /opt/mpi/bin ]]; then
  export PATH="/opt/mpi/bin:$PATH"
fi

python3 - "$repo" "$tmp" <<'INNER_PY'
import json, os, subprocess, sys

repo, tmp = sys.argv[1], sys.argv[2]

HIP_STUBS = {
    "src/backend/execution_context_stub.cpp",
    "src/memory/device_allocator_stub.cpp",
}
HIP_IMPLS = {
    "src/backend/hip/session/execution_context.hip",
    "src/backend/hip/session/device_allocator.hip",
    "src/backend/hip/session/context_devices.hip",
}
MPI_STUBS = {
    "src/runtime/execution_session_stub.cpp",
    "src/runtime/result_stub.cpp",
    "src/runtime/simulate_stub.cpp",
}
MPI_IMPLS = {
    "src/communication/mpi_session.cpp",
    "src/runtime/distributed_result.cpp",
    "src/runtime/distributed_simulator.cpp",
}
BULK_STUB = {"src/communication/device_bulk_transport_stub.cpp"}
BULK_IMPL = {"src/backend/hip/comm/rccl_transport.hip"}

ALL_GUARDED = HIP_STUBS | HIP_IMPLS | MPI_STUBS | MPI_IMPLS | BULK_STUB | BULK_IMPL

MATRIX = [
    ("OFF", "OFF"),
    ("OFF", "ON"),
    ("ON",  "OFF"),
    ("ON",  "ON"),
]

errors = []
for hip, mpi in MATRIX:
    bdir = os.path.join(tmp, f"hip_{hip}_mpi_{mpi}")
    cmd = [
        "cmake", "-S", repo, "-B", bdir, "-G", "Ninja",
        f"-DCOMPQSIM_BUILD_HIP={hip}",
        f"-DCOMPQSIM_WITH_MPI={mpi}",
        "-DCOMPQSIM_WITH_TESTS=OFF",
        "-DCOMPQSIM_WITH_EXAMPLES=OFF",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        errors.append(f"({hip},{mpi}): CMake configure failed:\n{res.stderr.strip()}")
        continue
    mpath = os.path.join(bdir, "compqsim_capability_manifest.json")
    if not os.path.exists(mpath):
        errors.append(f"({hip},{mpi}): missing compqsim_capability_manifest.json")
        continue
    m = json.loads(open(mpath).read())
    has_t = m["has_target"]
    tgts = {k: set(v) for k, v in m["targets"].items()}

    want_hip = (hip == "ON")
    want_mpi = (mpi == "ON")

    if has_t["compqsim_hip"] != want_hip:
        errors.append(f"({hip},{mpi}): compqsim_hip target existence={has_t['compqsim_hip']}, expected {want_hip}")
    if has_t["compqsim_dist"] != want_mpi:
        errors.append(f"({hip},{mpi}): compqsim_dist target existence={has_t['compqsim_dist']}, expected {want_mpi}")

    exp_core = set()
    exp_hip = set()
    exp_dist = set()
    if want_hip:
        exp_hip |= HIP_IMPLS
    else:
        exp_core |= HIP_STUBS
    if want_mpi:
        exp_dist |= MPI_IMPLS
        if want_hip:
            exp_hip |= BULK_IMPL
        else:
            exp_dist |= BULK_STUB
    else:
        exp_core |= MPI_STUBS

    for tname, exp in [("compqsim", exp_core), ("compqsim_hip", exp_hip), ("compqsim_dist", exp_dist)]:
        actual = tgts[tname] & ALL_GUARDED
        if actual != exp:
            missing = sorted(exp - actual)
            extra = sorted(actual - exp)
            errors.append(f"({hip},{mpi}) target {tname}: missing={missing}, unexpected={extra}")

if errors:
    print("check_build_matrix: FAIL - capability/factory matrix violation:", file=sys.stderr)
    for e in errors:
        print(f"  {e}", file=sys.stderr)
    sys.exit(1)

print("check_build_matrix: OK (all 4 HIP x MPI build combinations verified)")
INNER_PY
