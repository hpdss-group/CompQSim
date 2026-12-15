#!/usr/bin/env bash
# MPI 返回码拒绝验收:驱动以无效 root 广播且会话装 MPI_ERRORS_RETURN;
# 旧实现吞 rc 静默返回,新实现必须作业级中止且留下诊断标记。
# 用法: mpi_rc_test.sh <driver-executable>
set -u

exe="${1:?用法: mpi_rc_test.sh <driver-executable>}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log="$(mktemp "${TMPDIR:-/tmp}/compqsim-mpi-rc.XXXXXX")"
trap 'rm -f "$log"' EXIT

set +e
bash "$here/run_mpi.sh" 2 "$exe" >"$log" 2>&1
rc=$?
set -e

if [[ $rc -eq 0 ]]; then
  echo "mpi_rc_test: expected an abort, driver exited 0" >&2
  sed -n '1,120p' "$log" >&2
  exit 1
fi
if grep -q "rc swallowed" "$log"; then
  echo "mpi_rc_test: broadcast_bytes returned instead of failing on MPI rc" >&2
  sed -n '1,120p' "$log" >&2
  exit 1
fi
if ! grep -q "MPI call failed" "$log"; then
  echo "mpi_rc_test: missing MPI rc failure marker" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi

echo "mpi_rc_test: PASS (rc=$rc, MPI rc failure observed)"
