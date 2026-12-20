#!/usr/bin/env bash
# 期望中止验收(统一):驱动必须非零退出(作业级中止)、不得出现禁止子串、
# 且必须留下全部必需标记(正则)。四处原克隆脚本(mpi_rc/query_budget/
# query_budget_batch/query_budget_gpu)合一于此,标记口径逐项保留。
# 用法: expect_abort.sh <np> <driver-executable> [driver-args...] -- \
#         <forbidden-substring> <required-regex> [required-regex...]
set -u

np="${1:?用法: expect_abort.sh <np> <exe> [args...] -- <禁止子串> <必需正则...>}"
exe="${2:?用法: expect_abort.sh <np> <exe> [args...] -- <禁止子串> <必需正则...>}"
shift 2
driver_args=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
  driver_args+=("$1")
  shift
done
if [[ $# -lt 3 ]]; then
  echo "expect_abort: usage: expect_abort.sh <np> <exe> [args...] -- <禁止子串> <必需正则...>" >&2
  exit 2
fi
shift  # 丢弃 --
forbidden="$1"
shift
required=("$@")

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log="$(mktemp "${TMPDIR:-/tmp}/compqsim-expect-abort.XXXXXX")"
trap 'rm -f "$log"' EXIT

set +e
bash "$here/run_mpi.sh" "$np" "$exe" ${driver_args[@]+"${driver_args[@]}"} >"$log" 2>&1
rc=$?
set -e

if [[ $rc -eq 0 ]]; then
  echo "expect_abort: expected an abort, driver exited 0" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
if [[ $rc -eq 124 ]]; then
  echo "expect_abort: driver timed out (hanged) instead of aborting" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
if grep -qF "$forbidden" "$log"; then
  echo "expect_abort: forbidden marker present: $forbidden" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
for regex in "${required[@]}"; do
  if ! grep -qE "$regex" "$log"; then
    echo "expect_abort: missing required marker: $regex" >&2
    sed -n '1,160p' "$log" >&2
    exit 1
  fi
done

echo "expect_abort: PASS (rc=$rc)"
