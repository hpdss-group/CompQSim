#!/usr/bin/env bash
# 期望中止验收(统一):驱动必须非零退出(作业级中止)、不得出现禁止子串、
# 且必须留下全部必需标记(正则)与统一 abort 标记。四处原克隆脚本
# (mpi_rc/query_budget/query_budget_batch/query_budget_gpu)合一于此,
# 标记口径逐项保留。日志可能含 NUL 字节,全部按二进制文本 grep。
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
if [[ $rc -eq 77 ]]; then
  echo "expect_abort: driver skipped (rc=77), not an abort" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
if grep -aqF "$forbidden" "$log"; then
  echo "expect_abort: forbidden marker present: $forbidden" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
# 启动/加载类失败不是目标故障的 abort:驱动不存在、动态库加载失败、
# launcher 启动失败均在此明确拒绝(与统一标记检查互为冗余防线)。
if grep -aqE 'error while loading shared libraries|No such file or directory|compqsim_mpi.*not.*found|prterun.*failed to start' "$log"; then
  echo "expect_abort: launcher/loader failure present, not a target abort" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
for regex in "${required[@]}"; do
  if ! grep -aqE "$regex" "$log"; then
    echo "expect_abort: missing required marker: $regex" >&2
    sed -n '1,160p' "$log" >&2
    exit 1
  fi
done
# 统一作业级终止证据:abort_job 在 MPI_Abort 前输出的固定标记。
if ! grep -aqE '\[rank [0-9]+\] compqsim: MPI_Abort\(42\)' "$log"; then
  echo "expect_abort: missing unified abort marker" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi

echo "expect_abort: PASS (rc=$rc)"
