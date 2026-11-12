#!/usr/bin/env bash
# 批量查询预算拒绝验收:44,000 个位置的输出+索引租约超过 1 MiB,驱动必须在
# amplitudes 执行段以 MPI_Abort 终止,而不是漏计分组索引后成功返回。
# 用法: query_budget_batch_test.sh <driver-executable>
set -u

exe="${1:?用法: query_budget_batch_test.sh <driver-executable>}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log="$(mktemp "${TMPDIR:-/tmp}/compqsim-query-batch-budget.XXXXXX")"
trap 'rm -f "$log"' EXIT

set +e
bash "$here/run_mpi.sh" 1 "$exe" batch-over-budget >"$log" 2>&1
rc=$?
set -e

if [[ $rc -eq 0 ]]; then
  echo "query_budget_batch_test: expected an abort, driver exited 0" >&2
  sed -n '1,120p' "$log" >&2
  exit 1
fi
if grep -q "query unexpectedly returned" "$log"; then
  echo "query_budget_batch_test: query returned instead of rejecting the batch" >&2
  sed -n '1,120p' "$log" >&2
  exit 1
fi
if ! grep -q "unrecoverable query failure in amplitudes: .*host memory budget exceeded" "$log"; then
  echo "query_budget_batch_test: missing batch budget rejection marker" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi

echo "query_budget_batch_test: PASS (rc=$rc, rejection observed)"
