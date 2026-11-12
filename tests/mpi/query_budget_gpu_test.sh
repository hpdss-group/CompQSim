#!/usr/bin/env bash
# Device Raw / native query-budget rejection: the driver must abort before the
# cache allocation, not return a value.
# 用法: query_budget_gpu_test.sh <driver> <device-raw|native>
set -u

exe="${1:?用法: query_budget_gpu_test.sh <driver> <device-raw|native>}"
mode="${2:?用法: query_budget_gpu_test.sh <driver> <device-raw|native>}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log="$(mktemp "${TMPDIR:-/tmp}/compqsim-query-budget-gpu.XXXXXX")"
trap 'rm -f "$log"' EXIT

set +e
bash "$here/run_mpi.sh" 1 "$exe" "$mode" >"$log" 2>&1
rc=$?
set -e

if [[ $rc -eq 0 ]]; then
  echo "query_budget_gpu_test: expected an abort, driver exited 0" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
if grep -q "query unexpectedly returned" "$log"; then
  echo "query_budget_gpu_test: query returned instead of rejecting the cache" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
if ! grep -q "QUERY-BUDGET-GPU-DRIVER mode=${mode}" "$log"; then
  echo "query_budget_gpu_test: missing driver marker for ${mode}" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi
if ! grep -q "unrecoverable query failure in amplitude: .*host memory budget exceeded" "$log"; then
  echo "query_budget_gpu_test: missing query budget rejection marker" >&2
  sed -n '1,160p' "$log" >&2
  exit 1
fi

echo "query_budget_gpu_test: PASS (${mode}, rc=${rc})"
