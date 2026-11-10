#!/usr/bin/env bash
# Two-rank QASM failures must exit uniformly before simulation (no GPU needed).
# Usage: mpi_input_tests.sh <cli-binary> <run_mpi-wrapper>
set -eu

cli="$1"
wrapper="$2"
tmp="$(mktemp -d "$PWD/cli-mpi-input.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
: > "$tmp/empty.qasm"
mkdir "$tmp/read-error"
printf 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0]\nx q[1];\n' > "$tmp/bad-syntax.qasm"

expect_input_error() {
  local name="$1" path="$2" message="$3" rc=0
  bash "$wrapper" 2 "$cli" --qasm "$path" --simulate > "$tmp/output" 2>&1 || rc=$?
  if [[ "$rc" -ne 2 ]] ||
      ! grep -Fq -- "$message" "$tmp/output" ||
      ! grep -Fq -- '[rank 0] compqsim_cli:' "$tmp/output" ||
      ! grep -Fq -- '[rank 1] compqsim_cli:' "$tmp/output"; then
    echo "FAIL $name: expected both ranks to report input error and exit 2; got $rc"
    cat "$tmp/output"
    exit 1
  fi
  echo "PASS $name: both ranks exited 2"
}

expect_input_error missing "$tmp/missing.qasm" "cannot open file"
expect_input_error empty "$tmp/empty.qasm" "empty file"
expect_input_error read-error "$tmp/read-error" "cannot read file"
# Successful text broadcast must still deliver the same parser error to both ranks.
expect_input_error bad-syntax "$tmp/bad-syntax.qasm" "bad-syntax.qasm:5:1:"
