#!/usr/bin/env bash
# CLI 集成测试：退出码与关键输出行。用法: cli_tests.sh <cli-binary> <data-dir>
set -u

cli="$1"
data="$2"
mode="${3:-full}"  # cpu-only validates parsing/front-end without simulation
pass=0
fail=0
last_out=""
last_err=""

expect_status() {  # desc want_status cmd...
  local desc="$1" want="$2"
  shift 2
  local err_file status
  err_file="$(mktemp)"
  last_out="$("$@" 2>"$err_file")"
  status=$?
  last_err="$(cat "$err_file")"
  rm -f "$err_file"
  if [[ "$status" -ne "$want" ]]; then
    echo "FAIL ($desc): exit $status, want $want"
    echo "  stderr: $last_err"
    fail=$((fail + 1))
  else
    pass=$((pass + 1))
  fi
}

expect_in() {  # desc substring haystack_var
  local desc="$1" needle="$2" haystack="$3"
  if [[ "$haystack" != *"$needle"* ]]; then
    echo "FAIL ($desc): output missing '$needle'"
    fail=$((fail + 1))
  else
    pass=$((pass + 1))
  fi
}

expect_fp32_norm() {
  local desc="$1"
  if awk '/^norm:/ { n=$2; found=1 } END { d=n-1; if(d<0)d=-d; exit !(found && d <= 1e-5) }' <<<"$last_out"; then
    pass=$((pass + 1))
  else
    echo "FAIL ($desc): expected finite norm within 1e-5 of one"
    fail=$((fail + 1))
  fi
}

bell="$data/qasm/bell.qasm"

expect_status "help exits 0" 0 "$cli" --help
expect_in "help mentions --qasm" "--qasm" "$last_out"
expect_in "help documents error controls" "--error-control abs|rms|fidelity" "$last_out"
expect_in "help documents default codec" "Defaults: pfpl_raw" "$last_out"
expect_status "no args prints help" 0 "$cli"
expect_status "version exits 0" 0 "$cli" --version
expect_status "help rejects extra args" 2 "$cli" --help extra
expect_status "unknown option exits 2" 2 "$cli" --bogus
expect_status "action without --qasm exits 2" 2 "$cli" --check-circuit
expect_status "--qasm without action exits 2" 2 "$cli" --qasm "$bell"
expect_status "--qasm with extra arg exits 2" 2 "$cli" --qasm "$bell" --check-circuit extra
expect_status "--qasm with bad action exits 2" 2 "$cli" --qasm "$bell" --bogus
expect_status "missing file exits 2" 2 "$cli" --qasm "$data/qasm/nope.qasm" --check-circuit

expect_status "check-circuit on bell exits 0" 0 "$cli" --qasm "$bell" --check-circuit
expect_in "summary has qubits" "qubits: 2" "$last_out"
expect_in "summary has clbits" "clbits: 2" "$last_out"
expect_in "summary has gate counts" "gates: H=1 CX=1" "$last_out"
expect_in "summary has readouts" "readouts: 2" "$last_out"
expect_in "summary reports validation ok" "validation: OK" "$last_out"

expect_status "dump-circuit on bell exits 0" 0 "$cli" --qasm "$bell" --dump-circuit
expect_in "dump lists first op" "op[0] H q[0]" "$last_out"
expect_in "dump lists second op" "op[1] CX q[0],q[1]" "$last_out"
expect_in "dump lists readout mapping" "readout[0] q[0] -> c[0]" "$last_out"

expect_status "syntax error file exits 2" 2 "$cli" --qasm "$data/qasm/bad_syntax.qasm" \
  --check-circuit
expect_in "syntax error carries location" ":5:1:" "$last_err"
expect_status "unsupported if exits 2" 2 "$cli" --qasm "$data/qasm/reject/if_3q.qasm" \
  --check-circuit
expect_in "if error carries location" ":11:1:" "$last_err"

expect_status "unknown error control" 2 "$cli" --qasm "$bell" --simulate --error-control unknown
expect_in "unknown control diagnostic" "unknown --error-control" "$last_err"
expect_status "missing error control value" 2 "$cli" --qasm "$bell" --simulate --error-control
expect_in "missing control diagnostic" "missing value" "$last_err"
expect_status "ABS conflicts with fidelity" 2 "$cli" --qasm "$bell" --simulate --abs-error-bound 1e-6 --error-control fidelity
expect_in "ABS conflict diagnostic" "conflicts" "$last_err"
expect_status "ABS conflicts with RMS in reverse order" 2 "$cli" --qasm "$bell" --simulate --error-control rms --abs-error-bound 1e-6
expect_in "reverse conflict diagnostic" "conflicts" "$last_err"
expect_status "reject nonfinite RMS tolerance" 2 "$cli" --qasm "$bell" --simulate --rms-tolerance nan
expect_status "reject malformed numeric suffix" 2 "$cli" --qasm "$bell" --simulate --fidelity-target 0.999junk
expect_status "reject impossible fidelity" 2 "$cli" --qasm "$bell" --simulate --fidelity-target 1.1
expect_status "reject zero RMS tolerance" 2 "$cli" --qasm "$bell" --simulate --error-control rms --rms-tolerance 0
expect_status "reject negative block size" 2 "$cli" --qasm "$bell" --simulate --block-qubits -1

if [[ "$mode" == "cpu-only" ]]; then
  expect_status "valid RMS reaches unavailable runtime" 2 "$cli" --qasm "$bell" --simulate --codec pfpl_raw --error-control rms --rms-tolerance 1e-3
  expect_in "valid RMS parsed" "requires HIP and MPI support" "$last_err"
  expect_status "legacy ABS selects ABS" 2 "$cli" --qasm "$bell" --simulate --codec hipsz --abs-error-bound 1e-6
  expect_in "legacy ABS parsed" "requires HIP and MPI support" "$last_err"
else

# --simulate 主路径:小电路进真实引擎,退出码 0 且输出范数行(此前
# 只测了 --check-circuit/--dump-circuit 与报错路径)。
expect_status "simulate bell exit 0" 0 "$cli" --qasm "$bell" --simulate --codec raw
expect_fp32_norm "simulate prints norm"
expect_status "simulate hipsz exit 0" 0 "$cli" --qasm "$bell" --simulate --codec hipsz --abs-error-bound 1e-6
expect_fp32_norm "simulate hipsz norm"
expect_in "legacy ABS reports selected control" "control=abs" "$last_out"
expect_status "default fidelity simulation" 0 "$cli" --qasm "$bell" --simulate
expect_in "default control reported" "codec=pfpl_raw control=fidelity" "$last_out"
expect_status "explicit RMS simulation" 0 "$cli" --qasm "$bell" --simulate --codec pfpl_raw --error-control rms --rms-tolerance 1e-3
expect_in "RMS control reported" "control=rms" "$last_out"
expect_in "compression statistics reported" "compression:" "$last_out"
fi

echo "cli_tests: $pass passed, $fail failed"
[[ "$fail" -eq 0 ]]
