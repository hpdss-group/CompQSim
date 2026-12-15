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
expect_in "help documents four profiles" "triangle-aos, triangle-soa, rss-aos, rss-soa" "$last_out"
expect_in "help documents native codec" "Codec: native (default)" "$last_out"
expect_in "help documents default budget" "Defaults: triangle-aos, fidelity budget 0.001" "$last_out"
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

for flag in --mode --hipsz-layout --error-control --abs-error-bound --eb --epsilon \
            --rms-tolerance --fidelity-target --h-min --fidelity-proposal --fidelity-layout \
            --fidelity-predictor --fidelity-abs-bound; do
  expect_status "retired $flag exits2" 2 "$cli" --qasm "$bell" --simulate "$flag" old
  expect_in "retired $flag diagnostic" "retired compression option" "$last_err"
done
for codec in zero pfpl pfpl_raw pfpl_xor pcodec hipsz unknown; do
  expect_status "unsupported codec $codec" 2 "$cli" --qasm "$bell" --simulate --codec "$codec"
  expect_in "unsupported codec diagnostic" "unknown --codec" "$last_err"
done
expect_status "missing codec value" 2 "$cli" --qasm "$bell" --simulate --codec
expect_status "duplicate codec" 2 "$cli" --qasm "$bell" --simulate --codec native --codec native
expect_status "unknown profile" 2 "$cli" --qasm "$bell" --simulate --fidelity-profile unknown
expect_status "missing profile value" 2 "$cli" --qasm "$bell" --simulate --fidelity-profile
expect_status "duplicate profile" 2 "$cli" --qasm "$bell" --simulate --fidelity-profile triangle-aos --fidelity-profile rss-soa
expect_status "duplicate budget" 2 "$cli" --qasm "$bell" --simulate --fidelity-budget .001 --fidelity-budget .002
for budget in nan inf .001x -.001 1 1e-20; do
  expect_status "invalid budget $budget" 2 "$cli" --qasm "$bell" --simulate --fidelity-budget "$budget"
done
expect_status "reject negative block size" 2 "$cli" --qasm "$bell" --simulate --block-qubits -1

# CLI smoke covers every selector; codec numerics belong to device integration tests.
for profile in triangle-aos triangle-soa rss-aos rss-soa; do
  if [[ "$mode" == "cpu-only" ]]; then
    expect_status "valid $profile parsed without runtime" 2 "$cli" --qasm "$bell" --simulate --fidelity-profile "$profile" --codec native --fidelity-budget .001
    expect_in "valid $profile reaches runtime guard" "requires HIP and MPI support" "$last_err"
  else
    expect_status "simulate $profile exits0" 0 "$cli" --qasm "$bell" --simulate --fidelity-profile "$profile" --codec native --fidelity-budget .001
    expect_fp32_norm "$profile prints norm"
    expect_in "$profile selected" "profile=$profile codec=native" "$last_out"
    expect_in "$profile compression statistics" "compression:" "$last_out"
  fi
done
if [[ "$mode" == "cpu-only" ]]; then
  expect_status "zero budget parsed" 2 "$cli" --qasm "$bell" --simulate --fidelity-budget 0
  expect_in "zero budget reaches runtime guard" "requires HIP and MPI support" "$last_err"
  expect_status "raw codec parsed" 2 "$cli" --qasm "$bell" --simulate --codec raw
  expect_in "raw codec reaches runtime guard" "requires HIP and MPI support" "$last_err"
else
  expect_status "default profile simulation" 0 env -u COMPQSIM_TIMING "$cli" --qasm "$bell" --simulate
  expect_in "default profile reported" "profile=triangle-aos" "$last_out"
  expect_in "default codec reported" "codec=native" "$last_out"
  if [[ "$last_out" != *timing_segments_ms:* ]]; then
    pass=$((pass + 1))
  else
    echo "FAIL (default timing): diagnostic line must be absent"
    fail=$((fail + 1))
  fi
  # Upstream semantics: presence enables timing, even when the value is "0".
  expect_status "zero budget native is a clean config error" 2 "$cli" --qasm "$bell" --simulate --fidelity-budget 0
  expect_in "zero budget native diagnostic" "fidelity_error_budget" "$last_err"
  expect_status "raw codec simulates without HIP native codec" 0 "$cli" --qasm "$bell" --simulate --codec raw
  expect_fp32_norm "raw codec norm"
  expect_status "zero-budget exact uses raw" 0 env COMPQSIM_TIMING=0 "$cli" --qasm "$bell" --simulate --codec raw --fidelity-budget 0
  expect_fp32_norm "zero budget norm"
  if [[ "$(grep -Ec '^timing_segments_ms: simulate=[0-9]+\.[0-9]+ norm=[0-9]+\.[0-9]+$' <<<"$last_out")" -eq 1 ]]; then
    pass=$((pass + 1))
  else
    echo "FAIL (enabled timing): expected one finite nonnegative simulate/norm line"
    fail=$((fail + 1))
  fi
fi

echo "cli_tests: $pass passed, $fail failed"
[[ "$fail" -eq 0 ]]
