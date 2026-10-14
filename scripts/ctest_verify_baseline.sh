#!/usr/bin/env bash
# verify_baseline 的 ctest 包装(extended 腿):从 dump 二进制路径反推
# release 构建目录,按运行时可见卡数生成设备列表,调用分片调度复核。
# 用法: ctest_verify_baseline.sh <path-to-compqsim_baseline_dump>
set -o pipefail
dump_bin="${1:?usage: ctest_verify_baseline.sh <compqsim_baseline_dump>}"
rel_build="$(cd "$(dirname "$dump_bin")" && pwd)"
prof_build="$rel_build/../tmp-profiling"
cli="$rel_build/compqsim_cli"
if [[ ! -x "$cli" ]]; then
  echo "verify_baseline(ctest): missing $cli" >&2
  exit 2
fi
if [[ ! -x "$prof_build/compqsim_baseline_dump" ]]; then
  echo "verify_baseline(ctest): missing $prof_build/compqsim_baseline_dump (extended 档先备临时 profiling 构建)" >&2
  exit 2
fi
vis="$("$cli" --check-config | awk '/^devices \(runtime query\):/ {print $NF; exit}')"
if ! [[ "$vis" =~ ^[0-9]+$ ]] || (( vis < 1 )); then
  echo "verify_baseline(ctest): cannot determine visible device count" >&2
  exit 2
fi
export COMPQSIM_VERIFY_DEVICES="$(seq -s, 0 $((vis-1)))"
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/verify_baseline.sh" "$rel_build" "$prof_build"
