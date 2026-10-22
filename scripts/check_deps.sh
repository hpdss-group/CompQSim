#!/usr/bin/env bash
# 依赖方向守卫：HIP 头文件只允许出现在 src/backend/hip、src/codec（设备
# codec 实现层）、tests/hip 与 benchmark/（基准程序为 HIP 编译单元，属于
# 被守卫边界的一部分）；
# hipSZp 头文件（hipSZp.h / hipSZp/）只允许出现在 src/codec/hipszp 与
# tests/hip（codec 隔离点唯一）；
# MPI 头文件（mpi.h 等）只允许出现在 src/communication 与 tests/mpi
# （公开头与 core 数据模型保持 MPI-free）。
# 扫描范围含 utils/（其中的 baseline_dump 是链接 compqsim_dist 的编译单元）。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

violations=$(grep -rlE '#include[[:space:]]*[<"]hip/' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  | grep -v -E "^$root/src/backend/hip/|^$root/src/codec/|^$root/tests/hip/|^$root/benchmark/" || true)

if [[ -n "$violations" ]]; then
  echo "check_deps: FAIL - HIP includes outside src/backend/hip, src/codec, tests/hip and benchmark:" >&2
  echo "$violations" >&2
  exit 1
fi

hipszp_violations=$(grep -rlE '#include[[:space:]]*[<"]hipSZp(\.h|/)' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  | grep -v -E "^$root/src/codec/hipszp/|^$root/tests/hip/" || true)

if [[ -n "$hipszp_violations" ]]; then
  echo "check_deps: FAIL - hipSZp includes outside src/codec/hipszp and tests/hip:" >&2
  echo "$hipszp_violations" >&2
  exit 1
fi

mpi_violations=$(grep -rlE '#include[[:space:]]*[<"]mpi' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  | grep -v -E "^$root/src/communication/|^$root/tests/mpi/" || true)

if [[ -n "$mpi_violations" ]]; then
  echo "check_deps: FAIL - MPI includes outside src/communication and tests/mpi:" >&2
  echo "$mpi_violations" >&2
  exit 1
fi
echo "check_deps: OK (no HIP/hipSZp/MPI includes outside the guarded directories)"
