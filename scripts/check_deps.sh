#!/usr/bin/env bash
# 依赖方向守卫：HIP 头文件只允许出现在 src/backend/hip、tests/hip 与 benchmark/
# （基准程序为 HIP 编译单元，属于被守卫边界的一部分）；
# hipSZ 头文件（hipSZ.h / hipSZ/）只允许出现在 src/backend/hip 与 tests/hip；
# MPI 头文件（mpi.h 等）只允许出现在 src/communication 与 tests/mpi
# （公开头与 core 数据模型保持 MPI-free，见 ADR 0008）。
# 扫描范围含 utils/（其中的 baseline_dump 是链接 compqsim_dist 的编译单元）。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

violations=$(grep -rlE '#include[[:space:]]*[<"]hip/' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  | grep -v -E "^$root/src/backend/hip/|^$root/tests/hip/|^$root/benchmark/" || true)

if [[ -n "$violations" ]]; then
  echo "check_deps: FAIL - HIP includes outside src/backend/hip, tests/hip and benchmark:" >&2
  echo "$violations" >&2
  exit 1
fi

hipsz_violations=$(grep -rlE '#include[[:space:]]*[<"]hipSZ(\.h|/)' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  | grep -v -E "^$root/src/backend/hip/|^$root/tests/hip/" || true)

if [[ -n "$hipsz_violations" ]]; then
  echo "check_deps: FAIL - hipSZ includes outside src/backend/hip and tests/hip:" >&2
  echo "$hipsz_violations" >&2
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
echo "check_deps: OK (no HIP/hipSZ/MPI includes outside the guarded directories)"
