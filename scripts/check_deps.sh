#!/usr/bin/env bash
# 依赖方向守卫：HIP 头文件只允许出现在 src/backend/hip 与 tests/hip。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

violations=$(grep -rlE '#include[[:space:]]*[<"]hip/' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" 2>/dev/null \
  | grep -v -E "^$root/src/backend/hip/|^$root/tests/hip/" || true)

if [[ -n "$violations" ]]; then
  echo "check_deps: FAIL - HIP includes outside src/backend/hip and tests/hip:" >&2
  echo "$violations" >&2
  exit 1
fi
echo "check_deps: OK (no HIP includes outside src/backend/hip, tests/hip)"
