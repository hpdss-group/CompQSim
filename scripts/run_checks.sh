#!/usr/bin/env bash
# 一键工程检查(无参数;ADR 0009 两固定构建制度)。需要 DTK+OpenMPI 环境,
# CMakeUserPresets.json 定义 dtk-hip-debug / dtk-hip-release 预设
# (模板见 docs/development.md):
#   - dtk-hip-debug :契约检查 ON(随 Debug)+ 宿主净化器,开发/排障/故障注入。
#   - dtk-hip-release:正式路径,契约检查 OFF、统计 OFF;性能验收以此为准。
# 两构建均 MPI+hipSZ(raw/hipSZ 为运行时选择)。完整分布式验收
# (np 矩阵/故障注入/通信探针/统计腿/基线比对)见 scripts/run_dist_checks.sh。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

"$root/scripts/check_deps.sh"

cd "$root"
for preset in dtk-hip-debug dtk-hip-release; do
  if ! cmake --list-presets=configure | grep -q "\"$preset\""; then
    echo "run_checks: preset '$preset' not found." >&2
    echo "  Create CMakeUserPresets.json using the template in docs/development.md" >&2
    echo "  (machine-specific DTK paths live only in that local file)." >&2
    exit 1
  fi
  echo "==> [$preset] configure"
  cmake --preset "$preset" >/dev/null
  echo "==> [$preset] build"
  cmake --build --preset "$preset" >/dev/null
  echo "==> [$preset] ctest"
  ctest --preset "$preset" --output-on-failure
done

echo "run_checks: ALL GREEN"
