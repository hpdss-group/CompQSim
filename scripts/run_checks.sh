#!/usr/bin/env bash
# 一键工程检查。用法: run_checks.sh cpu|hip|mpi
#
#   cpu —— 在任意有 CMake/Ninja/GCC 的环境可运行：
#          依赖守卫 + cpu-debug/cpu-release 的配置、构建、全部测试（不需要 DTK）。
#   hip —— 需要 DTK 环境：CMakeUserPresets.json 中定义 dtk-hip-debug /
#          dtk-hip-release 预设（模板见 docs/development.md）；
#          显式选择 hip 时必须完成设备烟雾测试。
#   mpi —— 需要 DTK+OpenMPI 环境：cpu-debug-mpi + dtk-hip-release-mpi +
#          dtk-hip-release-mpi-hipsz（含 np=1/2 冒烟与 dist 矩阵；ADR 0008）。
#          np=8 全量与故障注入见 scripts/run_dist_checks.sh。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-}"

if [[ "$mode" != "cpu" && "$mode" != "hip" && "$mode" != "mpi" ]]; then
  echo "usage: $0 cpu|hip|mpi" >&2
  exit 2
fi

"$root/scripts/check_deps.sh"

presets=()
if [[ "$mode" == "cpu" ]]; then
  presets=(cpu-debug cpu-release)
elif [[ "$mode" == "mpi" ]]; then
  for preset in cpu-debug-mpi dtk-hip-release-mpi dtk-hip-release-mpi-hipsz; do
    if ! (cd "$root" && cmake --list-presets=configure | grep -q "\"$preset\""); then
      echo "run_checks: preset '$preset' not found." >&2
      echo "  Create CMakeUserPresets.json using the template in docs/development.md" >&2
      exit 1
    fi
  done
  presets=(cpu-debug-mpi dtk-hip-release-mpi dtk-hip-release-mpi-hipsz)
else
  for preset in dtk-hip-debug dtk-hip-release dtk-hip-release-hipsz; do
    if ! (cd "$root" && cmake --list-presets=configure | grep -q "\"$preset\""); then
      echo "run_checks: preset '$preset' not found." >&2
      echo "  Create CMakeUserPresets.json using the template in docs/development.md" >&2
      echo "  (machine-specific DTK paths live only in that local file)." >&2
      exit 1
    fi
  done
  # 三轮:OFF×2(debug/release,证明可选依赖隔离)+ ON×1(hipSZ 适配)。
  presets=(dtk-hip-debug dtk-hip-release dtk-hip-release-hipsz)
fi

cd "$root"
for preset in "${presets[@]}"; do
  echo "==> [$preset] configure"
  cmake --preset "$preset" >/dev/null
  echo "==> [$preset] build"
  cmake --build --preset "$preset" >/dev/null
  echo "==> [$preset] ctest"
  ctest --preset "$preset" --output-on-failure
done

echo "run_checks [$mode]: ALL GREEN"
