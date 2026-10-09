#!/usr/bin/env bash
# 分布式全量验收(np=8 一卡一 rank;ADR 0008 §11)。需要 DTK+OpenMPI 环境:
#   - dist_exec 矩阵 np∈{1,2,4,8}(强制分片/金值/查询契约/BMQSim 7+1/边界)
#   - hip_runtime_tests(含 MQT 金值,若 COMPQSIM_MQT_CORPUS_DIR 可用)np=1 与 np=8
#   - 可检测故障注入(np=2)
#   - hipSZ 构建(np=8)的 dist 矩阵与 engage/误差预算
# 轻量 np 计时摘要随输出留档(正式基准矩阵后移)。
set -eo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# env.sh 在未设 CMAKE_PREFIX_PATH 等变量时引用未绑定值,临时放开 -u。
set +u
source /opt/dtk/env.sh 2>/dev/null || true
set -u
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
run_mpi="$root/tests/mpi/run_mpi.sh"

mpi_build="$root/build/dtk-hip-release-mpi"
hipsz_build="$root/build/dtk-hip-release-mpi-hipsz"
for exe in "$mpi_build/compqsim_dist_tests" "$mpi_build/compqsim_hip_runtime_tests" \
           "$mpi_build/compqsim_wire_fault_tests" "$hipsz_build/compqsim_dist_tests"; do
  if [[ ! -x "$exe" ]]; then
    echo "run_dist_checks: missing $exe" >&2
    echo "  build first:  cmake --preset dtk-hip-release-mpi && cmake --build --preset dtk-hip-release-mpi" >&2
    echo "                cmake --preset dtk-hip-release-mpi-hipsz && cmake --build --preset dtk-hip-release-mpi-hipsz" >&2
    exit 1
  fi
done

cd "$root"

echo "==> dist_exec matrix (raw), np 1/2/4/8"
for np in 1 2 4 8; do
  t0=$(date +%s.%N)
  bash "$run_mpi" "$np" "$mpi_build/compqsim_dist_tests"
  t1=$(date +%s.%N)
  printf '    np=%d wall=%.1fs\n' "$np" "$(echo "$t1 $t0" | awk '{print $1-$2}')"
done

echo "==> dist_exec matrix (hipsz), np 1/2/4/8"
for np in 1 2 4 8; do
  t0=$(date +%s.%N)
  bash "$run_mpi" "$np" "$hipsz_build/compqsim_dist_tests"
  t1=$(date +%s.%N)
  printf '    np=%d wall=%.1fs\n' "$np" "$(echo "$t1 $t0" | awk '{print $1-$2}')"
done

echo "==> hip runtime tests (simulate-level, singleton;含 MQT 金值若语料可用)"
if [[ -d "$root/corpus/mqtbench" ]]; then
  export COMPQSIM_MQT_CORPUS_DIR="$root/corpus/mqtbench"
fi
bash "$run_mpi" 1 "$mpi_build/compqsim_hip_runtime_tests"

echo "==> wire fault injection (np=2)"
bash "$run_mpi" 2 "$mpi_build/compqsim_wire_fault_tests" all

echo "run_dist_checks: ALL GREEN"
