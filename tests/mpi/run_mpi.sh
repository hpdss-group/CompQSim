#!/usr/bin/env bash
# MPI 测试 wrapper(qsim-test 规范:超时、root 容器授权、退出码聚合)。
# 用法: run_mpi.sh <np> <可执行> [参数...]
# 环境: COMPQSIM_MPI_TIMEOUT(秒,默认 120)。
set -u

np="$1"
exe="$2"
shift 2
timeout_s="${COMPQSIM_MPI_TIMEOUT:-120}"

# root 容器内 OpenMPI 需要 --allow-run-as-root(或等价 env)。
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

# MPI 运行库在进程退出时保留内部结构,ASan 泄漏检测会误报(与生产逻辑
# 无关);仅对 MPI 测试关闭泄漏检测,其余 ASan 检查保持。
export ASAN_OPTIONS="${ASAN_OPTIONS:-}detect_leaks=0"

if ! command -v mpirun >/dev/null 2>&1; then
  echo "mpi wrapper: mpirun not found in PATH" >&2
  exit 2
fi

timeout "${timeout_s}" mpirun --allow-run-as-root -np "${np}" "${exe}" "$@"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "mpi wrapper: np=${np} exe=${exe} failed rc=${rc}" >&2
fi
exit $rc
