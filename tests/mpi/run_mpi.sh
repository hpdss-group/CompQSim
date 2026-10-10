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
# 无关);仅对 MPI 测试关闭泄漏检测,其余 ASan 检查保持。已含该选项时
# 不重复追加(值可来自 testPreset 环境)。
if [[ "${ASAN_OPTIONS:-}" != *detect_leaks* ]]; then
  export ASAN_OPTIONS="${ASAN_OPTIONS:+${ASAN_OPTIONS}:}detect_leaks=0"
fi

if ! command -v mpirun >/dev/null 2>&1; then
  echo "mpi wrapper: mpirun not found in PATH" >&2
  exit 2
fi

# PML 固定为 ob1(绕开 UCX):本机 OpenMPI 5.0.3 与 UCX 1.15 ABI 不匹配
#("UCP API version is incompatible" 警告,每次运行可见),UCX 路径在
# ASan 进程的大消息(b=16,1MiB 块)传输中损坏数据(首 4 字节归零 →
# wire bad magic;45e60d0 旧代码同等复现,预存环境缺陷,ADR 0009 §8)。
# Release 未净化二进制凭内存布局侥幸未触发 —— 测试通道不依赖侥幸。
# BTL 保持默认(节点内 vader),不额外限速。
timeout "${timeout_s}" mpirun --allow-run-as-root -np "${np}" \
  --mca pml ob1 "${exe}" "$@"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "mpi wrapper: np=${np} exe=${exe} failed rc=${rc}" >&2
fi
exit $rc
