#!/usr/bin/env bash
# MPI 测试 wrapper(qsim-test 规范:超时、root 容器授权、退出码聚合)。
# 用法: run_mpi.sh <np> <可执行> [参数...]
# 环境:
#   COMPQSIM_MPI_TIMEOUT(秒,默认 120)
#   COMPQSIM_MPI_HOSTFILE(可选,hostfile 路径;条目形如 "10.18.133.80 slots=8";
#     缺省端点(hostfile 路径/ssh 端口与选项)取自 scripts/env.sh 唯一真实源)
#   COMPQSIM_MPI_HOSTS(可选,"host:slots,host:slots" 直接指定;与 HOSTFILE 二选一)
#   COMPQSIM_MPI_MAPBY(可选,如 node = 跨节点交错映射)
#   COMPQSIM_MPI_SSH_AGENT(跨节点 ssh 启动代理,默认由 env.sh(→cluster.env)
#     的端口/选项拼装;经 --prtemca plm_ssh_agent 传递 —— OpenMPI 5/PRRTE 实测入口)
#   COMPQSIM_MPI_MCA_EXTRA(可选,追加的 --mca 参数,原样展开)
#   COMPQSIM_MPI_PML(仅单节点有效,默认 ob1[绕开单节点 UCX ABI 缺陷])。
#     跨节点仅支持 IB 一条路径:强制不固定 pml(默认 UCX;pml ob1 跨节点在
#     MPI_Init 挂起),且每个 rank 经同目录 ib_wrap.sh 按本节点 IB 网卡
#     自动钉死 UCX 设备为对应 IB 设备;无可用 IB 设备时 rank 直接报错
#     退出,绝不回退 RoCE/管理网/默认设备枚举。
# 单节点默认行为与历史版本完全一致。
set -u

np="$1"
exe="$2"
shift 2
timeout_s="${COMPQSIM_MPI_TIMEOUT:-120}"
hostfile="${COMPQSIM_MPI_HOSTFILE:-}"
hosts="${COMPQSIM_MPI_HOSTS:-}"
if [[ -n "$hostfile" && -n "$hosts" ]]; then
  echo "mpi wrapper: COMPQSIM_MPI_HOSTFILE 与 COMPQSIM_MPI_HOSTS 二选一,不可同设" >&2
  exit 2
fi
mapby="${COMPQSIM_MPI_MAPBY:-}"
mca_extra="${COMPQSIM_MPI_MCA_EXTRA:-}"
# 网络端点唯一真实源入口:scripts/env.sh(数据在其 source 的 cluster.env)。
# 仅跨节点 source —— 单节点无需网络,运行环境与历史完全一致;跨节点时
# 既无环境覆盖又无该文件则下方守卫报错。
_cq_env="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../scripts" && pwd)/env.sh"
multi=0
[[ -n "$hostfile" || -n "$hosts" ]] && multi=1
# scripts/env.sh unsets the legacy RCCL/HSA variables below as hygiene.
# Capture caller-explicit values first so that sourcing env.sh cannot
# silently erase an explicit override; they are restored (and marked
# _COMPQSIM_KEEP_* for the remote-side ib_wrap.sh) after the source.
_keep_gdr_level="${NCCL_NET_GDR_LEVEL:-}"
_keep_net_ch="${NCCL_NCHANNELS_PER_NET_PEER:-}"
_keep_fine_grain="${HSA_FORCE_FINE_GRAIN_PCIE:-}"
if [[ "$multi" == 1 && -f "${_cq_env}" ]]; then
  . "${_cq_env}"
fi
[[ -n "$_keep_gdr_level" ]] && export NCCL_NET_GDR_LEVEL="$_keep_gdr_level"
[[ -n "$_keep_net_ch" ]] && export NCCL_NCHANNELS_PER_NET_PEER="$_keep_net_ch"
[[ -n "$_keep_fine_grain" ]] && export HSA_FORCE_FINE_GRAIN_PCIE="$_keep_fine_grain"
ssh_agent="${COMPQSIM_MPI_SSH_AGENT:-ssh -p ${COMPQSIM_SSH_PORT:-} ${COMPQSIM_SSH_OPTS:-}}"
# 置空的 COMPQSIM_MPI_PML 视同未设(避免透传空值给 --mca pml)。
pml="${COMPQSIM_MPI_PML:-ob1}"
if [[ "$multi" == 1 ]]; then
  # 跨节点仅 IB/UCX 一条路径(见上方注释):强制 pml 不固定,不接受覆盖。
  pml="none"
fi
if [[ "$multi" == 1 && -z "${COMPQSIM_MPI_SSH_AGENT}" && -z "${COMPQSIM_SSH_PORT:-}" ]]; then
  echo "mpi wrapper: 跨节点启动缺少 SSH 端点(source scripts/env.sh,或提供 COMPQSIM_MPI_SSH_AGENT/COMPQSIM_SSH_PORT)" >&2
  exit 2
fi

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

# PML 固定为 ob1(单节点默认):本机 OpenMPI 5.0.3 与 UCX 1.15 ABI 不匹配
# ("UCP API version is incompatible" 警告,每次运行可见),UCX 路径在
# ASan 进程的大消息(b=16,1MiB 块)传输中损坏数据(首 4 字节归零 →
# wire bad magic;45e60d0 旧代码同等复现,预存环境缺陷)。
# Release 未净化二进制凭内存布局侥幸未触发 —— 测试通道不依赖侥幸。
# BTL 保持默认(节点内 vader),不额外限速。
args=(--allow-run-as-root -np "${np}")
if [[ "$pml" != "none" ]]; then
  args+=(--mca pml "$pml")
fi
if [[ -n "$hostfile" ]]; then
  args+=(--hostfile "$hostfile")
  args+=(--prtemca plm_ssh_agent "$ssh_agent")
fi
if [[ -n "$hosts" ]]; then
  args+=(--host "$hosts")
  args+=(--prtemca plm_ssh_agent "$ssh_agent")
fi
if [[ -n "$mapby" ]]; then
  args+=(--map-by "$mapby")
fi
if [[ -n "$mca_extra" ]]; then
  # shellcheck disable=SC2206  # 有意按空白展开为多个 --mca k v 对
  args+=(${mca_extra})
fi
# 跨节点:远端进程非交互 ssh 无 profile,必要环境经 -x 显式传播。
if [[ "$multi" == 1 ]]; then
  args+=(-x OMPI_ALLOW_RUN_AS_ROOT -x OMPI_ALLOW_RUN_AS_ROOT_CONFIRM -x LD_LIBRARY_PATH)
  if [[ -n "${ASAN_OPTIONS:-}" ]]; then
    args+=(-x ASAN_OPTIONS)
  fi
  # env.sh 引入的运行时变量:不会自动传播到远端 rank,而各 rank 环境
  # 必须一致 —— 有值则经 -x 按名对齐(HSA/OMP 影响 HIP/OpenMP;RCCL
  # 数据面已启用,§② 的 NCCL_/RCCL_ 调优变量由 librccl 在远端 rank
  # 的 communicator 初始化时消费,值唯一来自 scripts/env.sh,本脚本
  # 不硬编码调优值,NCCL_NCHANNELS_PER_NET_PEER 仅在 env.sh 导出时传)。
  for _v in OMP_NUM_THREADS UCX_TLS UCX_WARN_UNUSED_ENV_VARS \
            HSA_FORCE_FINE_GRAIN_PCIE COMPQSIM_IB_SUBNET COMPQSIM_OOB_SUBNET \
            NCCL_IB_HCA NCCL_SOCKET_IFNAME NCCL_NET_GDR_LEVEL \
            NCCL_PXN_DISABLE NCCL_P2P_PXN_LEVEL RCCL_PXN_GPU_BALANCE \
            NCCL_NCHANNELS_PER_PEER NCCL_MIN_P2P_NCHANNELS \
            NCCL_MAX_P2P_NCHANNELS NCCL_NCHANNELS_PER_NET_PEER; do
    [[ -n "${!_v:-}" ]] && args+=(-x "$_v")
  done
  # 远端容器可能预设旧值:显式传递保持标记,让 ib_wrap.sh 把未导出项同步 unset。
  # (基于 source env.sh 之前捕获的调用方值,而非 env.sh 已 unset 的结果。)
  [[ -n "$_keep_gdr_level" ]] && args+=(-x _COMPQSIM_KEEP_GDR_LEVEL=1)
  [[ -n "$_keep_net_ch" ]] && args+=(-x _COMPQSIM_KEEP_NET_CH=1)
  [[ -n "$_keep_fine_grain" ]] && args+=(-x _COMPQSIM_KEEP_FINE_GRAIN=1)
fi

# 跨节点:每个 rank 先经 ib_wrap.sh 按本节点 IB 网卡钉死 UCX 设备再 exec
# 真实可执行(IB 唯一路径;垫片与真实 exe 同在共享文件系统上可达)。
launch=()
if [[ "$multi" == 1 ]]; then
  wrap_sh="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/ib_wrap.sh"
  [[ -x "$wrap_sh" ]] || { echo "mpi wrapper: 跨节点启动缺少 IB 包装脚本 $wrap_sh" >&2; exit 2; }
  launch=("$wrap_sh")
fi

timeout "${timeout_s}" mpirun "${args[@]}" "${launch[@]}" "${exe}" "$@"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "mpi wrapper: np=${np} exe=${exe} failed rc=${rc}" >&2
fi
exit $rc
