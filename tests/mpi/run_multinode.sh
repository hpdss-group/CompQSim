#!/usr/bin/env bash
# 多节点测试腿入口:未配置多节点端点时以 77 跳过(CTest SKIP_RETURN_CODE),
# 配置后委托 tests/mpi/run_mpi.sh 的跨节点路径(SSH 启动 + IB/UCX,见其注释)。
#
# 端点契约(运行环境注入,仓库不写死任何主机):
#   COMPQSIM_MULTINODE_HOSTS="10.18.133.91 10.18.133.81"  # 空格分隔裸 IP,>=2 个
#   COMPQSIM_MULTINODE_SLOTS=8                            # 每节点槽数(按腿在
#                                                         # CTest ENVIRONMENT 钉死)
# 本包装按槽数生成临时 hostfile 后调用 run_mpi.sh <np> <exe> [args...]。
# 验收形 --acceptance:要求 COMPQSIM_RUN_MULTINODE=1,委托整脚本
# scripts/run_dist_multinode.sh(自带 hostfile 解析与逐腿裁定)。
set -u

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"

if [[ "${1:-}" == "--acceptance" ]]; then
  if [[ "${COMPQSIM_RUN_MULTINODE:-}" != "1" ]]; then
    echo "multinode wrapper: COMPQSIM_RUN_MULTINODE!=1, skipping multi-node acceptance legs" >&2
    exit 77
  fi
  shift
  exec bash "$root/scripts/run_dist_multinode.sh" "$@"
fi

hosts="${COMPQSIM_MULTINODE_HOSTS:-}"
if [[ -z "$hosts" ]]; then
  echo "multinode wrapper: COMPQSIM_MULTINODE_HOSTS unset, skipping multi-node leg" >&2
  exit 77
fi
count=0
for _ in $hosts; do count=$((count + 1)); done
if [[ "$count" -lt 2 ]]; then
  echo "multinode wrapper: COMPQSIM_MULTINODE_HOSTS needs >= 2 hosts" >&2
  exit 77
fi

slots="${COMPQSIM_MULTINODE_SLOTS:-8}"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
for h in $hosts; do echo "$h slots=$slots" >> "$tmp"; done
export COMPQSIM_MPI_HOSTFILE="$tmp"
unset COMPQSIM_MPI_HOSTS
bash "$here/run_mpi.sh" "$@"
