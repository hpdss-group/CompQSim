#!/usr/bin/env bash
# 多节点部署(显式独立步骤;共享 NFS 环境不需要 —— /workspace 同一导出
# 时直接用原路径)。把构建产物部署到各节点**带版本标识**的目录并校验
# 清单,绝不覆盖既有目录:
#   scripts/deploy_multinode.sh [hostfile] [build-dir] [remote-root]
# hostfile 缺省取 scripts/cluster.env 唯一真实源(COMPQSIM_HOSTFILE);SSH
# 端点(端口/用户/选项)同源。remote-root 默认 /workspace/CompQSim-deploy;
# 目标目录 = $remote_root/<git-sha>。部署后打印各节点路径与 mpirun 示例。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 网络端点唯一真实源入口(数据在其 source 的 cluster.env)
. "$root/scripts/env.sh"
hostfile="${1:-${COMPQSIM_HOSTFILE:-}}"
[[ -n "$hostfile" ]] || { echo "usage: deploy_multinode.sh [hostfile] [build-dir] [remote-root](缺省 hostfile 取 cluster.env 的 COMPQSIM_HOSTFILE)" >&2; exit 2; }
build_dir="${2:-$root/build/dtk-hip-release}"
remote_root="${3:-/workspace/CompQSim-deploy}"
sha="$(git -C "$root" rev-parse --short HEAD)-$(date +%s)"
target="$remote_root/$sha"

hosts=()
while read -r h _s; do
  [[ -z "${h:-}" || "$h" == \#* ]] && continue
  hosts+=("$(awk '{print $1}' <<<"$h")")
done < "$hostfile"
[[ ${#hosts[@]} -ge 1 ]] || { echo "deploy: empty hostfile" >&2; exit 2; }

# 清单:可执行与运行库(相对 build_dir 的路径 + sha256)。
manifest="$target.manifest"
: > "$manifest"
for f in compqsim_dist_tests compqsim_cli compqsim_baseline_dump \
         compqsim_topology_driver compqsim_hang_driver \
         compqsim_exchange_abort_driver compqsim_comm_isolation_tests \
         compqsim_wire_fault_tests; do
  [[ -x "$build_dir/$f" ]] || continue
  sum="$(sha256sum "$build_dir/$f" | awk '{print $1}')"
  printf '%s %s\n' "$f" "$sum" >> "$manifest"
done
libroot="$root/third-party/hipSZ/install/lib"
find "$libroot" -maxdepth 1 -name '*.so*' -printf '%f\n' 2>/dev/null | while read -r f; do
  printf 'hipSZ/%s %s\n' "$f" "$(sha256sum "$libroot/$f" | awk '{print $1}')" >> "$manifest"
done

echo "==> staging to $target"
rm -rf "$target"; mkdir -p "$target"
rsync -a "$build_dir"/compqsim_* "$target"/ 2>/dev/null || true
for f in "$build_dir"/compqsim_dist_tests "$build_dir"/compqsim_cli \
         "$build_dir"/compqsim_baseline_dump "$build_dir"/compqsim_topology_driver \
         "$build_dir"/compqsim_hang_driver "$build_dir"/compqsim_exchange_abort_driver \
         "$build_dir"/compqsim_comm_isolation_tests; do
  [[ -x "$f" ]] && rsync -a "$f" "$target"/
done
mkdir -p "$target/hipSZ" && rsync -a "$libroot"/ "$target/hipSZ"/
cp "$manifest" "$target/MANIFEST"

for h in "${hosts[@]}"; do
  echo "==> deploy to $h:$target"
  timeout 120 ssh -p "${COMPQSIM_SSH_PORT}" ${COMPQSIM_SSH_OPTS} "${COMPQSIM_SSH_USER}@$h" \
    "mkdir -p '$remote_root'"
  timeout 300 rsync -a -e "ssh -p ${COMPQSIM_SSH_PORT} ${COMPQSIM_SSH_OPTS}" \
    "$target" "${COMPQSIM_SSH_USER}@$h:$remote_root/"
  # 清单校验(远端逐文件 sha256;MANIFEST 为 "路径  哈希",sha256sum -c 要 "哈希  路径")。
  timeout 60 ssh -p "${COMPQSIM_SSH_PORT}" ${COMPQSIM_SSH_OPTS} "${COMPQSIM_SSH_USER}@$h" \
    "cd '$target' && sha256sum -c <(awk '{print \$2 \"  \" \$1}' MANIFEST)" \
    >/dev/null && echo "    $h: manifest OK" || { echo "    $h: MANIFEST MISMATCH" >&2; exit 1; }
done

echo "deploy: OK ($target on ${#hosts[@]} nodes)"
echo "mpirun 示例:mpirun --hostfile <hf> --prtemca plm_ssh_agent 'ssh -p ${COMPQSIM_SSH_PORT}' \\"
echo "  -x LD_LIBRARY_PATH=$target/hipSZ:... $target/compqsim_cli --qasm ... --simulate"
