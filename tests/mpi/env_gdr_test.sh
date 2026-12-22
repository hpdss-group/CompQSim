#!/usr/bin/env bash
# 网络环境回归:source scripts/env.sh 后,会造成污染或抖动的遗留变量必须被清除,
# 同时 5 节点最优 PXN2 + 6 通道及控制面环境变量必须精确就位。
set -u
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export NCCL_NET_GDR_LEVEL=7
export NCCL_PXN_DISABLE=1
export NCCL_P2P_PXN_LEVEL=0
export RCCL_PXN_GPU_BALANCE=0
export NCCL_NCHANNELS_PER_PEER=2
export NCCL_MIN_P2P_NCHANNELS=2
export NCCL_MAX_P2P_NCHANNELS=2
export NCCL_NCHANNELS_PER_NET_PEER=6
export NCCL_NET_SHARED_BUFFERS=0
export NCCL_RUNTIME_CONNECT=0
export NCCL_BUFFSIZE=67108864
export HSA_FORCE_FINE_GRAIN_PCIE=1
# shellcheck disable=SC1091
source "$root/scripts/env.sh" >/dev/null 2>&1 || true

for bad_v in NCCL_NET_GDR_LEVEL NCCL_NCHANNELS_PER_NET_PEER NCCL_MIN_NCHANNELS NCCL_MAX_NCHANNELS \
             NCCL_RUNTIME_CONNECT NCCL_NET_SHARED_BUFFERS NCCL_BUFFSIZE HSA_FORCE_FINE_GRAIN_PCIE; do
  if [[ -v "$bad_v" ]]; then
    echo "env_gdr_test: $bad_v still set to <${!bad_v}>" >&2
    exit 1
  fi
done

check_eq() {
  local name="$1" want="$2" got="${!1:-}"
  if [[ "$got" != "$want" ]]; then
    echo "env_gdr_test: $name expected <$want>, got <$got>" >&2
    exit 1
  fi
}

check_eq OMP_NUM_THREADS 1
check_eq UCX_TLS rc_x,sm,self
check_eq UCX_WARN_UNUSED_ENV_VARS n
check_eq NCCL_PXN_DISABLE 0
check_eq RCCL_PXN_GPU_BALANCE 1
check_eq NCCL_P2P_PXN_LEVEL 2
check_eq NCCL_NCHANNELS_PER_PEER 6
check_eq NCCL_MIN_P2P_NCHANNELS 6
check_eq NCCL_MAX_P2P_NCHANNELS 6

# run_mpi.sh cross-node path: env.sh unsets the legacy variables above,
# but caller-explicit values passed to run_mpi.sh must survive the source
# (captured before, restored after) and be propagated with KEEP markers;
# without explicit values no KEEP marker may appear. A fake mpirun that
# echoes its arguments stands in for the cluster.
fakebin="$(mktemp -d)"
trap 'rm -rf "$fakebin"' EXIT
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$@"\n' > "$fakebin/mpirun"
chmod +x "$fakebin/mpirun"
run_args="$(PATH="$fakebin:$PATH" NCCL_NET_GDR_LEVEL=7 \
  NCCL_NCHANNELS_PER_NET_PEER=9 HSA_FORCE_FINE_GRAIN_PCIE=1 \
  COMPQSIM_MPI_HOSTS="h1:2" bash "$root/tests/mpi/run_mpi.sh" 2 /bin/true)"
for marker in _COMPQSIM_KEEP_GDR_LEVEL=1 _COMPQSIM_KEEP_NET_CH=1 \
              _COMPQSIM_KEEP_FINE_GRAIN=1 NCCL_NET_GDR_LEVEL \
              NCCL_NCHANNELS_PER_NET_PEER HSA_FORCE_FINE_GRAIN_PCIE; do
  if ! grep -qx "$marker" <<<"$run_args"; then
    echo "env_gdr_test: run_mpi.sh lost explicit override marker <$marker>" >&2
    exit 1
  fi
done
run_args="$(PATH="$fakebin:$PATH" COMPQSIM_MPI_HOSTS="h1:2" \
  bash "$root/tests/mpi/run_mpi.sh" 2 /bin/true)"
if grep -q "_COMPQSIM_KEEP_" <<<"$run_args"; then
  echo "env_gdr_test: run_mpi.sh emitted KEEP marker without explicit override" >&2
  exit 1
fi
echo "env_gdr_test: PASS"
