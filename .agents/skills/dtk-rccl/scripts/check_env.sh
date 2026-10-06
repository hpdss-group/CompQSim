#!/usr/bin/env bash
# Local compile/runtime discovery. Does not claim network/direct-RDMA validation.
set -eo pipefail
if [[ ${1:-} == --help ]];then echo 'Usage: check_env.sh; optional DTK_ENV_SH=/actual/env.sh';exit 0;fi
if [[ -n ${DTK_ENV_SH:-} ]];then
 [[ -f "$DTK_ENV_SH" ]] || { echo '[FAIL] DTK_ENV_SH not found';exit 1; }
 source "$DTK_ENV_SH"
elif [[ -f /opt/dtk/env.sh ]];then source /opt/dtk/env.sh
elif [[ -f /opt/dtk/set_env.sh ]];then source /opt/dtk/set_env.sh
fi
command -v hipcc >/dev/null || { echo '[FAIL] hipcc unavailable';exit 1; }
hipcc --version
if command -v hy-smi >/dev/null;then
  hy-smi || echo '[WARN] hy-smi query failed'
else
  echo '[SKIP] hy-smi not on PATH (driver package hyhal; try source /opt/hyhal/env.sh)'
fi
printf 'HIP_VISIBLE_DEVICES=%s\nHSA_VISIBLE_DEVICES=%s\n' "${HIP_VISIBLE_DEVICES-unset}" "${HSA_VISIBLE_DEVICES-unset}"
PROBE_DIR=$(mktemp -d);trap 'rm -rf "$PROBE_DIR"' EXIT
cat > "$PROBE_DIR/probe.cpp" <<'CPP'
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>
#include <cstdio>
int main() {
 int count=0,v=0;
 if(ncclGetVersion(&v)!=ncclSuccess)return 1;
 std::printf("RCCL raw version: %d; header: %d.%d.%d\n",v,NCCL_MAJOR,NCCL_MINOR,NCCL_PATCH);
 if(hipGetDeviceCount(&count)!=hipSuccess || count<1)return 1;
 std::printf("HIP visible devices: %d\n",count);
 for(int i=0;i<count;++i) {
  hipDeviceProp_t prop;
  if(hipGetDeviceProperties(&prop,i)!=hipSuccess)return 1;
  std::printf("visible %d: %s / %s\n",i,prop.name,prop.gcnArchName);
 }
 return 0;
}
CPP
if ! hipcc "$PROBE_DIR/probe.cpp" -lrccl -o "$PROBE_DIR/probe"; then
  echo '[FAIL] probe compile failed (check DTK env / rccl headers above)' >&2
  exit 1
fi
ldd "$PROBE_DIR/probe" || true
if ! "$PROBE_DIR/probe"; then
  echo '[FAIL] probe run failed (device visibility or RCCL runtime issue)' >&2
  exit 1
fi
if command -v mpirun >/dev/null;then mpirun --version;else echo '[INFO] MPI launcher absent; single-process RCCL remains usable';fi
echo '[PASS] local headers/library/device discovery; communication and RDMA not tested'
