#!/usr/bin/env bash
# Wrap a user-selected, DTK-compatible rccl-tests Makefile; no network/install.
set -euo pipefail
usage() { echo 'Usage: build_rccl_tests.sh --source DIR --hip-home DIR --rccl-home DIR [--mpi-home DIR] [--jobs N]'; }
SOURCE=''; HIP_HOME=''; RCCL_HOME=''; MPI_HOME=''; JOBS=2
while (($#)); do
 case "$1" in
  --help|-h) usage; exit 0;;
  --source|--hip-home|--rccl-home|--mpi-home|--jobs)
   (($#>=2)) || { usage >&2;exit 2; }
   case "$1" in --source) SOURCE=$2;;--hip-home) HIP_HOME=$2;;--rccl-home) RCCL_HOME=$2;;--mpi-home) MPI_HOME=$2;;--jobs) JOBS=$2;;esac
   shift 2;;
  *) usage >&2;exit 2;;
 esac
done
[[ -f "$SOURCE/Makefile" && -d "$HIP_HOME" && -d "$RCCL_HOME" && "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid source/prefix/jobs' >&2;exit 2; }
# Verified against upstream ROCm/rccl-tests master src/Makefile: it keys off
# ROCM_PATH (HIPCC/include/lib) and has no HIP_HOME. HIP_HOME is kept for
# Hygon forks whose Makefiles may differ; check your selected source commit.
args=("HIP_HOME=$HIP_HOME" "ROCM_PATH=$HIP_HOME" "NCCL_HOME=$RCCL_HOME")
if [[ -n "$MPI_HOME" ]];then [[ -d "$MPI_HOME" ]] || { echo "MPI_HOME not a directory: $MPI_HOME" >&2; exit 2; };args+=(MPI=1 "MPI_HOME=$MPI_HOME");else args+=(MPI=0);fi
make -C "$SOURCE" -j "$JOBS" "${args[@]}"
[[ -x "$SOURCE/build/all_reduce_perf" ]] || { echo 'Expected build/all_reduce_perf missing; inspect selected source build layout' >&2;exit 1; }
printf 'Built: %s/build/all_reduce_perf\n' "$SOURCE"
