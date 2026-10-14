#!/usr/bin/env bash
# 统一测试入口(唯一用户脚本):环境、构建、按档位选择 ctest、汇总。
#
# 档位(累计,标签选择,同一注册项在单次调用内恰执行一次):
#   fast      纯逻辑单元 + 工程守卫 + CLI(Release 构建,仅构建必要目标)
#   premerge  fast + 小规模 HIP、生产 codec、公共 API/CLI、最小必要 MPI、
#             Debug 契约负例(两固定构建全目标)
#   extended  premerge + 4/8 rank、24q/语料、集体探针专项、冻结基线
#             (两固定构建 + 临时 profiling 构建,用后清理)
#
# 用法: run_tests.sh <fast|premerge|extended> [-- ctest 参数透传]
#   例: run_tests.sh premerge -- -R 'd4' --output-on-failure   # 定向小范围
# 缺测即失败(--no-tests=error);extended 选中语料/基线后缺失即失败。
# 设备测试统一 RESOURCE_LOCK(compqsim_gpu),ctest --parallel 下安全。
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

tier="${1:?用法: run_tests.sh <fast|premerge|extended> [-- ctest 参数透传]}"
shift
extra=()
if [[ "${1:-}" == "--" ]]; then shift; extra=("$@"); fi
case "$tier" in
  fast|premerge|extended) ;;
  *) echo "run_tests: 未知档位 '$tier'" >&2; exit 2 ;;
esac

set +u
source /opt/dtk/env.sh 2>/dev/null || true
set -u
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export LD_LIBRARY_PATH="/opt/mpi/lib:${LD_LIBRARY_PATH:-}"

rel="$root/build/dtk-hip-release"
dbg="$root/build/dtk-hip-debug"
prof="$root/build/tmp-profiling"

label_for() {  # 累计档位 → 标签正则
  case "$1" in
    fast)     echo "fast" ;;
    premerge) echo "fast|premerge" ;;
    extended) echo "fast|premerge|extended" ;;
  esac
}
build_failed=0
build_targets() {  # 构建目录 目标...
  local dir="$1"; shift
  if ! cmake --build "$dir" --target "$@" -j >/dev/null 2>&1; then
    echo "run_tests: 构建失败($dir: $*)" >&2
    build_failed=1
  fi
}

case "$tier" in
  fast)
    build_targets "$rel" compqsim_tests compqsim_cli
    ;;
  premerge)
    build_targets "$rel" all
    build_targets "$dbg" all
    ;;
  extended)
    build_targets "$rel" all
    build_targets "$dbg" all
    # 临时 profiling 构建(统计/基线腿消费;成功后清理,失败保留排查)
    catch2_args=()
    if [[ -n "${COMPQSIM_CATCH2_SOURCE:-}" ]]; then
      catch2_args+=(-DCOMPQSIM_CATCH2_SOURCE="${COMPQSIM_CATCH2_SOURCE}")
    fi
    if [[ ! -d "$prof" ]]; then
      cmake --preset dtk-hip-release -B "$prof" -DCOMPQSIM_ENABLE_PROFILING=ON \
            "${catch2_args[@]}" >/dev/null
    fi
    build_targets "$prof" all
    # extended 选中语料/基线后缺失即失败(不许静默跳过)
    if [[ ! -d "$root/corpus/mqtbench" ]]; then
      echo "run_tests: extended 需要语料 corpus/mqtbench(缺失即失败,不缩小范围)" >&2
      exit 1
    fi
    export COMPQSIM_MQT_CORPUS_DIR="$root/corpus/mqtbench"
    ;;
esac
(( build_failed == 0 )) || exit 1

run_ctest() {  # test preset(携带 LD_LIBRARY_PATH/ASAN_OPTIONS 的净化器口径)
  local preset="$1"; shift
  local label_re; label_re="$(label_for "$tier")"
  echo "==> [$tier] $preset (-L '$label_re')"
  ctest --preset "$preset" -L "$label_re" --no-tests=error --output-on-failure \
      --timeout "${COMPQSIM_CTEST_TIMEOUT:-1500}" "$@" || return 1
}

rc=0
case "$tier" in
  fast)     run_ctest dtk-hip-release "${extra[@]+"${extra[@]}"}" || rc=1 ;;
  premerge)
            run_ctest dtk-hip-release "${extra[@]+"${extra[@]}"}" || rc=1
            run_ctest dtk-hip-debug "${extra[@]+"${extra[@]}"}" || rc=1 ;;
  extended)
            run_ctest dtk-hip-release "${extra[@]+"${extra[@]}"}" || rc=1
            run_ctest dtk-hip-debug "${extra[@]+"${extra[@]}"}" || rc=1
            if (( rc == 0 )); then
              rm -rf "$prof"   # 验收成功后清理(失败保留以便排查)
            fi ;;
esac
(( rc == 0 )) && echo "run_tests[$tier]: ALL GREEN"
exit $rc
