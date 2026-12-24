#!/usr/bin/env bash
# 统一测试入口(唯一用户脚本):环境、构建、按档位选择 ctest、汇总。
#
# 档位(累计,标签选择,同一注册项在单次调用内恰执行一次):
#   fast      纯逻辑单元 + 工程守卫 + CLI(Release 构建,仅构建必要目标)
#   premerge  fast + 小规模 HIP、生产 codec、公共 API/CLI、最小必要 MPI、
#             Debug 契约负例(两固定构建全目标)
#   extended  premerge + 4/8 rank、24q/语料、集体探针专项
#             (两固定构建)
#
# 用法: run_tests.sh <fast|premerge|extended> [-- ctest 参数透传]
#   例: run_tests.sh premerge -- -R 'd4' --output-on-failure   # 定向小范围
# 缺测即失败(--no-tests=error);extended 选中语料后缺失即失败。
# 设备测试统一 RESOURCE_LOCK(compqsim_gpu),ctest --parallel 下安全。
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

tier="${1:?用法: run_tests.sh <fast|premerge|extended> [-- ctest 参数透传]}"
shift
extra=()
if [[ -n "${1:-}" && "${1:-}" != "--" ]]; then
  echo "run_tests: 档位后只接受 -- 透传 ctest 参数,收到 '$1'" >&2
  exit 2
fi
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
# 非交互环境的 PATH 常缺 MPI 启动器(/opt/mpi/bin 不在默认 PATH 时
# premerge 第一轮会因找不到 mpirun 全面失败);库路径已补,启动器路径
# 在缺失时一并补齐,仍缺失则在档位检查处给出明确诊断。
if ! command -v mpirun >/dev/null 2>&1 && [[ -x /opt/mpi/bin/mpirun ]]; then
  export PATH="/opt/mpi/bin:$PATH"
fi

rel="$root/build/hip-release"
dbg="$root/build/hip-debug"

label_for() {  # 累计档位 → 标签正则
  case "$1" in
    fast)     echo "fast" ;;
    premerge) echo "fast|premerge" ;;
    extended) echo "fast|premerge|extended" ;;
  esac
}
build_failed=0
build_targets() {  # 构建目录 目标...(失败时保留日志尾部,不静默吞错)
  local dir="$1"; shift
  local log
  log="$(mktemp "${TMPDIR:-/tmp}/compqsim-build.XXXXXX")"
  if ! cmake --build "$dir" --target "$@" -j >"$log" 2>&1; then
    echo "run_tests: 构建失败($dir: $*)" >&2
    tail -n 50 "$log" >&2
    build_failed=1
  fi
  rm -f "$log"
}

require_configured() {  # 构建目录 预设名
  if [[ ! -f "$1/CMakeCache.txt" ]]; then
    echo "run_tests: 构建目录 $1 未配置;先在仓库根执行: cmake --preset $2" >&2
    exit 1
  fi
}

assert_cache_bits() {  # 构建目录 预设名 KEY=VAL... (缓存位与档位预期不一致即停,避免静默零收集)
  local dir="$1" preset="$2"; shift 2
  local kv key want got
  for kv in "$@"; do
    key="${kv%%=*}"; want="${kv#*=}"
    got="$(grep -E "^${key}:BOOL=" "$dir/CMakeCache.txt" | head -n 1 | cut -d= -f2- || true)"
    if [[ "$got" != "$want" ]]; then
      echo "run_tests: 缓存位不匹配 $dir: $key=$got(期望 $want);请重配: cmake --preset $preset" >&2
      exit 1
    fi
  done
}

assert_registered() {  # 预设名 (按当前档位标签:${label_for tier};零收集即失败并打印重配命令)
  local preset="$1" label_re total
  label_re="$(label_for "$tier")"
  total="$(ctest --preset "$preset" -N -L "$label_re" 2>/dev/null | sed -n 's/.*Total Tests: \([0-9]*\).*/\1/p' | tail -n 1)"
  if [[ -z "$total" || "$total" == "0" ]]; then
    echo "run_tests: $preset 按标签 '$label_re' 零收集(注册数='${total:-解析失败}');请重配: cmake --preset $preset 后重跑" >&2
    exit 1
  fi
  echo "run_tests: [$tier] $preset 注册数=$total (标签 '$label_re')"
}

case "$tier" in
  fast)
    require_configured "$root/build/cpu-release" cpu-release
    assert_cache_bits "$root/build/cpu-release" cpu-release \
      COMPQSIM_BUILD_HIP=OFF COMPQSIM_WITH_MPI=OFF COMPQSIM_WITH_TESTS=ON
    ;;
  premerge|extended)
    require_configured "$rel" hip-release
    require_configured "$dbg" hip-debug
    assert_cache_bits "$rel" hip-release \
      COMPQSIM_BUILD_HIP=ON COMPQSIM_WITH_MPI=ON COMPQSIM_WITH_TESTS=ON
    assert_cache_bits "$dbg" hip-debug \
      COMPQSIM_BUILD_HIP=ON COMPQSIM_WITH_MPI=ON COMPQSIM_WITH_TESTS=ON
    if ! command -v mpirun >/dev/null 2>&1; then
      echo "run_tests: 未找到 MPI 启动器 mpirun(PATH=$PATH);请安装 MPI 并加入 PATH(或确认 /opt/mpi/bin/mpirun 存在)" >&2
      exit 1
    fi
    # hip-debug 为 ASan 构建:DTK ASan 的 suppressions 解析不可用且第三方
    # 运行时(MPI/PMIx/libhsa/libgalaxyhip)保留分配至进程退出、部分栈被截断,
    # 泄漏检测输出在本环境不可行动(见 premerge 实测)。未设 ASAN_OPTIONS
    # 时默认关闭泄漏检出(其余 ASan 检查不变);需要查本库泄漏时显式设置
    # ASAN_OPTIONS=detect_leaks=1 运行并自行甄别第三方栈。
    if [[ -z "${ASAN_OPTIONS:-}" ]]; then
      export ASAN_OPTIONS=detect_leaks=0
      echo "run_tests: 未设置 ASAN_OPTIONS,hip-debug 默认 detect_leaks=0(第三方运行时保留分配不可检出归因;显式设置 ASAN_OPTIONS 可覆盖)" >&2
    fi
    ;;
esac

case "$tier" in
  fast)
    build_targets "$root/build/cpu-release" all
    ;;
  premerge)
    build_targets "$rel" all
    build_targets "$dbg" all
    ;;
  extended)
    build_targets "$rel" all
    build_targets "$dbg" all
    # extended 选中语料后缺失即失败(不许静默跳过)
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
  fast)     assert_registered cpu-release
            run_ctest cpu-release "${extra[@]+"${extra[@]}"}" || rc=1 ;;
  premerge|extended)
            assert_registered hip-release
            assert_registered hip-debug
            run_ctest hip-release "${extra[@]+"${extra[@]}"}" || rc=1
            run_ctest hip-debug "${extra[@]+"${extra[@]}"}" || rc=1 ;;
esac
if [[ "$tier" == extended ]]; then
  if [[ "${COMPQSIM_RUN_ACCEPTANCE:-0}" == 1 ]]; then
    echo "==> [extended] 20q multicard acceptance"
    python3 benchmark/circuit/scripts/multicard_acceptance.py \
        --np "${COMPQSIM_ACCEPTANCE_NP:-1,2,4}" \
        --repeats "${COMPQSIM_ACCEPTANCE_REPEATS:-30}" || rc=1
  else
    echo "run_tests[extended]: acceptance NOT_RUN (set COMPQSIM_RUN_ACCEPTANCE=1;" \
         "np=${COMPQSIM_ACCEPTANCE_NP:-1,2,4}, repeats=${COMPQSIM_ACCEPTANCE_REPEATS:-30})"
  fi
fi
(( rc == 0 )) && echo "run_tests[$tier]: ALL GREEN"
exit $rc
