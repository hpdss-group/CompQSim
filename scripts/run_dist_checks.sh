#!/usr/bin/env bash
# 分布式全量验收(需先 scripts/run_checks.sh 全绿,
# 两个固定构建已就绪)。四腿:
#   ① Release(正式路径:契约检查关、统计关):dist 数值矩阵 np∈{1,2,4,8}
#      (raw+hipSZ 场景在同一二进制,COMPQSIM_WITH_HIPSZ 恒 ON)+ MQT 金值
#      singleton + 集体通信探针(np=2,固定场景精确计数 —— 验证"正式
#      构建未引入诊断通信")。
#   ② Debug(契约检查开):np∈{1,2} 负例与代表性数值正例(digest/跨结果/
#      交换协同失败)+ 线路故障注入(np=2)。
#   ③ 统计(临时构建目录:复用 Release 配置,仅覆盖统计开关;用后清理,
#      绝不原地翻转固定构建):np∈{1,2} stats 打包归约正确性 + singleton
#      统计断言(计数/字节公式)。
#   ④ 冻结基线只读比对:Release 数值字段 + 统计构建计数字段
#      (scripts/verify_baseline.sh;工具随仓库交付,冻结文件只读)。
set -eo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# env.sh 在未设 CMAKE_PREFIX_PATH 等变量时引用未定义值,临时放开 -u。
set +u
source /opt/dtk/env.sh 2>/dev/null || true
set -u
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
run_mpi="$root/tests/mpi/run_mpi.sh"

release_build="$root/build/dtk-hip-release"
debug_build="$root/build/dtk-hip-debug"
prof_build="$root/build/tmp-profiling"
for exe in "$release_build/compqsim_dist_tests" \
           "$release_build/compqsim_hip_runtime_tests" \
           "$release_build/compqsim_collective_probe_tests" \
           "$release_build/compqsim_baseline_dump" \
           "$debug_build/compqsim_dist_tests" \
           "$debug_build/compqsim_wire_fault_tests"; do
  if [[ ! -x "$exe" ]]; then
    echo "run_dist_checks: missing $exe" >&2
    echo "  build first:  scripts/run_checks.sh (configures + builds both presets)" >&2
    exit 1
  fi
done

cd "$root"

echo "==> [1/4] release dist_exec matrix (raw+hipsz scenarios), np 1/2/4/8"
for np in 1 2 4 8; do
  t0=$(date +%s.%N)
  bash "$run_mpi" "$np" "$release_build/compqsim_dist_tests"
  t1=$(date +%s.%N)
  printf '    np=%d wall=%.1fs\n' "$np" "$(echo "$t1 $t0" | awk '{print $1-$2}')"
done

echo "==> [1/4] hip runtime tests (simulate-level singleton;含 MQT 金值若语料可用)"
if [[ -d "$root/corpus/mqtbench" ]]; then
  export COMPQSIM_MQT_CORPUS_DIR="$root/corpus/mqtbench"
fi
bash "$run_mpi" 1 "$release_build/compqsim_hip_runtime_tests"

echo "==> [1/4] collective probe (np=2, exact counts; 无诊断通信验收)"
bash "$run_mpi" 2 "$release_build/compqsim_collective_probe_tests" assert

echo "==> [2/4] debug negatives + representative numerics, np 1/2"
for np in 1 2; do
  bash "$run_mpi" "$np" "$debug_build/compqsim_dist_tests"
done
echo "==> [2/4] wire fault injection (np=2)"
bash "$run_mpi" 2 "$debug_build/compqsim_wire_fault_tests" all

echo "==> [3/4] stats leg: temporary profiling build dir (not a standing preset)"
# 离线机器可经 COMPQSIM_CATCH2_SOURCE 指向本地 Catch2 源码树(与
# cmake/dependencies.cmake 的文档化开关同口径;有 git 代理时不需)。
catch2_args=()
if [[ -n "${COMPQSIM_CATCH2_SOURCE:-}" ]]; then
  catch2_args+=(-DCOMPQSIM_CATCH2_SOURCE="${COMPQSIM_CATCH2_SOURCE}")
fi
cmake --preset dtk-hip-release -B "$prof_build" -DCOMPQSIM_ENABLE_PROFILING=ON \
  "${catch2_args[@]}" >/dev/null
cmake --build "$prof_build" -j >/dev/null
for np in 1 2; do
  bash "$run_mpi" "$np" "$prof_build/compqsim_dist_tests"
done
bash "$run_mpi" 1 "$prof_build/compqsim_hip_runtime_tests"

echo "==> [4/4] frozen baseline compare (read-only; release numerics + profiling counters)"
# 设备列表经 COMPQSIM_VERIFY_DEVICES 透传给 verify_baseline.sh(分片调度);
# 未提供时按运行时可见设备数生成全列表,不写死卡数。独立运行
# verify_baseline.sh 时其自身默认单设备 "0",保持原默认使用体验。
if [[ -z "${COMPQSIM_VERIFY_DEVICES:-}" ]]; then
  vis="$("$release_build/compqsim_cli" --check-config | awk '/^devices \(runtime query\):/ {print $NF; exit}')"
  if ! [[ "$vis" =~ ^[0-9]+$ ]] || (( vis < 1 )); then
    echo "run_dist_checks: cannot determine visible device count for leg4 (compqsim_cli --check-config)" >&2
    exit 1
  fi
  COMPQSIM_VERIFY_DEVICES="$(seq -s, 0 $((vis-1)))"
fi
export COMPQSIM_VERIFY_DEVICES
echo "    leg4 devices: $COMPQSIM_VERIFY_DEVICES"
bash "$root/scripts/verify_baseline.sh" "$release_build" "$prof_build"

# 验收成功后清理临时构建目录(失败时保留以便排查;下次运行会重新配置)。
rm -rf "$prof_build"
echo "run_dist_checks: ALL GREEN"
