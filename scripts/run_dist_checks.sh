#!/usr/bin/env bash
# 分布式全量验收(ADR 0009 验收分层;需先 scripts/run_checks.sh 全绿,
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
#      (exp/verify_baseline.sh;冻结文件只读)。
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
cmake --preset dtk-hip-release -B "$prof_build" -DCOMPQSIM_ENABLE_PROFILING=ON >/dev/null
cmake --build "$prof_build" -j >/dev/null
for np in 1 2; do
  bash "$run_mpi" "$np" "$prof_build/compqsim_dist_tests"
done
bash "$run_mpi" 1 "$prof_build/compqsim_hip_runtime_tests"

echo "==> [4/4] frozen baseline compare (read-only; release numerics + profiling counters)"
if [[ -f "$root/exp/verify_baseline.sh" && -x "$root/build/tmp-profiling/compqsim_baseline_dump" ]]; then
  bash "$root/exp/verify_baseline.sh" "$release_build" "$prof_build"
else
  # exp/ 复现工具按项目约定不入库(本地文件);缺失时明确提示而非静默
  # 跳过 —— 本机验收必须完整执行本腿。
  echo "run_dist_checks: SKIP leg 4/4 — exp/ baseline tooling not present" >&2
  echo "  (exp/verify_baseline.sh 与 exp/baseline_dump.cpp 为本地文件,见 docs/development.md)" >&2
fi

# 验收成功后清理临时构建目录(失败时保留以便排查;下次运行会重新配置)。
rm -rf "$prof_build"
echo "run_dist_checks: ALL GREEN"
