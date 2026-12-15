#!/usr/bin/env bash
# 黄金包采集/比对:运行 dist 测试的 [golden] 用例(逐 stage 逐块包摘要),
# 与入库基线排序后逐字节比对。有意改动编码后用 --update 复采并审 diff。
# 用法: golden_check.sh <np> <compqsim_dist_tests> <baseline.txt> [--update]
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

np="${1:?用法: golden_check.sh <np> <exe> <baseline> [--update]}"
exe="${2:?用法: golden_check.sh <np> <exe> <baseline> [--update]}"
baseline="${3:?用法: golden_check.sh <np> <exe> <baseline> [--update]}"
mode="${4:-check}"
if [[ "$mode" != "check" && "$mode" != "--update" ]]; then
  echo "golden_check: 未知模式 '$mode'(仅 check / --update)" >&2
  exit 2
fi

# 钉住有效的压缩配置: unset 全部仍在生效的开关(见 compression_env kFlags),
# 再置位采集与确定性 dither 重放。retired 开关不 unset —— 命中即启动失败,响亮报错。
for v in \
  COMPQSIM_PFPL_BUCKET_RELOAD COMPQSIM_PFPL_BUDGET_FAST_PIPELINE \
  COMPQSIM_PFPL_BUDGET_FAST_RELOAD COMPQSIM_PFPL_BUDGET_FUSED_CHECKS \
  COMPQSIM_PFPL_BUDGET_REUSE_DENSITY COMPQSIM_PFPL_DIRECT_INPUT \
  COMPQSIM_PROOF_REAL_DITHER_FAST_MATH COMPQSIM_PROOF_REAL_DITHER_FAST_RELOAD \
  COMPQSIM_S3_PIPELINE COMPQSIM_SHADOW_DEBIT COMPQSIM_PROOF_REAL_RECEIPTS \
  COMPQSIM_NORM_AUDIT COMPQSIM_TEMPLATE_SUBTYPE_ABLATION COMPQSIM_RUNTIME_TRACE; do
  unset "$v" || true
done
export COMPQSIM_GOLDEN_CAPTURE=1
export COMPQSIM_PROOF_REAL_DITHER_KEY_REPLAY=1
export COMPQSIM_MPI_TIMEOUT="${COMPQSIM_MPI_TIMEOUT:-600}"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# run_mpi.sh 聚合各 rank 退出码;用例内触发断言失败即非零退出。
if ! bash "$root/tests/mpi/run_mpi.sh" "$np" "$exe" "[golden]" \
      >"$tmp/stdout.txt" 2>"$tmp/stderr.txt"; then
  echo "golden_check: 采集运行失败(np=$np),stderr 尾部:" >&2
  tail -n 30 "$tmp/stderr.txt" >&2
  exit 1
fi

grep -E '^GOLDEN' "$tmp/stdout.txt" | LC_ALL=C sort >"$tmp/captured.txt" || true
if [[ ! -s "$tmp/captured.txt" ]] || ! grep -q '^GOLDENSTATS ' "$tmp/captured.txt"; then
  echo "golden_check: 未采集到 GOLDEN 行([golden] 用例未实际运行?)" >&2
  exit 1
fi

if [[ "$mode" == "--update" ]]; then
  cp "$tmp/captured.txt" "$baseline"
  echo "golden_check: 已更新基线 $baseline($(wc -l <"$baseline") 行,np=$np)"
  exit 0
fi

if [[ ! -f "$baseline" ]]; then
  echo "golden_check: 基线不存在: $baseline" >&2
  exit 1
fi
if diff -u "$baseline" "$tmp/captured.txt" >"$tmp/diff.txt"; then
  echo "golden_check: PASS np=$np $(wc -l <"$tmp/captured.txt") 行与基线逐字节一致"
else
  echo "golden_check: FAIL np=$np 与基线 $baseline 不一致(前 80 行 diff):" >&2
  head -n 80 "$tmp/diff.txt" >&2
  echo "golden_check: 若为有意改动,审 diff 后运行: $0 $np $exe $baseline --update" >&2
  exit 1
fi
