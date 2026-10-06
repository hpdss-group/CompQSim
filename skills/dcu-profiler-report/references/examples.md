# dcu-profiler-report Examples

Run commands from the project root unless noted otherwise.

## Environment Probe

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("hip:", torch.version.hip)
print("device:", torch.cuda.get_device_name(0))
print("gcn:", torch.cuda.get_device_properties(0).gcnArchName)
PY
hipcc --version
which hipprof || true
which rocprof || true
which rocprofv3 || true
which rocprof-compute || true
```

## 首次采集与候选比较

```bash
# 从应用工程根目录运行，替换为实际 idle card 与 workload；set -o pipefail 保留失败状态
set -o pipefail
DEVICE=0
version=v000_baseline
PROFILE_DIR=".dcu-profile/profile-artifacts/$version"
APP=(python /path/to/benchmark.py)
mkdir -p "$PROFILE_DIR"
if ! hy-smi > "$PROFILE_DIR/device-status.txt" 2>&1; then
  rocm-smi > "$PROFILE_DIR/device-status.txt" 2>&1
fi
HIP_VISIBLE_DEVICES="$DEVICE" "${APP[@]}" 2>&1 | tee "$PROFILE_DIR/benchmark.log"
HIP_VISIBLE_DEVICES="$DEVICE" hipprof "${APP[@]}" 2>&1 | tee "$PROFILE_DIR/hipprof.txt"
```

候选使用另一个 version 目录，保持相同设备/输入/计时口径。设备工具不可用时记录失败并说明数据限制。
XProf/XCompute 与 hipprof 参数和原件不同，按 [工具入口](../../hygon-hip-kernel-optimizer/references/dcu_metrics_guide.md) 选择实际支持的路径。

## 内存校准与深入采集

需要解释有效带宽时，复用同环境校准或运行：

```bash
bash <skill-root>/scripts/measure-device-bandwidth.sh \
  --hip-visible-devices 0 --output .dcu-profile/device-bandwidth.txt
# 如需已有 Docker 容器，另加 --docker <container> --workdir <container-project>
```

PyTorch read-reduce 包含 reduction 工作，结果是实测比较基线，不是硬件峰值认证。
PMC、SQTT、ISA 和资源采集用 [hipprof 指南](../../hygon-hip-kernel-optimizer/references/hipprof-guide.md)
或 [XProf/XCompute 指南](../../hygon-hip-kernel-optimizer/references/xprof-xcompute-guide.md)；不要在此再复制易过时的版本参数。

## 生成 digest 草稿

```bash
python3 <skill-root>/scripts/dcu_profile_digest.py \
  --hipprof .dcu-profile/profile-artifacts/v001_candidate/hipprof.txt \
  --baseline-hipprof .dcu-profile/profile-artifacts/v000_baseline/hipprof.txt \
  --benchmark-log .dcu-profile/profile-artifacts/v001_candidate/benchmark.log \
  --kernel-regex "<kernel-name-pattern>" --operator "<operator>" \
  --output .dcu-profile/profile-artifacts/v001_candidate/digest.md
```

helper 仅作初步文本归纳；人工核对原件/单位/范围，再按 [报告模板](report-template.md) 补证据与一项下一步修改。

## rocprof / rocprofv3 Escalation

以下保留 AMD 上游工具的参考配方；只有目标 Hygon 安装明确支持相应采集时使用。先核对实际 --help 和小探针；工具存在不证明支持当前 gfx。

Use this when `hipprof` identifies the hot kernel but does not explain the
mechanism.

```bash
version=v002_counters
mkdir -p ".dcu-profile/profile-artifacts/$version"
rocprof --stats -o ".dcu-profile/profile-artifacts/$version/rocprof.csv" \
  python test/<family>/benchmark_<op>.py
```

If the target system provides `rocprofv3`:

```bash
version=v002_trace
mkdir -p ".dcu-profile/profile-artifacts/$version"
rocprofv3 --kernel-trace --stats --output-format csv \
  --output-file ".dcu-profile/profile-artifacts/$version/rocprofv3" \
  -- python test/<family>/benchmark_<op>.py
```

## rocprof-compute Escalation

同样只用于已核验可采集当前 Hygon 目标的安装；以下参数不是 DTK 通用接口。

Use this when kernel-level counters are needed.

```bash
version=v003_compute
mkdir -p ".dcu-profile/profile-artifacts/$version"
rocprof-compute profile -n "$version" --path ".dcu-profile/profile-artifacts/$version" \
  -- python test/<family>/benchmark_<op>.py
rocprof-compute analyze -p ".dcu-profile/profile-artifacts/$version/$version" \
  | tee ".dcu-profile/profile-artifacts/$version/rocprof-compute.txt"
```

## Synchronization Pattern

Use explicit synchronization in ad hoc benchmark code:

```python
for _ in range(warmup):
    op(*args)
torch.cuda.synchronize()

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
start.record()
for _ in range(repeats):
    op(*args)
end.record()
torch.cuda.synchronize()
latency_ms = start.elapsed_time(end) / repeats
```

## Digest Checklist

Every digest should answer:

- Which operator, wrapper, binding, and kernel path was profiled?
- Which shape/dtype/gfx config was selected?
- What changed versus baseline or parent?
- Is the dominant cost HIP API launch, memcpy/memset, kernel execution, config
  dispatch, memory path, compute path, resource pressure, or codegen?
- What one edit should be tried next?
