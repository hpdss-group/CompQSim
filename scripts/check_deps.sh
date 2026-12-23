#!/usr/bin/env bash
# 依赖方向守卫：HIP 头文件只允许出现在 src/backend/hip、tests/hip 与 benchmark/
# （基准程序为 HIP 编译单元，属于被守卫边界的一部分）；
# MPI 头文件（mpi.h 等）只允许出现在 src/communication 与 tests/mpi
# （公开头与 core 数据模型保持 MPI-free）。
# 扫描范围含 utils/。
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

violations=$(grep -rlE '#include[[:space:]]*[<"]hip/' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  | grep -v -E "^$root/src/backend/hip/|^$root/tests/hip/|^$root/benchmark/" || true)

if [[ -n "$violations" ]]; then
  echo "check_deps: FAIL - HIP includes outside src/backend/hip, tests/hip and benchmark:" >&2
  echo "$violations" >&2
  exit 1
fi

native_violations=$(grep -rlE '#include[[:space:]]*[<"]hippfpl/' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  || true)

if [[ -n "$native_violations" ]]; then
  echo "check_deps: FAIL - external hipPFPL includes:" >&2
  echo "$native_violations" >&2
  exit 1
fi

mpi_violations=$(grep -rlE '#include[[:space:]]*[<"]mpi' \
  "$root/src" "$root/include" "$root/apps" "$root/examples" "$root/tests" "$root/benchmark" "$root/utils" 2>/dev/null \
  | grep -v -E "^$root/src/communication/|^$root/tests/mpi/" || true)

if [[ -n "$mpi_violations" ]]; then
  echo "check_deps: FAIL - MPI includes outside src/communication and tests/mpi:" >&2
  echo "$mpi_violations" >&2
  exit 1
fi
# 模块包含方向守卫(职责矩阵,见 docs/architecture.md):按 src/ 一级目录
# 解析 #include "..." 的目标模块,禁止反向边。步骤 4d(所有权注入)已完
# 成:communication->memory 三边清零,基线清单随之删除,任何反向边即失败。
if ! python3 - "$root" <<'PYEOF'
import os, re, sys

root = os.path.join(sys.argv[1], "src")
FORBIDDEN = {
    "state": {"communication"},
    "compression": {"runtime", "planner"},
    "backend": {"runtime", "communication"},
    "core": {"frontend", "planner", "state", "compression", "communication",
             "runtime", "backend", "memory"},
    "frontend": {"backend", "runtime", "communication", "memory", "state",
                 "planner"},
    "planner": {"backend", "runtime", "communication", "memory", "state",
                "compression"},
    "communication": {"backend", "planner", "frontend", "state", "runtime",
                      "memory"},
    "memory": {"backend", "runtime", "frontend", "planner", "state",
               "communication"},
}
def module_of(path):
    parts = os.path.relpath(path, root).split(os.sep)
    return parts[0] if len(parts) > 1 else "core"

violations = []
for dirpath, _dirs, files in os.walk(root):
    for name in files:
        if not name.endswith((".cpp", ".hpp", ".h", ".hip", ".inc")):
            continue
        path = os.path.join(dirpath, name)
        rel = os.path.relpath(path, root)
        owner = module_of(path)
        text = open(path, errors="ignore").read()
        for inc in re.findall(r'#include\s*"([^"]+)"', text):
            cand = os.path.normpath(os.path.join(root, inc))
            if not os.path.exists(cand):
                cand = os.path.normpath(os.path.join(dirpath, inc))
                if not os.path.exists(cand):
                    continue
            target = module_of(cand)
            if target == owner:
                continue
            if target in FORBIDDEN.get(owner, set()):
                violations.append(f"{rel}: #include \"{inc}\" ({owner} -> {target})")

failed = False
if violations:
    failed = True
    print("check_deps: FAIL - forbidden module include directions:", file=sys.stderr)
    for v in sorted(set(violations)):
        print(f"  {v}", file=sys.stderr)
sys.exit(1 if failed else 0)
PYEOF
then
  echo "check_deps: FAIL - module include direction rules" >&2
  exit 1
fi
# 旧符号禁止守卫(RCCL 迁移唯一路径,计划 C11/Step3):已删除的 IPC/打包/
# 旧交换符号在源码零命中(文档与 exp/ 历史材料不在扫描范围)。
old_hits=$(grep -rnE '\bIPC1\b|ipc_[a-z_]+\(|enable_device_ipc|kTag(Wire|Desc|IpcAck)Base|aggregate_blocks|aggregate_bytes|complete_may_block|MpiBlockExchange|IpcSlabManager|PackingConfig|message_upper_bound|kPacketBlockOverheadBytes|\bensure_staging\(|set_staging_limit|copy_h2d_batch|stage_d2h_batch|staging_event_ready|commit_d2h_batch|fail_staging_alloc_for_test|submit_poll_delay_for_test|async_error_after_submits_for_test|async_error_on_check_for_test|fail_unique_id_for_test|BulkTransportLease|physical_id_hash\(|ScatterCursor|staged_host|compression_env\.hpp|describe_compression_environment' \
  "$root/src" "$root/include" "$root/apps" "$root/benchmark" "$root/utils" "$root/tests" 2>/dev/null \
  --include='*.cpp' --include='*.hpp' --include='*.hip' --include='*.inc' || true)
if [[ -n "$old_hits" ]]; then
  echo "check_deps: FAIL - legacy exchange symbols remain:" >&2
  echo "$old_hits" >&2
  exit 1
fi
# 查询侧依赖隔离守卫(Task 1):distributed_result.cpp 不得直接或间接依赖
# backend/execution_context.hpp、planner/ 或 compression/quality/。
if ! python3 - "$root" <<'PYEOF'
import os, re, sys

src_root = os.path.join(sys.argv[1], "src")
inc_root = os.path.join(sys.argv[1], "include")
entry = os.path.join(src_root, "runtime", "distributed_result.cpp")
visited = set()
stack = [entry]
forbidden = []

while stack:
    cur = stack.pop()
    if cur in visited:
        continue
    visited.add(cur)
    rel = os.path.relpath(cur, src_root) if cur.startswith(src_root) else os.path.relpath(cur, sys.argv[1])
    if rel == "backend/execution_context.hpp" or rel.startswith("planner/") or rel.startswith("compression/quality/"):
        forbidden.append(rel)
    text = open(cur, errors="ignore").read()
    for inc in re.findall(r'#include\s*"([^"]+)"', text):
        for base in (os.path.dirname(cur), src_root, inc_root):
            cand = os.path.normpath(os.path.join(base, inc))
            if os.path.isfile(cand):
                stack.append(cand)
                break

if forbidden:
    print("check_deps: FAIL - query TU transitively includes forbidden headers:", file=sys.stderr)
    for f in sorted(set(forbidden)):
        print(f"  {f}", file=sys.stderr)
    sys.exit(1)
PYEOF
then
  echo "check_deps: FAIL - query context isolation" >&2
  exit 1
fi
echo "check_deps: OK (HIP/MPI boundaries, standalone compression, module directions, legacy-symbol ban)"
