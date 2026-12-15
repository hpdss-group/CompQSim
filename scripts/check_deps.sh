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
# 解析 #include "..." 的目标模块,禁止反向边。基线清单只减不增:基线条目
# 消失(边已消除)同样判失败,迫使同步删除基线行——步骤 4d(所有权注入)
# 完成后须清零 communication->memory 三边并删除基线。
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
# 步骤 4d 前的已知基线:(文件相对路径, 目标包含原文)。只减不增。
BASELINE = {
    ("communication/wire_format.cpp", "memory/memory_manager.hpp"),
    ("communication/mpi_exchange.cpp", "memory/memory_manager.hpp"),
    ("communication/mpi_session.cpp", "memory/memory_manager.hpp"),
}

def module_of(path):
    parts = os.path.relpath(path, root).split(os.sep)
    return parts[0] if len(parts) > 1 else "core"

violations = []
seen_baseline = set()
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
            if target == owner or owner == "runtime":
                continue
            if target in FORBIDDEN.get(owner, set()):
                key = (rel, inc)
                if key in BASELINE:
                    seen_baseline.add(key)
                else:
                    violations.append(f"{rel}: #include \"{inc}\" ({owner} -> {target})")

failed = False
if violations:
    failed = True
    print("check_deps: FAIL - forbidden module include directions:", file=sys.stderr)
    for v in sorted(set(violations)):
        print(f"  {v}", file=sys.stderr)
stale = BASELINE - seen_baseline
if stale:
    failed = True
    print("check_deps: FAIL - stale baseline entries (edge gone; remove line):",
          file=sys.stderr)
    for rel, inc in sorted(stale):
        print(f"  {rel}: {inc}", file=sys.stderr)
sys.exit(1 if failed else 0)
PYEOF
then
  echo "check_deps: FAIL - module include direction rules" >&2
  exit 1
fi
echo "check_deps: OK (HIP/MPI boundaries, standalone compression, module directions)"
