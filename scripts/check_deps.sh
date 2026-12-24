#!/usr/bin/env bash
# 长期架构守卫（Task 13 扩展）：
# 1. HIP/MPI/external-hipPFPL 头文件边界；
# 2. src/ 一级内部模块依赖方向矩阵 + 全图无环（DFS 环路检测）；
# 3. 查询 TU（distributed_result.cpp）禁止直接或间接依赖 ExecutionContext/planner/quality；
# 4. 公开头（include/compqsim/*.hpp）不含 HIP/MPI/RCCL 实现类型；
# 5. 业务层（src/ 除 core/startup_env.cpp 外）禁止散落 std::getenv / getenv；
# 6. 已删除历史兼容符号防回潮；
# 7. 各构建条件下链接期互斥工厂定义唯一且 stub 契约完整。
set -euo pipefail

if [[ $# -ge 1 && -n "${1:-}" ]]; then
  root="$(cd "$1" && pwd)"
else
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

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

# 规则 1：一级内部模块依赖方向 + 全图无环守卫
if ! python3 - "$root" <<'MOD_EOF'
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
graph = {}
for dirpath, _dirs, files in os.walk(root):
    for name in files:
        if not name.endswith((".cpp", ".hpp", ".h", ".hip", ".inc")):
            continue
        path = os.path.join(dirpath, name)
        rel = os.path.relpath(path, root)
        owner = module_of(path)
        graph.setdefault(owner, set())
        text = open(path, errors="ignore").read()
        for inc in re.findall(r'#include\s*"([^"]+)"', text):
            cand = os.path.normpath(os.path.join(root, inc))
            if not os.path.exists(cand):
                cand = os.path.normpath(os.path.join(dirpath, inc))
                if not os.path.exists(cand):
                    continue
            if not os.path.abspath(cand).startswith(os.path.abspath(root) + os.sep):
                continue
            target = module_of(cand)
            if target == owner:
                continue
            graph.setdefault(target, set())
            graph[owner].add(target)
            if target in FORBIDDEN.get(owner, set()):
                violations.append(f"{rel}: #include \"{inc}\" ({owner} -> {target})")

WHITE, GRAY, BLACK = 0, 1, 2
color = {n: WHITE for n in graph}
cycles = []

def dfs(u, path):
    color[u] = GRAY
    for v in sorted(graph.get(u, ())):
        if color.get(v, WHITE) == GRAY:
            idx = path.index(v)
            cycles.append(" -> ".join(path[idx:] + [v]))
        elif color.get(v, WHITE) == WHITE:
            dfs(v, path + [v])
    color[u] = BLACK

for node in sorted(graph):
    if color[node] == WHITE:
        dfs(node, [node])

failed = False
if violations:
    failed = True
    print("check_deps: FAIL - forbidden module include directions:", file=sys.stderr)
    for v in sorted(set(violations)):
        print(f"  {v}", file=sys.stderr)
if cycles:
    failed = True
    print("check_deps: FAIL - top-level internal module dependency cycle detected:", file=sys.stderr)
    for c in sorted(set(cycles)):
        print(f"  {c}", file=sys.stderr)
sys.exit(1 if failed else 0)
MOD_EOF
then
  echo "check_deps: FAIL - module include direction / acyclicity rules" >&2
  exit 1
fi

# 规则 2：公开头不含 HIP/MPI/RCCL 实现类型；业务层禁止散落 getenv
if ! python3 - "$root" <<'HDR_EOF'
import os, re, sys

root = sys.argv[1]

def strip_comments(text):
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    text = re.sub(r'//[^\n]*', ' ', text)
    return text

inc_dir = os.path.join(root, "include")
impl_type_rx = re.compile(
    r'\b(hipStream_t|hipError_t|hipEvent_t|hipDeviceptr_t|hipMemoryType|dim3|'
    r'MPI_Comm|MPI_Request|MPI_Datatype|MPI_Status|MPI_Op|MPI_Info|'
    r'ncclComm_t|ncclResult_t|ncclUniqueId|ncclDataType_t)\b'
)
hdr_errors = []
for dirpath, _dirs, files in os.walk(inc_dir):
    for fn in sorted(files):
        if not fn.endswith((".hpp", ".h")):
            continue
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, root)
        code = strip_comments(open(p, errors="ignore").read())
        hits = sorted(set(impl_type_rx.findall(code)))
        if hits:
            hdr_errors.append(f"{rel}: leaked impl types {hits}")

if hdr_errors:
    print("check_deps: FAIL - public headers contain HIP/MPI/RCCL implementation types:", file=sys.stderr)
    for e in hdr_errors:
        print(f"  {e}", file=sys.stderr)
    sys.exit(1)

src_dir = os.path.join(root, "src")
getenv_rx = re.compile(r'(?:std::|\b)getenv\s*\(')
getenv_errors = []
for dirpath, _dirs, files in os.walk(src_dir):
    for fn in sorted(files):
        if not fn.endswith((".cpp", ".hpp", ".h", ".hip", ".inc")):
            continue
        p = os.path.join(dirpath, fn)
        rel = os.path.relpath(p, root)
        if rel == os.path.join("src", "core", "startup_env.cpp"):
            continue
        code = strip_comments(open(p, errors="ignore").read())
        if getenv_rx.search(code):
            getenv_errors.append(rel)

if getenv_errors:
    print("check_deps: FAIL - scattered getenv() outside src/core/startup_env.cpp:", file=sys.stderr)
    for e in getenv_errors:
        print(f"  {e}", file=sys.stderr)
    sys.exit(1)
HDR_EOF
then
  echo "check_deps: FAIL - public header / getenv rules" >&2
  exit 1
fi

# 规则 3：旧符号与已删除兼容入口防回潮
old_hits=$(grep -rnE '\bIPC1\b|ipc_[a-z_]+\(|enable_device_ipc|kTag(Wire|Desc|IpcAck)Base|aggregate_blocks|aggregate_bytes|complete_may_block|MpiBlockExchange|IpcSlabManager|PackingConfig|message_upper_bound|kPacketBlockOverheadBytes|\bensure_staging\(|set_staging_limit|copy_h2d_batch|stage_d2h_batch|staging_event_ready|commit_d2h_batch|fail_staging_alloc_for_test|submit_poll_delay_for_test|async_error_after_submits_for_test|async_error_on_check_for_test|fail_unique_id_for_test|BulkTransportLease|physical_id_hash\(|ScatterCursor|staged_host|compression_env\.hpp|describe_compression_environment' \
  "$root/src" "$root/include" "$root/apps" "$root/benchmark" "$root/utils" "$root/tests" 2>/dev/null \
  --include='*.cpp' --include='*.hpp' --include='*.hip' --include='*.inc' || true)
if [[ -n "$old_hits" ]]; then
  echo "check_deps: FAIL - legacy exchange/compatibility symbols remain:" >&2
  echo "$old_hits" >&2
  exit 1
fi

# 规则 4：查询侧依赖隔离守卫(Task 1)
if ! python3 - "$root" <<'QRY_EOF'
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
QRY_EOF
then
  echo "check_deps: FAIL - query context isolation" >&2
  exit 1
fi

# 规则 5：工厂定义唯一性与 stub 契约守卫(Task 11)
if ! python3 - "$root" <<'GUARD_EOF'
import os, re, sys

root = sys.argv[1]
src_root = os.path.join(root, "src")
cmake_text = open(os.path.join(root, "CMakeLists.txt"), errors="ignore").read()

FACTORIES = [
    ("create_execution_context",
     r"std::unique_ptr<ExecutionContext>\s+create_execution_context\s*\([^)]*\)\s*\{"),
    ("create_query_context",
     r"std::unique_ptr<QueryContext>\s+create_query_context\s*\([^)]*\)\s*\{"),
    ("create_device_allocator",
     r"std::unique_ptr<DeviceAllocator>\s+create_device_allocator\s*\([^)]*\)\s*\{"),
    ("initialize_execution_session",
     r"ExecutionSessionInfo\s+initialize_execution_session\s*\([^)]*\)\s*\{"),
    ("simulate",
     r"SimulationResult\s+simulate\s*\([^)]*\)\s*\{"),
    ("SimulationResult::num_qubits",
     r"std::size_t\s+SimulationResult::num_qubits\s*\(\s*\)\s*const\s*\{"),
    ("create_device_bulk_transport",
     r"std::unique_ptr<DeviceBulkTransport>\s+create_device_bulk_transport\s*\([^)]*\)\s*\{"),
]

all_sources = []
for dirpath, _dirs, files in os.walk(src_root):
    for fn in files:
        if fn.endswith((".cpp", ".hip")):
            all_sources.append(os.path.join(dirpath, fn))

errors = []
for name, pat in FACTORIES:
    rx = re.compile(pat, re.S)
    real_files, stub_files = [], []
    for path in all_sources:
        text = open(path, errors="ignore").read()
        if rx.search(text):
            rel = os.path.relpath(path, root)
            if rel.endswith("_stub.cpp"):
                stub_files.append(rel)
            else:
                real_files.append(rel)
    if len(real_files) != 1 or len(stub_files) != 1:
        errors.append(
            f"factory {name}: expected 1 real + 1 stub, found real={real_files}, stub={stub_files}")

stubs = sorted(os.path.relpath(p, root) for p in all_sources if p.endswith("_stub.cpp"))
if len(stubs) != 6:
    errors.append(f"expected 6 *_stub.cpp files, found {len(stubs)}: {stubs}")
for srel in stubs:
    stext = open(os.path.join(root, srel), errors="ignore").read()
    if "throw std::runtime_error" not in stext:
        errors.append(f"stub {srel} missing explicit throw std::runtime_error")
    non_comment_hits = [
        line for line in cmake_text.splitlines()
        if srel in line and not line.lstrip().startswith("#")
    ]
    if len(non_comment_hits) != 1:
        errors.append(f"stub {srel} expected 1 non-comment CMake entry, found {len(non_comment_hits)}")

if errors:
    print("check_deps: FAIL - factory uniqueness / stub contract violation:", file=sys.stderr)
    for e in errors:
        print(f"  {e}", file=sys.stderr)
    sys.exit(1)
GUARD_EOF
then
  echo "check_deps: FAIL - factory uniqueness guard" >&2
  exit 1
fi

echo "check_deps: OK (HIP/MPI boundaries, module acyclicity, public headers, getenv centralization, query isolation, legacy-symbol ban, factory uniqueness)"
