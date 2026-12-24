#!/usr/bin/env bash
# 架构守卫负例自测脚本（Task 13）：
# 在临时沙箱副本中逐一注入 6 类违规，验证 scripts/check_deps.sh 均能准确检出并返回非零退出码。
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
guard="$repo/scripts/check_deps.sh"
tmp="$(mktemp -d /tmp/compqsim_check_deps_selftest.XXXXXX)"
trap 'rm -rf "$tmp"' EXIT

cp "$repo/CMakeLists.txt" "$tmp/"
for d in src include apps examples tests benchmark utils; do
  if [[ -d "$repo/$d" ]]; then
    cp -a "$repo/$d" "$tmp/$d"
  fi
done

# 0. 基线正例必须通过
bash "$guard" "$tmp" >/dev/null

expect_fail() {
  local name="$1"
  local expected_pattern="$2"
  local out
  if out=$(bash "$guard" "$tmp" 2>&1); then
    echo "test_check_deps: FAIL [$name] - expected non-zero exit, got 0" >&2
    exit 1
  fi
  if ! echo "$out" | grep -qE "$expected_pattern"; then
    echo "test_check_deps: FAIL [$name] - output did not match /$expected_pattern/:" >&2
    echo "$out" >&2
    exit 1
  fi
  echo "test_check_deps: PASS [$name]"
}

# 1. 一级内部模块环路
mkdir -p "$tmp/src/mod_a" "$tmp/src/mod_b"
printf '#include "mod_b/b.hpp"\n' > "$tmp/src/mod_a/a.hpp"
printf '#include "mod_a/a.hpp"\n' > "$tmp/src/mod_b/b.hpp"
expect_fail "module_cycle" "dependency cycle detected"
rm -rf "$tmp/src/mod_a" "$tmp/src/mod_b"

# 2. 查询 TU 间接依赖 ExecutionContext
cp "$tmp/src/runtime/distributed_result.cpp" "$tmp/distributed_result.cpp.bak"
printf '\n#include "backend/execution_context.hpp"\n' >> "$tmp/src/runtime/distributed_result.cpp"
expect_fail "query_isolation" "query TU transitively includes forbidden headers"
mv "$tmp/distributed_result.cpp.bak" "$tmp/src/runtime/distributed_result.cpp"

# 3. 公开头泄露 HIP/MPI 实现类型
cp "$tmp/include/compqsim/options.hpp" "$tmp/options.hpp.bak"
printf '\nstruct Leaked { hipStream_t s; MPI_Comm c; };\n' >> "$tmp/include/compqsim/options.hpp"
expect_fail "public_header_impl_types" "public headers contain HIP/MPI/RCCL implementation types"
mv "$tmp/options.hpp.bak" "$tmp/include/compqsim/options.hpp"

# 4. 业务层散落 getenv
cp "$tmp/src/runtime/window_driver.cpp" "$tmp/window_driver.cpp.bak"
printf '\nstatic const char* leaked_env_probe() { return std::getenv("LEAK"); }\n' >> "$tmp/src/runtime/window_driver.cpp"
expect_fail "scattered_getenv" "scattered getenv\(\) outside src/core/startup_env\.cpp"
mv "$tmp/window_driver.cpp.bak" "$tmp/src/runtime/window_driver.cpp"

# 5. 已删除历史兼容符号回潮
cp "$tmp/src/runtime/window_driver.cpp" "$tmp/window_driver.cpp.bak"
printf '\n// legacy regression check: MpiBlockExchange\n' >> "$tmp/src/runtime/window_driver.cpp"
expect_fail "legacy_symbol_ban" "legacy exchange/compatibility symbols remain"
mv "$tmp/window_driver.cpp.bak" "$tmp/src/runtime/window_driver.cpp"

# 6. 工厂定义重复
cat > "$tmp/src/backend/hip/session/dup_factory_test.cpp" << 'DUP_EOF'
std::unique_ptr<ExecutionContext> create_execution_context(int) { return nullptr; }
DUP_EOF
expect_fail "duplicate_factory" "factory create_execution_context: expected 1 real \+ 1 stub"
rm -f "$tmp/src/backend/hip/session/dup_factory_test.cpp"

bash "$guard" "$tmp" >/dev/null
echo "test_check_deps: ALL 6 NEGATIVE CASES + BASELINE PASSED"
