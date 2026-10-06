#!/bin/bash
# DTK/DCU环境自检脚本
# 用途：快速检查海光DCU开发环境是否正确配置
# 使用：bash check_env.sh

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

pass_count=0
fail_count=0
warn_count=0

check_pass() {
    echo -e "${GREEN}[PASS]${NC} $1"
    pass_count=$((pass_count + 1))
}

check_fail() {
    echo -e "${RED}[FAIL]${NC} $1"
    fail_count=$((fail_count + 1))
}

check_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
    warn_count=$((warn_count + 1))
}

echo "============================================"
echo "  海光DCU开发环境自检"
echo "============================================"
echo ""

# 1. 检查DTK环境是否加载
echo "--- DTK环境检查 ---"

DTK_ROOT="${DTK_PATH:-/opt/dtk}"
if [ -d "$DTK_ROOT" ]; then
    check_pass "DTK目录: $(readlink -f "$DTK_ROOT")"
else
    check_warn "默认DTK路径不存在；若工具已在PATH可继续"
fi
source_dtk_env() {
    source "$1" || check_warn "DTK env 脚本加载返回非零：$1（脚本内可能有未定义命令）"
}
if [ -n "${DTK_ENV_SH:-}" ]; then
    if [ -f "$DTK_ENV_SH" ]; then source_dtk_env "$DTK_ENV_SH"; else check_fail "DTK_ENV_SH不存在（当前值：$DTK_ENV_SH）"; fi
elif [ -f "$DTK_ROOT/env.sh" ]; then
    source_dtk_env "$DTK_ROOT/env.sh"
elif [ -f "$DTK_ROOT/set_env.sh" ]; then
    source_dtk_env "$DTK_ROOT/set_env.sh"
fi

# 2. 检查hipcc编译器
echo ""
echo "--- 编译器检查 ---"

if command -v hipcc &>/dev/null; then
    check_pass "hipcc命令可用: $(which hipcc)"
    # 显示版本
    hipcc_ver=$(hipcc --version 2>/dev/null | head -3)
    echo "  版本信息: $hipcc_ver"
else
    check_fail "hipcc命令不可用，请执行: 加载实际 DTK_ENV_SH 或 /opt/dtk/env.sh"
fi

if command -v hipify-perl &>/dev/null; then
    check_pass "hipify-perl命令可用: $(which hipify-perl)"
else
    check_warn "hipify-perl命令不可用，如需代码转换请安装或配置PATH"
fi

if command -v hipInfo &>/dev/null; then
    check_pass "hipInfo命令可用: $(which hipInfo)"
else
    check_warn "hipInfo命令不可用"
fi

# 3. 检查DCU驱动
echo ""
echo "--- DCU驱动检查 ---"

if command -v hy-smi &>/dev/null; then
    check_pass "hy-smi命令可用: $(which hy-smi)"
    # 工具文本不是稳定的设备计数接口；实际数量由后面的HIP探针确认
    if hy-smi; then
        check_pass "hy-smi查询成功（观察信息，HIP探针确认设备数量）"
    else
        check_warn "hy-smi查询失败，以HIP runtime探针和部署配置继续定位"
    fi
else
    check_warn "hy-smi工具不可用；不能据此判定驱动未安装，以HIP runtime探针为准"
fi

# 检查内核模块
# 锚定模块名开头，避免 libphy/phy_* 等含 "hy" 子串的无关模块误报
if lsmod 2>/dev/null | awk '{print $1}' | grep -qE "^(hy|dcu)"; then
    check_pass "DCU相关内核模块已加载"
else
    check_warn "未检测到DCU内核模块（可能需加载驱动或重启）"
fi

# 检查设备节点
if compgen -G "/dev/dcu*" >/dev/null || [ -e /dev/kfd ]; then
    dcu_nodes=$(find /dev -maxdepth 1 \( -name "dcu*" -o -name kfd \) | wc -l)
    check_pass "发现 $dcu_nodes 个DCU设备节点"
else
    check_warn "未发现DCU设备节点(/dev/dcu*)"
fi

# 4. 检查HIP运行时
echo ""
echo "--- HIP运行时检查 ---"

if command -v hipInfo &>/dev/null; then
    hipInfo || check_warn "hipInfo返回错误，下面编译探针确认runtime"
else
    check_warn "hipInfo未安装，使用下面的HIP runtime探针"
fi

# 5. 检查关键库
echo ""
echo "--- 关键库检查 ---"

for lib in "libgalaxyhip.so" "libamdhip64.so" "librocblas.so" "libMIOpen.so"; do
    if ldconfig -p 2>/dev/null | grep -F "$lib" >/dev/null; then
        check_pass "$lib 位于系统库缓存"
    else
        check_warn "$lib 未在ldconfig发现，可能由LD_LIBRARY_PATH/其他runtime提供；以编译探针为准"
    fi
done

# 6. 检查环境变量
echo ""
echo "--- 环境变量检查 ---"

if [ -n "${HIP_VISIBLE_DEVICES:-}" ]; then
    check_warn "HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES}（设备可见性受限）"
else
    check_pass "HIP_VISIBLE_DEVICES未设置；实际可见性仍受runtime/容器/scheduler限制，以下探针确认"
fi

echo "HSA_VISIBLE_DEVICES=${HSA_VISIBLE_DEVICES-unset}"

# 7. 快速编译测试
echo ""
echo "--- 快速编译测试 ---"

if command -v hipcc &>/dev/null; then
    test_src=$(mktemp /tmp/hip_test_XXXXXX.cpp)
    cat > "$test_src" <<'EOF'
#include <hip/hip_runtime.h>
#include <cstdio>
int main() {
    int n=0;
    if (hipGetDeviceCount(&n)!=hipSuccess || n<1)return 1;
    printf("HIP visible devices: %d\n",n);
    return 0;
}
EOF
    test_out=$(mktemp /tmp/hip_test_XXXXXX)
    if hipcc -o "$test_out" "$test_src" 2>/dev/null; then
        check_pass "hipcc编译测试成功"
        if "$test_out"; then check_pass "HIP runtime设备可见"; else check_fail "HIP runtime探针失败"; fi
    else
        check_fail "hipcc编译测试失败（请检查DTK环境完整性）"
    fi
    rm -f "$test_src" "$test_out"
else
    check_fail "无法执行编译测试（hipcc不可用）"
fi

# 结果汇总
echo ""
echo "============================================"
echo "  自检结果汇总"
echo "============================================"
echo -e "${GREEN}通过: $pass_count${NC}  ${YELLOW}警告: $warn_count${NC}  ${RED}失败: $fail_count${NC}"
echo ""

if [ "$fail_count" -gt 0 ]; then
    echo -e "${RED}存在关键问题，请根据FAIL项提示修复环境后再进行开发。${NC}"
    echo ""
    echo "常见修复步骤："
    echo "  1. 加载DTK环境: 加载实际 DTK_ENV_SH 或 /opt/dtk/env.sh"
    echo "  2. 检查设备挂载、权限和匹配的驱动/runtime"
    echo "  3. 按当前驱动文档定位；自检不修改驱动或系统权限"
    exit 1
elif [ "$warn_count" -gt 0 ]; then
    echo -e "${YELLOW}环境基本可用，但存在警告项，建议检查后继续。${NC}"
    exit 0
else
    echo -e "${GREEN}所有检查通过，DCU开发环境配置正常！${NC}"
    exit 0
fi