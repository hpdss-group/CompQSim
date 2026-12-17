// compression/quality:质量矩、预算账本、组重认证与原子安装的唯一模块。
// 窗口/组/阶段的质量结算只经此模块(guarded moments + WindowBudgetLedger +
// apply_alias_proposals),旧位置头文件已删除。
#pragma once

#include "compression/quality/alias_selection.hpp"
#include "compression/quality/budget_ledger.hpp"
#include "compression/quality/moments.hpp"
