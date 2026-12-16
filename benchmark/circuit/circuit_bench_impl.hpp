// 电路级端到端基准:统一入口(R2),输入为冻结的 MQT 电路 QASM + 元数据,
// 经生产 simulate() 集体入口执行。每个进程只运行一个 实例×模式×精度
// 配置;批量扫描/超时/失败分类由外层 benchmark/circuit/scripts/corpus_bench.py 承担
//(执行类失败在 simulate 内走 MPI_Abort,本进程无法就地落盘,由外层按
// 退出码与 stderr 分类补记)。
//
// 压缩入口仅为四种固定 fidelity profile；预算统一为 --fidelity-budget。
//
// 计时协议(R4):
//   - session 初始化、QASM 读取/广播、解析各自单独计时,不混入 simulate;
//   - 每次重复:全体 rank barrier 对齐 → 各自测 simulate() 墙钟 → 取 max
//     为该次作业墙钟;新鲜初态(每轮新 SimulationResult,旧结果与载荷在
//     下一轮计时区间外析构);
//   - 预热轮(默认 1)不计入;正式轮(默认 5)报告 median/IQR/min/max 与
//     全部原值;查询与数值校验在计时区间之外;
//   - 三时间并列(墙钟 / host_submit / device):压缩器内部存在同步,
//     局部耗时不可相加;后两者仅统计构建(COMPQSIM_ENABLE_PROFILING)
//     可用,否则为 null(不以零值冒充,RunStats.performance_collected)。
//
// 数值验证(§5.2 分层;全部为集体查询,各 rank 成对调用):
//   none            不验证(正式结论不得只依赖该档)
//                   (大规模一般电路:状态=部分验证,由汇总层标注)
//   ref             全振幅参考态(二进制单rank<=32q,文本<=24q,--state-file):
//                   归一化 fidelity、范数偏差、相位对齐后 L2;分块批量
//                   流式累积,不将全态一次聚合到单点
//   ref-h           同 ref 但仅按 H=1-预算 一侧计分(语料质量验收档)
//   analytic:ghz    GHZ 解析参考(两个非零振幅;大规模可用的流式 overlap)
//   analytic:w      W 态解析参考(n 个单激发振幅)
//   阈值:--fidelity-min(未设=只报告不判失败)、--norm-tol(默认 1e-3);
//   超阈值 → status=accuracy_failed,退出码 3(记录仍完整落盘)。
//
// 输出(R6):rank 0 追加一行 JSON(JSONL)到 --out 并打印到 stdout;
// 人类可读进度走 stderr。QASM 以 SHA-256 冻结,与 meta 中 qasm_sha256
// 核对,不一致 = config_error;统计不可用时字段为 null,缺失不填 0。
//
// 退出码:0 成功;2 参数/输入/不支持(配置类,全部 rank 一致);3 数值
// 验证未过;1 罕见的非集合统一 runtime 错误;执行类失败经 MPI_Abort(42)
// 由外层脚本按退出码与 stderr 分类。
#pragma once

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "backend/execution_context.hpp"
#include "backend/workspace_layout.hpp"
#include "communication/mpi_session.hpp"
#include "compqsim/circuit.hpp"
#include "compqsim/circuit_validation.hpp"
#include "compqsim/execution_session.hpp"
#include "compqsim/options.hpp"
#include "compqsim/qasm.hpp"
#include "compqsim/result.hpp"
#include "compqsim/simulator.hpp"
#include "compqsim/version.hpp"
#include "compression/compression_env.hpp"
#include "core/cli_values.hpp"
#include "core/errors.hpp"
#include "memory/memory_manager.hpp"
#include "planner/planner.hpp"
#include "support/sha256.hpp"

// 静态归档链接契约:compqsim_hip.a 先于 compqsim.a 被扫描,本 TU 若不
// 引用任何 compqsim_hip 符号,工厂实现所在成员不会被提取。
namespace {
volatile bool kForceLinkNever = false;
void force_backend_link() {
  if (kForceLinkNever) {
    compqsim::Options options;
    compqsim::ExecutionPlan plan;
    static_cast<void>(compqsim::create_execution_context(
        options, plan, {}, compqsim::compression::RuntimeSwitches{}));
  }
}
}  // namespace

namespace compqsim_bench {
namespace {

#include "circuit_bench_json.inc"
#include "circuit_bench_args.inc"
#include "circuit_bench_verify.inc"
#include "circuit_bench_record.inc"

}  // namespace
}  // namespace compqsim_bench

