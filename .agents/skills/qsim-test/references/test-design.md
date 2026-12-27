# 测试设计与可维护性

用于写单元测试、补 bug 回归或审查测试质量。分层/注册见 coverage-and-execution；量子指标见 quantum-correctness。本规范不要求重构生产架构来迁就测试。

## 一个用例的最低信息

写清“给定输入/状态→执行行为→观察结果”，名称体现行为与条件，例如 `builder preserves cnot control-target order`。紧邻断言说明不直观的数学期望或历史缺陷；避免以 `test_001` 和大段实现过程代替意图。

审查输入是否真的区分正确/错误实现：交换 control/target、遗漏最后一个振幅、重复门、未写回、把 Y 的虚部符号改反。只在真实相关故障上选择一项或几项，不每次建立全工程 mutation 工具。

| 设计维度 | 选择原则 |
| --- | --- |
| 正常路径 | 最小合法输入和一个代表性一般输入，明确期望 |
| 边界 | 成对覆盖最后合法/首个非法值；触及块或线程边界的相邻规模 |
| 错误路径 | 一个真实非法条件一次触发，检查异常类型/错误码；诊断文本仅断言契约要求的片段 |
| 状态变化 | 初态→操作→新状态→再次操作；验证复用、读取和写回语义 |
| 失败后的状态 | 只有契约保证原子性/可恢复性时才要求失败不污染状态；未定义时先明确契约 |
| 跨路径 | 同一合法输入，独立 reference 与优化/设备/分段路径；分别报告数值与路径触发 |

不追求每个函数都有测试；有行为分支、数值语义、边界和状态转换的函数更值得覆盖。公开 builder 输出虽是数据，也应检查业务门顺序/参数契约；“把字段赋值再读回”本身通常没有工程价值。

## 单元测试如何保持独立

- 测组件实际逻辑，优先公开或现有内部接口；不要用 `#define private public` 或扩大公共 API 只为断言内部布局。
- 可以隔离文件系统、时钟或传输等外部边界；不 mock 掉当前正在验证的门数学、codec 或 planner。调用次数只有本身是协议契约时才是有意义的证据，通常还需状态/结果断言。
- 使用 Arrange/Act/Assert 的清楚结构，输入、reference 和 candidate 独立存储；尤其检查 in-place/alias 是否让实际输出同时覆盖期望。
- 测只读输入、未参与块或输出 buffer 生命周期时，断言来自实际契约。不要把某一分配顺序、kernel launch 数或私有容器排列无意固定成 API。
- 错误参数组合尽量一次只错一个条件，避免另一个提前报错掩盖待测分支；非法 id 的测试不等于真实设备可用性测试。

## Catch2 写法与夹具

复用轻量 helper：构造小电路、独立参考、误差诊断；避免一个带大量 flag 的万能 harness。

- 索引前 `REQUIRE` 容器尺寸、有效指针和成功状态；后续可用 `CHECK` 收集独立差异。前置 `CHECK` 失败仍会继续执行，可能把断言失败变成越界崩溃。
- 用 `CAPTURE`/`INFO` 记录输入参数、gate/segment、误差阈值和首个索引。先检查实部/虚部 finite，再比较误差。
- fixture 的构造/析构或 RAII 管理资源；每次测试与 SECTION 路径从干净的可变状态开始。昂贵只读数据可以共享，不能共享脏工作集、随机引擎进度或 device flags。
- Catch2 的 SECTION 是分支执行路径，不是连续流程步骤；不能让第二个 SECTION 依赖第一个已经执行。多 GENERATE 会形成笛卡尔积，用少量场景元组表达合法且有价值的组合。
- 恢复修改过的环境、当前目录、静态配置和临时文件；使用任务专属路径。先确保单独运行和正常套件均正确，怀疑污染时才增加倒序/重复运行。
- CPU worker 线程/设备 callback 中先收集结果，再在测试线程断言，避免依赖 Catch2 断言的线程安全；通信失败仍必须在 launcher/rank 层传播。

## 可运行的当前 API 示例

这是测试写法示范；已有类似覆盖时扩展现有测试，不直接重复加入仓库。完整门集、barrier 和 measure 见 [CircuitBuilder](../../../../include/compqsim/circuit_builder.hpp)。

```cpp
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <compqsim/circuit_builder.hpp>
#include <cstdint>
#include <stdexcept>
#include <tuple>

TEST_CASE("builder preserves cnot control-target order", "[unit][builder]") {
  const auto pair = GENERATE(
      std::make_tuple(std::uint32_t{0}, std::uint32_t{2}),
      std::make_tuple(std::uint32_t{2}, std::uint32_t{0}));
  const auto control = std::get<0>(pair);
  const auto target = std::get<1>(pair);
  CAPTURE(control, target);
  const auto circuit = compqsim::CircuitBuilder(3).cnot(control, target).build();
  REQUIRE(circuit.ops.size() == 1);
  REQUIRE(circuit.ops[0].qubits.size() == 2);
  CHECK(circuit.ops[0].type == compqsim::GateType::CX);
  CHECK(circuit.ops[0].qubits[0] == control);
  CHECK(circuit.ops[0].qubits[1] == target);
}

TEST_CASE("builder accepts last qubit and rejects first out of range", "[unit][builder]") {
  compqsim::CircuitBuilder builder(3);
  REQUIRE_NOTHROW(builder.h(2));
  CHECK_THROWS_AS(builder.h(3), std::invalid_argument);
}
```

该单元示例验证前端记录顺序和边界，不能证明 CNOT/H 的数学执行正确。接入门计算时另写 component 数值测试；验证 planner/codec 交接时运行集成链路；验证公共 simulate 时写 E2E。

## 性质、差分和故障注入

对于复杂索引或组合空间，少量固定案例加固定 seed 的性质测试可提高覆盖，但数学性质不能单独当 oracle：错误恒等算子也满足 U†U=I、范数不变。

适用性质来自契约：Raw roundtrip、合法门序列排列约束、每门恰好一次、只读查询保持态、概率与振幅一致。与独立 reference 配合；失败保存完整输入，必要时缩减门序列与维度。

失败路径依赖不可稳定触发的环境时，在已有依赖边界注入一次分配/传输/写回失败，验证错误上报、清理和契约内恢复。不要靠耗尽整机内存测试 OOM，也不强行给生产代码加入一套复杂注入框架。真实设备异步故障仍需设备验证。

## 回归有效性与维护

bug 修复记录：原症状、最小输入、应失败的断言、修复后结果。已知旧实现可运行时，先红后绿是最直接证据；否则可在隔离副本中用一个有针对性的错误变体确认断言敏感性，并说明它只是替代验证。禁止直接破坏共享工作区。

只测新用例不足以覆盖回退；补相邻既有契约和真实交接。重构保留输出行为，不通过同步改 oracle 掩盖行为改变；性能修改同样保留误差/精度预算。

隔离 flaky 前定位 seed、状态污染、统计检验、异步同步或资源竞争。重复运行用于复现而非投票决定通过；保留首次失败和全部尝试。必要暂时 skip 要有可追踪原因、范围和恢复条件，所需路径仍是验证缺口。

Golden 与 helper 有变更也要重跑它们的消费者；reference 适配器先用解析解验证。覆盖率和用例数量是定位线索，不能证明用例能捕获目标错误。
