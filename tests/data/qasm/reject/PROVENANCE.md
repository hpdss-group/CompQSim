# 拒绝路径契约夹具来源记录

- if_3q.qasm: 手写（2026-10-14），sha256 见下。动态电路拒绝语义与规模
  无关，故用 3 qubit 小电路承载，替代原 bmqsim/cc_n24.qasm（24q）的
  拒绝角色；MQT 语料族均为幺正电路，无法生成动态电路，本文件不属于
  语料生成链。单元级拒绝语义（含行列定位）另由 tests/unit/qasm_tests.cpp
  的 "if is unsupported" 用例内联覆盖；CLI 拒绝路径（退出码 + 定位行）
  由 tests/cli/cli_tests.sh 消费本文件（原 unsupported_if.qasm 副本已删）。

- if_3q.qasm: sha256=ea60f35d2a7efb938f192debcfebe3b33b3a3dd845af48c287a0476ead12b509
