# MQT 24q digest 回归档（入库副本）来源记录

- 生成入口: utils/mqt_corpus/generate.sh correctness（本目录为其自动发布产物，勿手改）
- 依赖: mqt.bench==2.3.0, qiskit==2.5.2, SEED=20261008
- 作用: dist 端到端与冻结基线的 24q 规模档；无参考态向量（文本金值
  不可行），数值验证走 tests/data/baseline/ 冻结基线只读复核。
- 完整语料（含 ≤8q 金值档）在 corpus/mqtbench/（本地生成、不入库）。

- ghz_24q.meta: sha256=6667076431c7828f9f3f342d27ac642ad1cb89dfc4a26525cb7e8b3ff1c3c5bb
- ghz_24q.qasm: sha256=f2535d0bbde6e601a3cab89bdf2a8ce164ead14fad9a1d144d38c1c84551719b
- qaoa_24q.meta: sha256=d5e5691409cc61068848bcdbdaa824467b301ce28900a79f54a1d9d8e9aeb7f4
- qaoa_24q.qasm: sha256=3afaeeb7373b91a16ef87aa183684109025b05f17de4a622b312c94a9349962c
- qft_24q.meta: sha256=3562655fb916d102210a62dcef3ba4391adabf794b55d4dd432355d5bf04f9cf
- qft_24q.qasm: sha256=1c85fc63296ad220cde04c1606fdca7fe69b98acafeafaa435e04c8468c5eec4
- qftentangled_24q.meta: sha256=7b9e775e3826a76d1ea7e143a13b0b0c891973fac46cdf42280a82483301bdd8
- qftentangled_24q.qasm: sha256=26e8a04458704e0b5df612d15d680d24282a27e1d031ee78f47227efc76d17ba
- randomcircuit_24q.meta: sha256=0ea623c15b80816bab51bc40e478b56bfb3d98a5ea38b37f4dd1e1fa4bfea020
- randomcircuit_24q.qasm: sha256=fca8e4e67e3db2065670d0896d77391bd9562cbeef885cc4438bea5ec896f0c6
- vqe_su2_24q.meta: sha256=5330f761113937aee464139d428938dc01feb90d18faad7f14e1ad9a13c59e48
- vqe_su2_24q.qasm: sha256=d8ff088748a1d93e58e5e2433b9e9f643c3badbe832736377b23741c4560f358
- wstate_24q.meta: sha256=2ebc5615a612fbe07dbaffca3504f0542aa4d162d72efa70acf204905068fd6c
- wstate_24q.qasm: sha256=3cb49d70df4c1033919d2d54d8fbe9dac4d5ed289fa07a55a9d6949232b0a154
