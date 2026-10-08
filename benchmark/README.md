# benchmark/

预留给性能基准：面向执行阶段的度量脚本（分段/物化/门计算/编码写回的
吞吐与延迟、压缩率、峰值内存、通信字节等），以及 16–28q 性能扫描的
驱动与结果记录。

当前未使用。电路输入不入库，由顶层 `corpus/`（本地生成，见
`utils/generate_mqt_corpus.sh`）或显式路径提供；结构金值回归仍在
`tests/data/qasm/corpus/bmqsim/`。
