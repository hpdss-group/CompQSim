# ADR 0006:hipSZ 适配契约(第二阶段 D3)

- 日期:2026-10-09
- 状态:Accepted
- 前置:ADR 0005(布局/计划/装配),vendored hipSZ(本地
  `third-party/hipSZ`,vendor 补丁 `edaa03f`,gfx936)

## 背景

压缩态主体需要首个真实压缩器。选定 vendored hipSZ 的 plain f64 模式;
契约测试先于生产适配(`tests/hip/hipsz_contract_tests.cpp`,探针
`tests/hip/support/hipsz_probe.hpp`,逻辑与适配器同源)。

## 决策

### 1. 只用专用 f64 接口

`hipSZ_compress_plain_f64 / hipSZ_decompress_plain_f64(..., double eb, ...)`;
通用接口的 `errorBound` 为 float(截断),弃用。

### 2. 支持域与失败三分类

支持域针对**本 vendored 版本 + plain f64**定义,不宣称全局充分必要的
ε 下限:

- eb > 0 且有限;
- 量化安全:设备端 max-|x| 归约实测每块 maxAbs(归约**同时检测非有限
  值**——fmax 忽略 NaN,须独立标志位);量化值 `maxAbs/(2eb)+1` 与
  差分/绝对值保守界 `2·maxQuant+1` 带 4 倍余量 < INT_MAX;
- nbEle、载荷上界、内部 unsigned 偏移 < 2³²。

失败分类:(a) 有限但超支持域 ⇒ **该块回退 Raw**;(b) 振幅含
NaN/Inf ⇒ **模拟失败**(非回退);(c) 设备分配/运行错误 ⇒ 明确报错,
不假设可继续、不静默回退。溢出实证(eb=1e-12)仅开发期探针,不入正式
套件;正式断言是"不安全配置在进入 hipSZ 前被拒绝/回退"。

### 3. 容量上界(plain f64,调用前保证)

`ceil(nbEle/32)×129B + ceil(nbEle/32768)×1024B`(每 32 元素最坏
4B 符号位 + 4×31B 位平面 + 1B 元数据;元数据区 1024B 对齐)。实例
测试只验证不能证明该界;**hipSZ 版本升级必须重验证**(约束)。
小块(nbEle=4/8 实测 1024–1108B ≥ raw)证明 Raw 回退是必要路径;
回退判定 `cmpSize ≥ raw 字节`。

### 4. 库行为事实(如实计入统计,不宣称异步)

- compress 内部同步,长度获取发生 **1 或 2 次**阻塞 D2H(第二次有
  条件);无异步长度、无免分配路径(每次调用内部 3×hipMalloc/Memset/
  Free);
- **decompress 不清零输出,rate-0 块不解码写入——必须先 memset 0**;
- 载荷非自描述:解码需 nbEle/eb/mode,由 BlockMeta 提供。

### 5. 统一执行流程与混合编码

Host 编码载荷 → H2D → 设备解码到 WorkingSet → 门执行 → 设备编码 →
长度 → D2H → 校验 → 提交;Raw 为恒等实现,接口统一。编码 IO 设备
缓冲整组共用 ⇒ **逐块"上传→解码"**(后块上传覆盖前块载荷)。
逐块按各自 BlockMeta 解码(全局 Options 变更不影响已存块)。

### 6. 块元数据与容量校验

公共描述(codec/format_version/amplitude_count/payload_len)与 Codec
私有参数(`HipSZParams{mode, error_bound, component_layout}`)分开;
无未实现的变换枚举值(未来格式走新 codec 值/新 format_version)。
Runtime 容量校验上界 = max(请求 codec 上界, raw 块字节)(回退载荷
是 raw 字节,可超过 hipSZ 上界)。

### 7. 流式初始化与误差计数

初始化逐块"纯数据 → 统一 Codec 编码 → 入库",任何时刻 Host 不持有
全稠密态(以暂存缓冲容量与峰值统计验证,不以压缩率反推)。误差预算:
`‖ψ−ψ_ref‖₂ ≤ Σ_{r∈R} ε_r·√(2N) + bound_fp`,R = 影响该状态的完整
编码轮次(含初始化;逐轮取实际最大 eb,不同 eb 累加);bound_fp 由
Raw 路径实测标定(注明适用规模与门深,是测试预算非理论界)。不做
Stage 间重归一化。严格绝对界 = eb + 单 ulp 量级浮点余量(解码重构
q·(2eb) 的乘法舍入)。

### 8. 构建

`COMPQSIM_WITH_HIPSZ` 默认 OFF,由显式 preset(`dtk-hip-release-hipsz`)
开启,`-DHIPSZ_ROOT` 可覆盖路径;不做目录探测自动默认。run_checks hip
三轮(OFF×2 + ON×1)证明可选依赖隔离。`check_deps.sh` 守卫 hipSZ 头
仅限 `src/backend/hip/` 与 `tests/hip/`。
