---
name: hyqual
description: 海光HyQual性能测试工具，用于DCU硬件性能评估。支撑设备验收场景，支持显存带宽、PCIe带宽、GEMM峰值、温度与DCUburn压测。
metadata:
  keywords:
  - hyqual
  - 海光
  - HyQual
  - 性能测试
  - 带宽测试
  - GEMM
  - 压测
  - 运维
  - 部署
---

# HyQual用户手册

HyQual是海光DCU综合性能测试工具，支持多种性能测试场景。

## 设备与环境验证

先确认实际 DCU 型号、设备映射、驱动、DTK、HyQual 版本、PCIe 链路和 NUMA、温度/功耗状态。
加载实际环境：`source "${DTK_ENV_SH:-/opt/dtk/env.sh}"`；若安装使用 set_env.sh，请设置该路径。
工具包/二进制需单独取得。下面是上游手册命令示例，版本号表示原资料范围，不表示当前最新版。
执行前用实际 `hyqual --help` 核对参数；`peakperf`/`gemm_peak` 等名称随版本变化。
测试条件与验收阈值取对应设备/版本厂商规格；示意结果不能作为硬件规格。

## 版本历史（上游资料范围）

| 版本 | 更新说明 |
|------|----------|
| V2.2.7 | 优化runtime，新增特殊硬件支持 |
| V2.2.6 | 合并gemmperf和peakperf为gemm_peak |
| V2.0.0 | 新增DCUburn测试，兼容DTK23.04 |
| V1.0.0 | 初始版本 |

---

## 快速开始

### 安装

```bash
# 解压安装包
tar -xf HyQual-2.2.7.tar.gz
cd HyQual-2.2.7

# 编译
make

# 运行测试
./hyqual --help
```

### 基本命令

```bash
# 查看帮助
hyqual --help

# 运行全部测试
hyqual --all

# 运行指定测试
hyqual --test <test_name>
```

---

## 测试项目

### 1. 显存带宽测试

```bash
# 显存带宽测试
hyqual --test mem_bw

# 指定设备
hyqual --test mem_bw --device 0
```

### 2. PCIe带宽测试

```bash
# PCIe带宽测试
hyqual --test pcie_bw
```

### 3. GEMM性能测试

```bash
# 通用GEMM测试（测试名以当前 --help 为准，历史版本名称有变化）
hyqual --test gemm

# 指定精度(fp16/fp32/int8/int4)
hyqual --test gemm --precision fp16
hyqual --test gemm --precision int8
```

### 4. Peak性能测试

```bash
# 峰值性能测试
hyqual --test gemm_peak  # V2.2.6+ 手册名称，以当前 --help 为准

# 指定精度
hyqual --test gemm_peak --precision fp16  # V2.2.6+ 手册名称，以当前 --help 为准
```

### 5. Thermal测试

```bash
# 温度测试
hyqual --test thermal

# 设置压测时间(秒)
hyqual --test thermal --duration 300
```

### 6. DCUburn测试

```bash
# DCU压测
hyqual --test dcuburn

# 指定压力等级
hyqual --test dcuburn --level high
```

---

## 参数说明

| 参数 | 说明 |
|------|------|
| `--test` | 测试项目 |
| `--device` | 设备ID |
| `--precision` | 测试精度(fp16/fp32/int8/int4) |
| `--duration` | 测试时长(秒) |
| `--level` | 压力等级(low/medium/high) |
| `--iterations` | 迭代次数 |

---

## 输出结果示例

```
========== HyQual V2.2.7 ==========
设备: DCU
设备数量: 8

[显存带宽测试]
读取: XXX.XX GB/s
写入: XXX.XX GB/s
拷贝: XXX.XX GB/s
# 示意占位，非规格：同代平台上用套件校准脚本低迭代实测的量级约 1.2~1.3 TB/s
# （FP32、256MiB buffer、非验收口径），填写实际结果时以当前工具输出为准

[GEMM测试 - FP16]
TFLOPS: 125.67

[Thermal测试]
最高温度: 75°C
平均温度: 68°C

===================================
```

---

## 故障排查

### 常见问题

**问题：测试失败**
```bash
# 检查DTK
hipcc --version

# 检查设备
hy-smi  # 选项以当前工具 --help 为准

# 详细输出
hyqual --test <test> -v
```

---

## 官方参考

- 官网: https://developer.hpccube.com
- 文档: https://developer.sourcefind.cn
## BW1000-specific qualification

BW1000 专用包的显存读写、PCIe 上下行、数据大小与迭代次数等独有参数保存在
[BW1000 专项测试](references/bw1000-qualification.md)。只对 BW1000 及匹配的工具包使用；
通用 GEMM/thermal/DCUburn 流程仍在本页，不重复复制。
