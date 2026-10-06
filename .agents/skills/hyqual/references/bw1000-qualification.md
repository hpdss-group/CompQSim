

# HyQual-BW1000用户手册

HyQual-BW1000是海光为BW1000型号DCU专门开发的性能带宽测试工具。

## 硬件、软件与验收条件

仅适用于厂商明确标为 BW1000 的设备以及与驱动/DTK 匹配的 HyQual-BW1000 包。
`hyqual-bw1000` 在下文是外部可执行文件名，不是另一项 Skill 或 sibling 目录。
其他型号使用通用 HyQual，不能只因命令能启动就认定适用。
先记录设备型号、可见卡映射、驱动/DTK/工具版本、PCIe 实际速率/宽度、NUMA 和温度/功耗状态。
非交互会话先加载实际 DTK 环境；设备和网络权限由当前部署提供。
工具包及二进制不随此 Skill 提供。以下参数由上游手册保存，当前没有工具包核验其默认值/CLI，执行前先比对 `--help`。

## 快速开始

### 安装

```bash
# 解压安装包
tar -xf HyQual-BW1000-*.tar.gz
cd /path/to/extracted-HyQual-BW1000

# 编译
make

# 安装
# 使用构建产物，安装步骤按取得的工具包说明执行
```

### 基本用法

```bash
# 查看帮助
hyqual-bw1000 --help

# 显存带宽测试
hyqual-bw1000 --memory

# PCIe带宽测试
hyqual-bw1000 --pcie
```

---

## 测试项目

### 1. 显存带宽测试

```bash
# 基础显存带宽测试
hyqual-bw1000 --memory --device 0

# 读写带宽测试
hyqual-bw1000 --memory --rw --device 0

# 指定测试次数
hyqual-bw1000 --memory --iterations 100
```

### 2. PCIe带宽测试

```bash
# PCIe带宽测试
hyqual-bw1000 --pcie --device 0

# 上行带宽
hyqual-bw1000 --pcie --direction upload

# 下行带宽
hyqual-bw1000 --pcie --direction download
```

---

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--device` | 指定设备ID | 0 |
| `--memory` | 显存带宽测试 | - |
| `--pcie` | PCIe带宽测试 | - |
| `--iterations` | 测试迭代次数 | 10 |
| `--size` | 测试数据大小(MB) | 256 |
| `--rw` | 读写测试 | 只读 |
| `--direction` | PCIe 方向（示例输出中的上行/下行） | 以实际 `--help` 为准 |
| 拷贝带宽 | 示例输出含拷贝口径；对应 CLI 选项以实际 `--help` 为准 | - |

---

## 判定与方向解释

同型号、同 PCIe 速率/宽度、同大小/次数、相同 NUMA/功耗/时钟条件重复测试，保留原始日志和波动。
`upload/download` 的主机/设备方向按当前工具帮助明确标注，不能仅凭“上行/下行”推断 H2D/D2H。
`--rw` 的读写总流量口径及 MB/GB 单位也须依工具说明确认。
显存读/写/copy 和 PCIe 双向分别对比厂商对应 SKU 的验收规范或已确认的同配置健康设备基线。
上游未给最低合格阈值，不能把下文示例数字当作阈值，也不能虚构固定百分比。
低于要求时先复核 PCIe 降速、NUMA、device 可见性、时钟/温度/竞争负载，再判定硬件问题。

## 输出结果（示意数字，不是 BW1000 规格或验收阈值）

```
========== HyQual-BW1000 ==========
设备: DCU BW1000
设备ID: 0

[显存带宽测试]
读取带宽: XXX.XX GB/s
写入带宽: XXX.XX GB/s
拷贝带宽: XXX.XX GB/s
# 示意占位：BW1000 量级远高于上一代示例值（空闲卡 FP32 校准实测约 1.2~1.3 TB/s，
# 非本工具口径、非规格），以实际 HyQual-BW1000 输出为准

[PCIe带宽测试]
上行带宽: XX.X GB/s
下行带宽: XX.X GB/s
# 示意占位：新一代平台 PCIe Gen4 x16 实测量级约 22~25 GB/s，Gen3 约 12~13 GB/s
===================================
```

---


通用故障排查见 [HyQual](../SKILL.md)，无需重复通用流程。
