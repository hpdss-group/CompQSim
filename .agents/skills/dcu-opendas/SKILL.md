---
name: dcu-opendas
description: 查询海光 OpenDAS 开源库（developer.sourcefind.cn/codes/OpenDAS）+ 各库 README 标注的 DTK 版本（待核验）。OpenDAS = 海光 DCU AI 软件栈扩展套件（算子/通信/训练/推理/量化/评测/视觉/语音/科学/GNN/向量/Agent）。触发：问"OpenDAS 有哪些库"、"OpenDAS 开源了什么"、"OpenDAS 多少个库"、"DCU 上 X 库适配了吗"、"X 支持哪个 DTK 版本"、"flashmla/DeepEP/vllm-omni 在 OpenDAS 吗"、"查 OpenDAS"。
---

# OpenDAS 开源库查询

海光 **OpenDAS**（GitLab group `OpenDAS`，public）= 海光 DCU AI 软件栈扩展套件，
开源仓库数量以实际 snapshot/API 为准，覆盖 kernel→训练→推理→通信→编译→量化→评测→视觉→语音→科学→GNN→向量→Agent 全栈。
本技能：查某库是否在 OpenDAS、给**README 标注的 DTK 版本线索** + 网页/clone 链接；或列全部库。

数据：`data/opendas_snapshot.json`（库列表 + 各库 README 解析出的 DTK 版本）+ live OpenDAS API。

## 用法

```bash
python3 <skill-root>/scripts/opendas.py            # 列全部库（按更新日期）
python3 <skill-root>/scripts/opendas.py "vllm"     # 关键词模糊匹配
python3 <skill-root>/scripts/opendas.py "flash mla" # 多关键词分词
python3 <skill-root>/scripts/opendas.py --live     # 强制联网刷新（列表 + DTK）
python3 <skill-root>/scripts/opendas.py "vllm" --offline  # 只用本地
```

- 默认智能：本地 snapshot 新鲜（≤30 天）秒回；陈旧/缺失自动联网刷新。
- 输出每库：库名 / 简介 / **README 标注 DTK 版本（待核验）** / 更新日期 / 网页 / `git clone` 链接。直接转述。
- 命中 0 → 提示换关键词或 `--live`，给浏览链接 https://developer.sourcefind.cn/codes/OpenDAS

依赖 Python 3.8+（标准库）；TLS 传输回退另需系统 openssl CLI。

## 网络（重要）

某些网络中可能遇到 TLS EOF/reset。`scripts/sf_fetch.py` 先试 urllib，失败回退
`openssl s_client`；此前环境曾成功取得 HTTP 200，不保证其他网络可用，也不由此确定中间盒或指纹拦截是原因。无需三方包。
网络权限按当前工具授权机制处理，不依赖 Claude 专用参数或个人记忆。TLS 回退同样验证证书与主机名。

## DTK 版本说明

- DTK 版本从各库 README 文本里正则抽取（`DTK 26.04` / 镜像 tag `dtk26.04` 等），可能多个。
- README 未标注 DTK 的库显示"（README 未标注）"——不代表不支持，需登库核实。
- 卡型/精度等更细规格本技能不抓（需要查询具体模型仓资料，本套不含模型查询 Skill）。

## 使用边界

`<skill-root>` 指本仓库 `.agents/skills/dcu-opendas` 的绝对路径，或在该目录用 `python3 scripts/opendas.py`。
数据资源：[库列表](data/opendas_snapshot.json)、[snapshot 元数据](data/snapshot_meta.json)。
ModelZoo/官方手册可从对应官网人工查询，本套不依赖未提供的 dcu-modelzoo 或个人记忆文件。
README 正则抓到的 DTK 版本只是文本线索，可能是最低版本、镜像示例或历史要求；不代表经过兼容性验证。
