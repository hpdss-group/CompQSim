# Git 署名更正（2026-10-28）

本次生成的 hipPFPL 13 个提交及 CompQSim 3 个提交，将作者和提交者统一为 `moranzhiyuan <269915272+moranzhiyuan@users.noreply.github.com>`。这是账号对应的 GitHub 隐私邮箱。容器内 Git 默认姓名、邮箱同步设置为该身份。

逐个比较更正前后的 commit tree、提交说明和日期，全部一致；父提交引用随新哈希更新。原上游作者保留。hipPFPL 两工作区的 tracked/untracked 文件及 index 已逐项核对，未提交资料保持原样。

CompQSim 随后的配套提交只更新 hipPFPL 固定版本、源码版本注释及本说明。测试日志和历史报告保留原提交号；更正署名不构成重新执行数值测试。

| 仓库 | 原提交 | 更正后提交 |
|---|---|---|
| hipPFPL | `91ae344` | `4db3032` |
| hipPFPL | `3b0d733` | `7036eba` |
| hipPFPL | `cd841ac` | `49590b2` |
| hipPFPL | `877605f` | `c0cc886` |
| hipPFPL | `82e031b` | `5bc0900` |
| hipPFPL | `3eef312` | `d8cf92d` |
| hipPFPL | `db6bf5e` | `4590d55` |
| hipPFPL | `91b2160` | `c82a9ad` |
| hipPFPL | `1d4ad84` | `833795c` |
| hipPFPL | `6c37f58` | `a9ddf5d` |
| hipPFPL | `f9635be` | `bc512df` |
| hipPFPL | `ddeacc8` | `2a04ddb` |
| hipPFPL | `207fc1b` | `b8e1945` |
| CompQSim | `6855905` | `28d2462` |
| CompQSim | `d945be2` | `b340238` |
| CompQSim | `4b85edf` | `1fbee37` |

完整哈希见[机器可读映射](authorship-rewrite-20261028.json)。改写前的 Git bundle、未提交文件备份和逐文件校验位于本地忽略目录 `build/authorship-rewrite-20261028T063502Z/`。

已使用精确旧提交号的 `--force-with-lease` 更正已发布的 hipPFPL `feat/pfpl-hip-equivalent`，并核对远端为 `a9ddf5d92fd97c24502bc6aa5cd42e177db1af73`；远端 `main`、`develop` 仍为原上游基线。CompQSim 的工作只保留在本地 `dev_ztx`，hipPFPL DCU 分支保持本地状态。

同步依赖固定值后，Release、Debug、profiling 配置、Release `compqsim_hip` 库构建及 `scripts/check_deps.sh` 均通过。此次更正未运行 GPU 数值测试；已有日志保留原始证据。配置和构建日志位于上述本地备份目录。
