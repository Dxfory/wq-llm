# brain_miner：WorldQuant BRAIN 因子挖掘引擎

一个独立、可断点续跑的挖掘系统。它直接对接 BRAIN API，用类型化的 FASTEXPR 校验保证表达式合法，用分阶段的系统化搜索代替随机拼公式，把提交检查（自相关、生产相关）纳入自动流程，并由一组 Grok 代理持续提出假设、审查、进化和拯救因子。

它不依赖 `generation_two` 里的旧生成器、GUI 或旧数据库，也不会修改它们。

## 快速开始（任何一台机器）

1. 安装 Python 3.10 或更高版本，拉取代码，在仓库根目录安装依赖：

```bash
python -m pip install -r generation_two/brain_miner/requirements.txt
```

2. 配置 BRAIN 凭证（二选一，都不进仓库）：
   - 环境变量 `WQ_BRAIN_EMAIL`、`WQ_BRAIN_PASSWORD`；
   - 或者写文件 `~/.config/wq_brain/credential.json`，内容为 `["邮箱", "密码"]`（Windows 下是 `%USERPROFILE%\.config\wq_brain\credential.json`）。

3. 安装 Grok 命令行并登录。调用走你的 SuperGrok / SuperGrok Heavy 订阅额度：

```bash
curl -fsSL https://x.ai/cli/install.sh | bash      # macOS / Linux；Windows 在 Git Bash 或 WSL 里执行
grok login --device-auth                           # 按提示在浏览器打开链接、输入验证码
sudo apt install -y bubblewrap                     # 仅 Linux，可选：让 grok 在 strict 沙箱里运行
```

4. 自检，然后启动：

```bash
python generation_two/scripts/brain_miner.py doctor
python generation_two/scripts/brain_miner.py start
```

`start` 会先跑一遍自检，然后启动全部通道：默认 USA TOP3000 每天 2400 次模拟、USA TOP1000 每天 600 次。它会自动挑数据集、挖掘、调用 Grok 代理、跑提交检查，崩溃自动重建，每日额度用完暂停到次日，一直运行到你按 Ctrl-C。按一次会收尾后退出，按两次立即退出，下次启动会接着跑。建议放在 tmux、screen 或一个不关闭的终端窗口里。

5. 查看结果：

```bash
python generation_two/scripts/brain_miner.py report --all    # 每个通道的通过率、候选榜、可提交列表
```

`Submit one` 每个信号族只推荐一条。排序看子宇宙余量、生产相关余量、换手，以及最弱年份（有分年数据时）。只改 decay、截断或组合权重的待跑副本会被跳过，不再占用模拟额度。

日志在 `generation_two/brain_miner/data/logs/miner.log`；LLM 调用记录在 `data/llm/calls/`；研究纪要在 `data/llm/memo_<通道>.md`。日志出现 `SUBMITTABLE` 表示有可提交的 alpha，确认后运行 `submit <alpha_id> --confirm`。引擎不会自动提交。

想调整通道、预算或并发，把 `generation_two/brain_miner/miner.example.json` 复制成同目录下的 `miner.local.json` 再修改（这个文件不进仓库）。Grok 相关参数用环境变量调整：`WQ_GROK_EFFORT`（默认 `xhigh`）、`WQ_GROK_MAX_PARALLEL`（默认 6 个代理并行）、`WQ_GROK_MODEL`（默认用 CLI 的默认模型）、`WQ_GROK_SANDBOX`（默认 `strict`，没有沙箱支持时自动降级）。

## LLM 在系统里做什么

| 代理 | 何时触发 | 做什么 |
|---|---|---|
| 字段标注 | 每个数据集第一次被研究时 | 读字段描述，判断经济含义、单位、更新频率、是否是有效信号，排除日期和代码类字段 |
| 研究员 | 新数据集入队、待跑的 LLM 候选少于 150 个时（每 10 分钟最多一个数据集） | 结合字段标注、研究纪要、已知拥挤主题和你已提交的 alpha，提出假设模板 |
| 评审 | 每批假设 | 按新颖性、经济逻辑、换手和覆盖风险打分，只放行 5 分以上的；分数决定模拟优先级 |
| 进化 | 每完成 150 次模拟 | 把有效结构迁移到其他数据集的相似字段，为高相关的强信号设计去相关组合，并做变异 |
| 拯救 | 出现只差一步的 alpha，或提交检查因相关性失败 | 结合逐年表现、失败检查的数值、相关的已提交 alpha 和它的 Sharpe、已经试过的改法，给出定向修改 |
| 研究纪要 | 每完成 300 次模拟 | 总结什么有效、什么拥挤、下一步试什么，作为所有代理的共享记忆 |

所有代理的输出都要先通过类型校验和去重才会入队，然后由同一套调度、预算和剪枝机制处理。它们产出的候选在报表里以 `llm:`、`llm_evolve`、`llm_rescue` 开头，可以和系统模板对比效果。

## 工作方式

```text
数据目录（全量字段，按价值/覆盖率/拥挤度给数据集排序）
  → 第 1 阶段：每个字段 4 个探针（rank / ts_rank / ts_zscore / ts_delta）
  → 有信号的字段展开到 10 个时序算子 × 4 个窗口
  → 第 2 阶段：强信号套上 group_rank / group_zscore / group_neutralize
      （sector、industry、subindustry、行业内市值十分位）
  → 第 3 阶段：针对具体失败的检查精修（decay、ts_decay_linear、trade_when、中性化、截断）
  → 第 4 阶段：跨数据集组合 rank(A) + w * rank(B)
  → IS 检查全部通过 → 自动跑提交检查（自相关、生产相关）→ 标记为可提交
```

- 所有基础信号都先做 `winsorize(ts_backfill(x, 120), std=4)` 预处理；VECTOR 字段先用 `vec_avg`/`vec_sum` 降维。
- 负 Sharpe 在 USA 等区域会自动取反（这些区域 `-x` 的 PnL 正好是 `x` 的镜像）。CHN 的模拟 PnL 含交易成本，取反不对称，所以不自动取反。
- 调度器按"数据集 × 阶段 × 模板族"做 Thompson 采样：能产出近失/通过结果的方向会获得更多模拟预算；精修和取反属于紧急任务，优先执行。
- 每次模拟最多打包 10 个表达式（批量模拟），并发数遇到平台上限会自动退避。
- 状态全部存在 SQLite（`data/miner.db`），进程重启后会继续轮询进行中的模拟，不会重复提交。

## 使用

凭证不进仓库。二选一：

```bash
export WQ_BRAIN_EMAIL=...
export WQ_BRAIN_PASSWORD=...
# 或者写一个仓库外的文件，内容为 ["email", "password"]，默认路径 ~/.config/wq_brain/credential.json
```

常用命令（在仓库根目录执行）：

```bash
python generation_two/scripts/brain_miner.py login                  # 验证登录，查看权限
python generation_two/scripts/brain_miner.py catalog --top 30       # 数据集排名
python generation_two/scripts/brain_miner.py fields option_horizon_decomp
python generation_two/scripts/brain_miner.py seed option_horizon_decomp --max-fields 60
python generation_two/scripts/brain_miner.py run --hours 8 --concurrency 6     # 持续挖掘，缺任务时自动挑下一个数据集
python generation_two/scripts/brain_miner.py report                 # 进度、通过率、可提交列表
python generation_two/scripts/brain_miner.py check <alpha_id>       # 单独跑提交检查
python generation_two/scripts/brain_miner.py submit <alpha_id> --confirm   # 手动提交（不会自动提交）
```

区域和默认设置可以改，例如 `--region EUR --universe TOP2500`，或 `--decay 4 --neutralization INDUSTRY`。

## 长期运行

日常用上面的 `start`。它自己重启崩溃的通道，并在每日额度用完后暂停到次日。下面的守护脚本是单通道的替代方式，进程崩溃或一轮跑完后会自动重启，按一次 Ctrl-C 才停止：

```bash
tmux new -s miner 'HOURS=24 CONCURRENCY=5 RUN_ARGS="--daily-budget 2400" generation_two/scripts/run_brain_miner_forever.sh'
```

- **停止**：按一次 Ctrl-C 会停止发新任务，最多等 2 分钟让进行中的结果入库后退出；再按一次立即退出。没收尾的模拟会记住地址，下次启动自动续上，不会重复提交。
- **多个进程**：可以同时跑，但要用不同的 `--data-dir`。顾问账号的并发上限实测是 8 个模拟（一组批量模拟算 1 个），多个进程会共享这 8 个名额，超了会自动退避。例如再开一个 USA TOP1000 进程：

```bash
tmux new -s miner-top1000 'CONCURRENCY=3 RUN_ARGS="--daily-budget 600" generation_two/scripts/run_brain_miner_forever.sh --universe TOP1000 --data-dir generation_two/brain_miner/data/usa_top1000'
```

- **每日模拟上限**：BRAIN 对每个账号按美东自然日限制模拟次数（实测约 5000 次/天），超过后当天无法再模拟，你手动操作也不行。每个进程默认每天最多启动 3000 次，用 `--daily-budget` 调整（守护脚本里写 `RUN_ARGS="--daily-budget 2400"`）。多个进程的预算加起来要低于上限，并给手动操作留余量。平台提示剩余额度少于 500 时，引擎也会自动暂停到次日。暂停状态存在库里，重启后仍然有效。
- **监控**：`report` 看通过率和候选榜，`status` 看队列，日志在 `data/logs/miner.log`，每 10 分钟也会写一次 `data/report.md`。日志里出现 `SUBMITTABLE` 就表示有可提交的 alpha，确认后用 `submit <alpha_id> --confirm` 提交。

## 调参

阈值可以在 `run`、`seed`、`replay` 上覆盖：`--expand-sharpe`（字段展开，默认 0.7）、`--group-sharpe`（进入分组阶段，默认 0.8）、`--refine-sharpe`（精修，默认 1.25）、`--combo-sharpe`（组合，默认 1.0）。改完阈值后运行 `replay`，会对已完成的结果按新阈值补生成后续候选。它靠哈希去重，重复执行不会产生重复任务。

内置的效率控制：
- 每个字段第二阶段以后最多 60 个后续候选（`max_followups_per_field`），避免在已经卡住的信号上反复打转；
- 每个字段第一次出现有效 Sharpe ≥ 1.25 的分组或精修结果时，会先跑一次提交检查，探测生产相关。超过上限就把字段标为拥挤，跳过它剩下的候选；
- 待跑探针少于 60 个时，每分钟自动补一个新数据集，保证持续探索。

## 离线假设库

`resources/hypotheses/<region>_<delay>_<universe>.json` 里存放 LLM 离线研究产出的字段标注和经济学假设模板。自动选中某个数据集时，库里有它的模板就会一并入队；也可以手动运行：

```bash
python generation_two/scripts/brain_miner.py library             # 整个库
python generation_two/scripts/brain_miner.py library finnews_nlp_scores
```

这些候选的模板族以 `library:` 开头，可以在 `report` 里和系统模板对比近失率。

## 首次实盘结果（2026-09-26，USA D1）

- 约 3 小时跑了 2600 次 TOP3000 模拟和 900 次 TOP1000 模拟，报错率低于 1%。
- 近失率约 5%（Sharpe ≥ 1.2 且 Fitness ≥ 0.8）。
- 17 条 alpha 通过全部 IS 检查（TOP3000 13 条、TOP1000 4 条），全部来自离线假设库中 `quant_factor_lib` 的"破产压力"假设，中性化由引擎自动改为 INDUSTRY。
- 它们的提交检查失败在自相关（约 0.80）：和账户里已提交的 fundamental6 alpha（Sharpe 1.65）是同一个想法。平台的豁免条件是 Sharpe 高出 10%，即 1.82 以上。引擎因此把相关字段标为拥挤，转向其他数据集。
- 纯系统化探针在新闻/NLP 数据上最高只到 Sharpe 1.63，并且卡在 Fitness 和子宇宙检查上。带经济学假设的模板明显更有效。所以假设库已扩到 15 个数据集、568 个候选，并刻意避开账户已提交 alpha 的主题。

## LLM 的两条路径

1. **运行时代理（`start` 的默认路径）**：登录 grok CLI 之后，`start` 会调用订阅额度。字段标注、研究员、评审、进化、拯救、研究纪要按上面的表触发。候选来源是 `llm`、`llm_evolve`、`llm_rescue`。自相关失败的拯救请求里带有相关的已提交 alpha，以及通过豁免所需的 Sharpe（对方 Sharpe 的 1.1 倍）。
2. **离线假设库**：`resources/hypotheses/` 里是事先写好的字段标注和模板，选中数据集时一并入队，来源以 `library:` 开头。可以为新区域按同样格式补充。

没有 grok CLI、健康检查也失败时，`start` 继续系统化搜索，只是不调用代理。`WQ_LLM_BACKEND=openai` 加上 `WQ_LLM_BASE_URL`、`WQ_LLM_API_KEY`、`WQ_LLM_MODEL` 可以改用按 token 计费的兼容接口。

## 实测得到的平台规则

- 模拟结果里低于门槛的 `LOW_*`、`HIGH_*`、`IS_LADDER_SHARPE` 会显示为 WARNING，提交检查接口则报 FAIL，所以引擎把这类 WARNING 视为不通过。
- `CLUSTER_TEST` 在新模拟里是 WARNING，老模拟里是 ERROR，不作为阻断条件。
- 顾问账号 USA D1 的门槛：Sharpe ≥ 1.58、Fitness ≥ 1.0、最近两年 Sharpe ≥ 1.58，另有子宇宙 Sharpe；CHN 的 Sharpe 门槛是 2.07。
- 单位校验（`unitHandling=VERIFY`）会拒绝"带单位的字段和无单位常数比较"，例如 `abs(returns) > 0.02`。要写成 `ts_rank(abs(returns), 60) > 0.9` 这类无单位形式。
- 平台会对完全相同的表达式和设置去重，直接返回已有的 alpha。
- 接近每日上限时，模拟照常完成，但子模拟状态变为 WARNING，并附带"还剩 N 次"的提示。引擎按有 alpha id 即成功处理，并据此暂停。
- 公开文献里有名的异象（分析师分歧、财务困境、低波动、内部人买入、期权订单不平衡、机构持仓集中）单独做都会因生产相关超标失败（实测 0.77–0.92）。引擎会剪掉这类字段，并用均衡权重的跨数据集组合去降低生产相关。

## 单通道运行

`start` 是默认入口。只想跑一个区域或一个宇宙时，用 `run`，它和 `start` 共用同一个 grok CLI：

```bash
python generation_two/scripts/brain_miner.py run --hours 8 --concurrency 6 --daily-budget 2400
```

## 目录

| 文件 | 作用 |
|---|---|
| `brain_api.py` | BRAIN 客户端：认证、重试、轮询、批量模拟、提交检查 |
| `catalog.py` | 数据集/字段缓存与排序 |
| `fastexpr.py` / `typesys.py` | FASTEXPR 解析、规范化、类型校验 |
| `templates.py` | 各阶段模板 |
| `pipeline.py` | 根据结果决定下一步（取反、展开、分组、精修、组合） |
| `store.py` / `scheduler.py` / `report.py` | 实验库、Thompson 调度、报表 |
| `runner.py` / `cli.py` / `service.py` | 单通道循环、命令行、多通道服务（`doctor` / `start`） |
| `llm.py` / `llm_research.py` | 提示词、解析，以及字段标注和单研究员 |
| `llm_backends.py` | grok CLI 后端；没有 CLI 时回退到 OpenAI 兼容接口 |
| `agent_team.py` | 研究员、评审、进化、拯救、研究纪要 |

运行数据都在 `generation_two/brain_miner/data/`，已被 git 忽略。
