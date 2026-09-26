# brain_miner：WorldQuant BRAIN 因子挖掘引擎

一个独立、可断点续跑的挖掘循环。它直接对接 BRAIN API，用类型化的 FASTEXPR 校验保证表达式合法，用分阶段的系统化搜索代替随机拼公式，并把提交检查（自相关、生产相关）纳入自动流程。

它不依赖 `generation_two` 里的旧生成器、GUI 或旧数据库，也不会修改它们。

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

长时间运行建议放在 tmux 里：

```bash
tmux new -s miner 'python generation_two/scripts/brain_miner.py run --hours 12'
```

## 可选：接入 LLM

`llm.py` 提供三个角色：字段语义标注、提出假设模板、给近失 alpha 提修改方案。LLM 的所有输出都要先通过类型校验才会入队。配置任意 OpenAI 兼容接口即可启用：

```bash
export WQ_LLM_BASE_URL=https://api.x.ai/v1      # 或 https://api.deepseek.com/v1 等
export WQ_LLM_API_KEY=...
export WQ_LLM_MODEL=grok-4
```

没有配置时，引擎只跑系统化搜索，不受影响。

## 目录

| 文件 | 作用 |
|---|---|
| `brain_api.py` | BRAIN 客户端：认证、重试、轮询、批量模拟、提交检查 |
| `catalog.py` | 数据集/字段缓存与排序 |
| `fastexpr.py` / `typesys.py` | FASTEXPR 解析、规范化、类型校验 |
| `templates.py` | 各阶段模板 |
| `pipeline.py` | 根据结果决定下一步（取反、展开、分组、精修、组合） |
| `store.py` / `scheduler.py` / `report.py` | 实验库、Thompson 调度、报表 |
| `runner.py` / `cli.py` | 持续运行循环和命令行 |
| `llm.py` | 可选的 LLM 研究助手 |

运行数据都在 `generation_two/brain_miner/data/`，已被 git 忽略。
