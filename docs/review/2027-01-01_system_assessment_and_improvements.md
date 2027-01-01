# Quant UI / AlphaAgent 整体系统评估与改进闭环报告（2027-01-01）

> **评估基线**：`main @ 3f933b7c`（本地领先 `origin/main` 52 commits，未推送；Zero Frozen-Zone Edits）  
> **测试基线**：核心快速回归 18 文件 100% 通过（`CORE_PYTEST_RC=0`），RSI 全量 13 测试文件（含新增 v3/v4 回归）100% 通过

---

## 1. 一句话总评

**因子研究与 RSI 自进化链路已从「原型验证」跨入「高吞吐、低内存、抗作弊、风格纯化」的工程化闭环（吞吐 4.16×–8.0×、盲测 8/8 风格中性正保留、全套 v3/v4 守卫已合入 `main`）；当前系统真正的 P0 隐患不在挖掘端，而在生产模拟盘/推分运营端（`pred_demo.parquet` 已停更至 `2026-12-18` 且防停更清仓守卫 `stale_signal.py` 尚未合入 `main`）。**

---

## 2. 系统八维健康度评分表

| 维度 | 状态 | 实测证据 | 当前主要瓶颈 / 风险 |
|---|---|---|---|
| **1. 数据与面板层** | 良（需注意日更同步） | `panel_v13` 245 列 parquet（2,817.6 MB）+ 选择性列下推（41–64 列仅 2.0 GB / 2.6s）；`data/stock/tech.csv` 已更至 `2026-12-31 23:20` | `panel_v13` 缓存生成于 `2026-12-19`，若重训 2026 年底新模型需刷新面板 |
| **2. RSI 挖掘吞吐与稳定性** | 优 | `2027-01-01` 整夜 `R001–R514`（7h04m）：**2,391 去重因子**（4.16× vs `12-29` 的 575），全夜均速 **375.1/h**、稳态 **500–624/h**（6.4×–8.0×）；`nan_ic=0.29%`、`eval_error=0.29%`、`false_pass=0` | `dsh` 调用依赖 SDP/公司内网（断网自动退避，无需人工值守） |
| **3. 常驻评估器与内存纪律** | 优 | 按需拉起 `resident_probe.py`（stdio JSONL + 空闲超时 + `max_batches=20` 热回收），整夜 26 次回收零残留，结束后 `FREE_GB=18.8 GB` | 无常驻内存占用，白天不影响日常使用 |
| **4. 反作弊与风格纯化守卫** | 优（今日补齐） | 今日合入 `5a304000` + `df875ef8` + `3f933b7c`：快 4 风格截面残差化（`size/liquidity/volatility/turnover`）、低频阶跃列 `TS_STD=0` 拦截、`STYLE_DOMINATED`/`STEP_STD_HACK` 追踪标签、Pareto 多目标前沿注入 | 尚未在带 `-RejectStyleDominated` 的整夜实战中跑第一轮（已就绪可直接启动） |
| **5. 风险归因与盲测纪律** | 优 | 严格遵循 `2020–2024` 选型 + `2025–2026` 一次性盲测（`1cd241f8`），`LABEL_LEAKS=0`；清晰区分原始 IC 与 Barra 中性 IC | 首次整夜挖掘仅筛 `size_corr` 导致 30/32 候选为风格主导（根因已由 v4 残差化修复） |
| **6. ML 组合与生产推分运营** | **告警（P0）** | `data/stock/pred_demo.parquet` 停留在 **`2026-12-18`**（30,309 行，距 `2026-12-31` 已落后 9 个交易日），而 `artifacts/alphaagent/stacking/20261225_200004/` 已有更新训练产出 | 生产分数未推送更新，与行情日更脱节 |
| **7. 回测与模拟盘引擎安全** | **告警（P0/P1）** | `main` 18 组核心测试全绿；但 12 月两个关键修复分支**尚未合入 `main`**：① `fix/paper-stale-score-guard` 中的 `core/engine/stale_signal.py`（缺陷 QA）；② `fix/paper-min-commission-default`（缺陷 MU/MW） | ① 分数停更时触发模拟盘调仓仍有「误判空仓清盘」风险；② API 新建股票模拟盘默认 `min_commission=0.0` 覆盖 5.0 元最低佣金 |
| **8. 仓库与分支卫生** | 中（待清理） | `main` 跟踪树干净，新增 6 个分支全部 `--no-ff` 合入并清理 worktree；现存 22 个 RSI 模块、13 个 RSI 测试文件、524 个总测试文件 | `main` 领先 `origin/main` 52 commits 未推；遗留 4 个 12 月历史 worktree（`fix-cne-visibility`、`fix-stale-guard`、`min-commission`、`tsp-doc`）待处置 |

---

## 3. 端到端实证漏斗（2027-01-01 整夜 → 2025–2026 一次性盲测）

| 阶段 | 数量 / 指标 | 核心发现 | 对应证据文件 |
|---|---:|---|---|
| 整夜挖掘（`2020–2024` 可见窗） | `2,391` 唯一因子（`511/514` 轮成功） | 剔除 11 条低频 `TS_STD=0` 阶跃作弊式后剩 `486` 条严格强原子 → `471` 唯一骨架 → `82` 精英骨架 | `artifacts/_tmp/rsi_overnight_20270101/FINAL_AUDIT_20270101.md` |
| 相关性去重 + Barra 归因（`2020–2024`） | `82` → `32` 正交 → **`8` Barra 存活** | 30/32 为 `style_dominated`（揭示只筛 `size_corr` 不够）；8 条在 5 风格 + 33 申万一级行业中性后保留 `IC_neut=+0.0091..+0.0171` | `docs/review/2027-01-01_elite_cluster_risk_and_ml_increment.md` |
| 样本内 Walk-Forward ML 增量（`val 2023–2024`） | `base9` vs `base9 + 8` | `equal +0.0196 (t=+5.93)`、`ridge +0.0123 (t=+4.10)`、`lgbm +0.0085 (t=+2.79)`，中性 IC 同步提升 | 同上 |
| **一次性盲测（`2025-01-01 ~ 2026-11-30`，462 日，零调参/锁方向）** | **8/8 风格中性 IC 保持为正** | Top 3 真实纯 Alpha：`r241_fixed_asset_turn_improvement`（`neut +0.0079`, 保留率 `87.3%`, `top10 +46.4bp`）、`r413_nwc_cash_efficiency`（`neut +0.0076`, `72.0%`, `+14.0bp`）、`r478_fcf_profit_backing`（`neut +0.0081`, `54.7%`, `+25.6bp`）；`r376` 衰减（`top10 -35.6bp`） | `docs/review/2027-01-01_blind_2025_2026_verify_plus8.md` |
| 盲测 ML 组合（`base9` vs `base9 + 8`） | `frozen_2024` / `rolling_6m` | 原始盲测 IC 显著提升：`ridge +0.0061 (t=+2.53)`、`lgbm +0.0055 (t=+2.13, top10 +101.9→+118.5bp)`；但**组合风格中性 IC 持平（`+0.0247`）**——说明增益部分来自风格协同，必须把 4 风格残差化前移到挖掘筛选环内 | 同上 |

---

## 4. 本轮已落地并验证合入 `main` 的 6 项改进

所有改进均严格在独立 worktree 分支开发、经 host 实测 `pytest -p no:cacheprovider` 验证、`--no-ff` 合入 `main` 并清理 worktree，**零触碰 Frozen Zone**：

1. **`07baa0fc` — `feat/rsi-resident-evaluator`**：将按需常驻评估器（`resident_probe.py` / `resident_client.py`）与整夜加固运行器（`rsi_overnight_step.py` / `rsi_overnight_runner.ps1`）正式毕业进主库，固化 6 项整夜热修。
2. **`e37acc56` — `feat/elite-audit-20270101`**：固化 82 精英骨架聚类、低内存选择性列加载 Barra 归因与 `2020–2024` 4 折 Walk-Forward ML `+8` 增量脚本与报告。
3. **`1cd241f8` — `feat/blind-verify-20270101`**：完成并固化 `2025–2026` 一次性盲测脚本与审慎报告（锁死样本内方向，未自动改库/推分）。
4. **`5a304000` — `feat/rsi-v4-style-resid`**：在 `resident_probe.py` 内预计算紧凑 `float32` 4 风格矩阵并输出 `neut_train_ic` / `neut_val_ic` / `neut_icir` / `style_r2` / `ic_drop_pct` / `style_dominated`（支持 `--reject-style-dominated` 硬拒），同时在 `genome/preflight_rules.json` 与 `rsi_overnight_step.py` 封堵低频列 `TS_STD=0` 阶跃作弊。
5. **`df875ef8` — `feat/rsi-v3-trace-auditor`**：补齐并合入 RSI v3 轨迹产物（`trace_artifact.py`：分级轮询抽样 + `STYLE_DOMINATED`/`STEP_STD_HACK` 标签 + 2490 字符断行安全截断）、多目标 Pareto 档案（`pareto_archive.py`：支持 `style_purity` 与同号 `neut_signal`）及只读取证审计器（`auditor_prompt.py`：`max_findings` 上界 + 逆向 `JSONDecoder.raw_decode` 解析）。
6. **`3f933b7c` — `feat/rsi-v4-wire-overnight`**：将 v3/v4 全部贯通进整夜运行器——`rsi_overnight_step.py` 的 `build_prompt` 注入多目标 Pareto 前沿（含 `style=` / `neut=`），`cmd_record`（每 5 轮）与 `cmd_report` 自动落盘 `v3_trace_digest.md` + `pareto_frontier.json`；`rsi_overnight_runner.ps1` 暴露 `-RejectStyleDominated` 与 `-RunDir` 参数。

---

## 5. 待决策的遗留隐患与下一步建议（按优先级）

### P0（建议优先处理）：模拟盘停更保护 + 生产分数刷新
1. **合入 `core/engine/stale_signal.py`（缺陷 QA）**：`data/stock/pred_demo.parquet` 目前停留在 `2026-12-18`，而 `main` 尚无 `stale_signal.py` 防护（存在于 `fix/paper-stale-score-guard` 的 `0e4350b9` / `bdfc1a1e`；该分支的 `cnequity.py` 修复已通过其他路径合入 `main`，仅需 cherry-pick 引擎守卫两笔提交并跑 `test_paper_pred_staleness.py`）。**不合入前，切勿在过期分数上触发实盘/模拟盘自动调仓。**
2. **按 `alphaagent-ml-ops` SOP 刷新 `pred_demo.parquet`**：将 `20261225_200004` 或最新一轮重训分数按主板低价池口径推送更新，使模拟盘分数与 `2026-12-31` 行情对齐。

### P1（建议尽快处理）：修复 API 新建股票模拟盘最低佣金默认值
- `fix/paper-min-commission-default`（含 16 项守卫测试）修复了 `backend/routers/paper.py:78,320` 中 `min_commission: float = 0.0` 覆盖股票账户 `5.0` 元最低佣金的问题。因 `main` 已占用 `缺陷 MW` 编号，合并时需把该分支文档编号顺延后重放验证再 `--no-ff` 合入。

### P2（策略升级）：用盲测 Top 3 纯 Alpha 做入库与下一夜纯化挖掘
1. **仅推进盲测真纯 Alpha Top 3**：建议优先评估把 `r241_fixed_asset_turn_improvement`、`r413_nwc_cash_efficiency`、`r478_fcf_profit_backing` 走正式 `harness_submit` 流程纳入候选池（**剔除**衰减的 `r376`），再重跑一次干净的 `base9 + 3` ML 组合验证；注意 `2025–2026` 盲测已单次消费，后续评估需以新的滚窗样本外为准。
2. **启动第一轮 RSI v4 风格纯化整夜挖掘**：直接使用今日合入的新参数，迫使搜索把 4 风格主导候选直接挡在门外：
   ```powershell
   pwsh -File D:\Quant\quant_ui\scripts\rsi_overnight_runner.ps1 `
     -Deadline "07:30" -EvalEnd "2024-12-31" -RejectStyleDominated `
     -RunDir "D:\Quant\quant_ui\artifacts\_tmp\rsi_overnight_v4_pure"
   ```

### P3（仓库卫生）：分支清理与推送
- `fix/risk-parity-objective-scale` 与 `fix/cne-failure-visibility` 经核对均已被 `main` 覆盖/吸收，可在确认后移除对应的历史 worktree（`fix-cne-visibility`、`tsp-doc` 等）；待 P0/P1 决定后统一 `git push origin main`。
